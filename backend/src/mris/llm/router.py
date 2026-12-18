from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from mris.core.config import ProviderName, Settings, get_settings
from mris.core.logging import get_logger
from mris.llm.mock_model import MrisMockChatModel

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMTelemetry(BaseModel):
    """Telemetry captured for every RAG LLM call."""

    provider: ProviderName
    model_name: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    fallback_triggered: bool = False
    error_recovered: str | None = None


class LLMResult(BaseModel):
    """Wrapper pairing model output with telemetry."""

    output: Any
    telemetry: LLMTelemetry


def _extract_text(content: Any) -> str:
    if isinstance(content, list):
        parts = [
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if parts:
            return "".join(parts)
    return str(content)


class RagLLMRouter:
    """Hybrid LLM router for query intelligence, KG extraction, and grounded synthesis."""

    def __init__(
        self,
        settings: Settings | None = None,
        primary_override: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.configure_langsmith_env()
        self._override = primary_override

    def _build_model(self, provider: ProviderName, model_name: str) -> BaseChatModel:
        if provider == "mock":
            return MrisMockChatModel(model_name=model_name)
        if provider == "gemini":
            if not self.settings.google_api_key:
                raise ValueError("GOOGLE_API_KEY is required when mris_llm_provider='gemini'")
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.settings.google_api_key,
                temperature=0.1,
            )
        if provider == "openai":
            if not self.settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required when mris_llm_provider='openai'")
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model_name,
                api_key=self.settings.openai_api_key,
                temperature=0.1,
            )
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model_name,
                base_url=self.settings.ollama_base_url,
                temperature=0.1,
            )
        raise ValueError(f"Unsupported provider: {provider}")

    async def _invoke(
        self,
        runner: Callable[[BaseChatModel], Awaitable[tuple[Any, dict[str, Any]]]],
    ) -> LLMResult:
        provider = self.settings.mris_llm_provider
        model_name = self.settings.mris_llm_model
        started = time.perf_counter()
        last_exc: Exception | None = None

        max_attempts = 2 if provider != "mock" else 1
        for attempt in range(1, max_attempts + 1):
            try:
                model = self._override or self._build_model(provider, model_name)
                output, usage = await runner(model)
                return LLMResult(
                    output=output,
                    telemetry=LLMTelemetry(
                        provider=provider,
                        model_name=model_name,
                        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        prompt_tokens=int(usage.get("input_tokens", 0)),
                        completion_tokens=int(usage.get("output_tokens", 0)),
                        fallback_triggered=False,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - retry/fallback across LLM SDK errors
                last_exc = exc
                if attempt < max_attempts and any(
                    code in str(exc) for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                ):
                    await asyncio.sleep(0.5 * attempt)
                    continue
                break

        logger.warning("mris_llm_primary_failed_falling_back", error=str(last_exc))
        fb_provider = self.settings.mris_fallback_provider
        fb_model_name = self.settings.mris_fallback_model
        fb_model = self._build_model(fb_provider, fb_model_name)
        output, usage = await runner(fb_model)
        return LLMResult(
            output=output,
            telemetry=LLMTelemetry(
                provider=fb_provider,
                model_name=fb_model_name,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                prompt_tokens=int(usage.get("input_tokens", 0)),
                completion_tokens=int(usage.get("output_tokens", 0)),
                fallback_triggered=True,
                error_recovered=str(last_exc),
            ),
        )

    async def ainvoke_text(self, messages: list[BaseMessage] | str) -> LLMResult:
        """Invoke text LLM with retry and fallback."""
        msg_list = [HumanMessage(content=messages)] if isinstance(messages, str) else messages

        async def _run(model: BaseChatModel) -> tuple[str, dict[str, Any]]:
            resp = await model.ainvoke(msg_list)
            usage = getattr(resp, "usage_metadata", None) or {}
            return _extract_text(resp.content), usage

        return await self._invoke(_run)

    async def ainvoke_structured(
        self,
        schema: type[T],
        messages: list[BaseMessage] | str,
    ) -> LLMResult:
        """Invoke structured Pydantic output with token telemetry and fallback."""
        msg_list = [HumanMessage(content=messages)] if isinstance(messages, str) else messages

        async def _run(model: BaseChatModel) -> tuple[T, dict[str, Any]]:
            structured = model.with_structured_output(schema, include_raw=True)
            res = await structured.ainvoke(msg_list)
            if isinstance(res, dict) and "parsed" in res:
                if res.get("parsing_error") is not None or res["parsed"] is None:
                    raise ValueError(f"Structured output error: {res.get('parsing_error')}")
                raw_msg = res.get("raw")
                usage = getattr(raw_msg, "usage_metadata", None) or {}
                return res["parsed"], usage
            return res, {}

        return await self._invoke(_run)
