from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from mris.core.logging import get_logger
from mris.llm.router import RagLLMRouter

logger = get_logger(__name__)


class QueryPlan(BaseModel):
    """Rewritten and decomposed queries produced by QueryIntelligence."""

    rewritten_query: str
    expanded_queries: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)


class QueryIntelligence:
    """Rewrites follow-up queries with session memory and generates multi-query expansions."""

    def __init__(self, router: RagLLMRouter) -> None:
        self.router = router

    async def analyze(
        self,
        query: str,
        history: list[tuple[str, str]] | None = None,
    ) -> QueryPlan:
        """Rewrite ambiguous follow-ups and decompose complex queries."""
        history = history or []
        if self.router.settings.mris_llm_provider != "mock":
            try:
                res = await self.router.ainvoke_structured(
                    QueryPlan,
                    [
                        SystemMessage(
                            content=(
                                "Rewrite the user's query using conversation history so it is "
                                "standalone, generate 2 concise retrieval expansions containing "
                                "domain synonyms and alternative phrasings (e.g. workers->employees, "
                                "trip->travel, paperwork->receipts), and split multi-part "
                                "questions into sub_queries."
                            )
                        ),
                        HumanMessage(
                            content=json.dumps(
                                {
                                    "query": query,
                                    "recent_turns": [
                                        {"user": q, "answer": a[:160]} for q, a in history[-3:]
                                    ],
                                }
                            )
                        ),
                    ],
                )
                plan: QueryPlan = res.output
                if plan.rewritten_query and not plan.rewritten_query.startswith("mock_"):
                    queries = [plan.rewritten_query] + [
                        q for q in plan.expanded_queries if q != plan.rewritten_query
                    ]
                    return QueryPlan(
                        rewritten_query=plan.rewritten_query,
                        expanded_queries=queries[:3],
                        sub_queries=plan.sub_queries[:3],
                    )
            except Exception as exc:  # noqa: BLE001 - fall back to deterministic query rewrite
                logger.debug("query_rewrite_fallback", error=str(exc))

        # Deterministic offline rewrite for follow-up pronouns
        rewritten = query.strip()
        if history and len(rewritten.split()) <= 8 and any(
            pron in rewritten.lower().split() for pron in ("it", "its", "they", "them", "that")
        ):
            prev_q = history[-1][0]
            rewritten = f"{rewritten} (context: {prev_q})"

        sub_queries = [part.strip() for part in rewritten.split(" and ") if len(part.strip()) > 6]
        return QueryPlan(
            rewritten_query=rewritten,
            expanded_queries=[rewritten],
            sub_queries=sub_queries[:3] if len(sub_queries) > 1 else [rewritten],
        )
