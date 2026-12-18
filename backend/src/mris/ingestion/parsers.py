from __future__ import annotations

import base64
import csv
import io
import zipfile
from pathlib import Path
from typing import Any, Literal

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from langchain_core.messages import HumanMessage
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from mris.core.logging import get_logger
from mris.llm.router import RagLLMRouter

logger = get_logger(__name__)

Modality = Literal["text", "table", "heading", "spreadsheet", "image_caption"]


class DocumentParseError(ValueError):
    """Raised when an uploaded file is malformed or unreadable."""


class EmptyDocumentError(ValueError):
    """Raised when a valid file contains zero extractable text, tables, or images."""


class ParsedElement(BaseModel):
    """Single layout-aware structural element extracted from a document."""

    modality: Modality = "text"
    page_number: int = 1
    section_title: str | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Full parsed representation of an uploaded multimodal document."""

    filename: str
    file_type: str
    page_count: int = 1
    elements: list[ParsedElement] = Field(default_factory=list)


class MultimodalParser:
    """Extracts structured text, tables, spreadsheets, HTML, and images."""

    def __init__(self, router: RagLLMRouter | None = None) -> None:
        self.router = router

    async def parse_bytes(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        """Dispatch parsing based on file extension and validate non-empty extraction."""
        ext = Path(filename).suffix.lower().lstrip(".") or "txt"
        if ext == "pdf":
            doc = await self._parse_pdf(filename, raw_bytes)
        elif ext == "docx":
            doc = self._parse_docx(filename, raw_bytes)
        elif ext == "xlsx":
            doc = self._parse_xlsx(filename, raw_bytes)
        elif ext == "csv":
            doc = self._parse_csv(filename, raw_bytes)
        elif ext in {"html", "htm"}:
            doc = self._parse_html(filename, raw_bytes)
        elif ext in {"png", "jpg", "jpeg", "webp"}:
            doc = await self._parse_image(filename, ext, raw_bytes)
        else:
            doc = self._parse_text(filename, ext, raw_bytes.decode("utf-8", errors="replace"))

        if not doc.elements:
            raise EmptyDocumentError(
                f"No extractable text, tables, or images found in '{filename}'."
            )
        return doc

    async def _caption_image_bytes(
        self,
        label: str,
        ext: str,
        raw_bytes: bytes,
    ) -> tuple[str, dict[str, Any]]:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                img_format = img.format or ext.upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DocumentParseError(f"Invalid or corrupted image '{label}': {exc}") from exc

        caption = (
            f"Image '{label}' ({img_format}, {width}x{height}px). "
            "Visual chart/diagram ingested for multimodal retrieval."
        )
        if (
            self.router is not None
            and self.router.settings.mris_llm_provider in {"gemini", "openai"}
        ):
            try:
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                mime = f"image/{'jpeg' if ext in {'jpg', 'jpeg'} else ext}"
                res = await self.router.ainvoke_text(
                    [
                        HumanMessage(
                            content=[
                                {
                                    "type": "text",
                                    "text": (
                                        "Extract all visible text (OCR) and summarize any charts, "
                                        "tables, or diagrams in this image concisely."
                                    ),
                                },
                                {"type": "image_url", "image_url": f"data:{mime};base64,{b64}"},
                            ]
                        )
                    ]
                )
                if res.output and not str(res.output).startswith("[mock"):
                    caption = str(res.output)
            except Exception as exc:  # noqa: BLE001 - fall back to image metadata caption cleanly
                logger.debug("vision_caption_fallback", error=str(exc))

        return caption, {"width": width, "height": height, "format": img_format}

    async def _parse_pdf(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = max(1, len(reader.pages))
            elements: list[ParsedElement] = []
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    elements.append(
                        ParsedElement(
                            modality="text",
                            page_number=idx,
                            section_title=f"Page {idx}",
                            content=text,
                        )
                    )
                    continue

                # Scanned PDF fallback: inspect embedded images on the page
                for img_idx, img_file in enumerate(getattr(page, "images", []), start=1):
                    img_ext = Path(img_file.name).suffix.lower().lstrip(".") or "png"
                    caption, meta = await self._caption_image_bytes(
                        f"{filename}#p{idx}-img{img_idx}",
                        img_ext,
                        img_file.data,
                    )
                    elements.append(
                        ParsedElement(
                            modality="image_caption",
                            page_number=idx,
                            section_title=f"Page {idx} Image {img_idx}",
                            content=caption,
                            metadata=meta,
                        )
                    )
        except (PdfReadError, OSError, ValueError) as exc:
            raise DocumentParseError(f"Invalid or corrupted PDF '{filename}': {exc}") from exc

        return ParsedDocument(
            filename=filename,
            file_type="pdf",
            page_count=page_count,
            elements=elements,
        )

    def _parse_docx(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        try:
            doc = DocxDocument(io.BytesIO(raw_bytes))
        except (zipfile.BadZipFile, OSError, ValueError, KeyError) as exc:
            raise DocumentParseError(f"Invalid or corrupted DOCX '{filename}': {exc}") from exc

        elements: list[ParsedElement] = []
        current_section: str | None = None

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name:
                current_section = text
                elements.append(
                    ParsedElement(
                        modality="heading",
                        page_number=1,
                        section_title=current_section,
                        content=text,
                    )
                )
            else:
                elements.append(
                    ParsedElement(
                        modality="text",
                        page_number=1,
                        section_title=current_section,
                        content=text,
                    )
                )

        for t_idx, table in enumerate(doc.tables, start=1):
            rows_txt = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            body = "\n".join(r for r in rows_txt if r.strip())
            if body:
                elements.append(
                    ParsedElement(
                        modality="table",
                        page_number=1,
                        section_title=current_section or f"Table {t_idx}",
                        content=body,
                        metadata={"table_index": t_idx},
                    )
                )
        return ParsedDocument(filename=filename, file_type="docx", page_count=1, elements=elements)

    def _parse_xlsx(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        try:
            wb = load_workbook(io.BytesIO(raw_bytes), data_only=True)
        except (InvalidFileException, zipfile.BadZipFile, OSError, ValueError) as exc:
            raise DocumentParseError(f"Invalid or corrupted XLSX '{filename}': {exc}") from exc

        elements: list[ParsedElement] = []
        for s_idx, sheet_name in enumerate(wb.sheetnames, start=1):
            sheet = wb[sheet_name]
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(c or f"col_{i}") for i, c in enumerate(rows[0])]
            lines = [" | ".join(headers)]
            for row in rows[1:]:
                if any(cell is not None for cell in row):
                    lines.append(" | ".join(str(c if c is not None else "") for c in row))
            elements.append(
                ParsedElement(
                    modality="spreadsheet",
                    page_number=s_idx,
                    section_title=sheet_name,
                    content="\n".join(lines),
                    metadata={"sheet_name": sheet_name, "row_count": len(rows) - 1},
                )
            )
        return ParsedDocument(
            filename=filename,
            file_type="xlsx",
            page_count=max(1, len(wb.sheetnames)),
            elements=elements,
        )

    def _parse_csv(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        text = raw_bytes.decode("utf-8", errors="replace")
        reader = list(csv.reader(io.StringIO(text)))
        if not reader:
            return ParsedDocument(filename=filename, file_type="csv", page_count=1, elements=[])
        headers = reader[0]
        lines = [" | ".join(headers)]
        for row in reader[1:]:
            if any(cell.strip() for cell in row):
                lines.append(" | ".join(row))
        return ParsedDocument(
            filename=filename,
            file_type="csv",
            page_count=1,
            elements=[
                ParsedElement(
                    modality="spreadsheet",
                    page_number=1,
                    section_title="CSV Table",
                    content="\n".join(lines),
                    metadata={"columns": headers, "row_count": max(0, len(reader) - 1)},
                )
            ],
        )

    def _parse_html(self, filename: str, raw_bytes: bytes) -> ParsedDocument:
        soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        elements: list[ParsedElement] = []
        section: str | None = None

        for tag in soup.find_all(["h1", "h2", "h3", "p", "table", "li"]):
            if tag.name in {"h1", "h2", "h3"}:
                section = tag.get_text(" ", strip=True)
                if section:
                    elements.append(
                        ParsedElement(modality="heading", section_title=section, content=section)
                    )
            elif tag.name == "table":
                rows = []
                for tr in tag.find_all("tr"):
                    cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
                    if cells:
                        rows.append(" | ".join(cells))
                if rows:
                    elements.append(
                        ParsedElement(
                            modality="table",
                            section_title=section or "HTML Table",
                            content="\n".join(rows),
                        )
                    )
            else:
                txt = tag.get_text(" ", strip=True)
                if txt:
                    elements.append(
                        ParsedElement(modality="text", section_title=section, content=txt)
                    )
        return ParsedDocument(filename=filename, file_type="html", page_count=1, elements=elements)

    async def _parse_image(self, filename: str, ext: str, raw_bytes: bytes) -> ParsedDocument:
        caption, meta = await self._caption_image_bytes(filename, ext, raw_bytes)
        return ParsedDocument(
            filename=filename,
            file_type=ext,
            page_count=1,
            elements=[
                ParsedElement(
                    modality="image_caption",
                    page_number=1,
                    section_title=filename,
                    content=caption,
                    metadata=meta,
                )
            ],
        )

    def _parse_text(self, filename: str, ext: str, text: str) -> ParsedDocument:
        elements: list[ParsedElement] = []
        section: str | None = None
        buf: list[str] = []

        def _flush() -> None:
            joined = "\n".join(buf).strip()
            if joined:
                elements.append(
                    ParsedElement(modality="text", page_number=1, section_title=section, content=joined)
                )
            buf.clear()

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                _flush()
                section = stripped.lstrip("#").strip()
                elements.append(
                    ParsedElement(
                        modality="heading",
                        page_number=1,
                        section_title=section,
                        content=section,
                    )
                )
            elif not stripped:
                _flush()
            else:
                buf.append(stripped)
        _flush()
        return ParsedDocument(filename=filename, file_type=ext, page_count=1, elements=elements)
