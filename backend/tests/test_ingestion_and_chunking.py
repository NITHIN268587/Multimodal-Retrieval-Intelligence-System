from __future__ import annotations

import io

from docx import Document as DocxDocument
from openpyxl import Workbook
from PIL import Image

from mris.chunking.chunker import MultiStrategyChunker
from mris.core.config import Settings
from mris.ingestion.parsers import MultimodalParser
from mris.llm.embeddings import EmbeddingRouter


async def test_multimodal_parsers_docx_xlsx_csv_html_image() -> None:
    parser = MultimodalParser()

    # 1. DOCX with heading + table
    docx_buf = io.BytesIO()
    d = DocxDocument()
    d.add_heading("System Overview", level=1)
    d.add_paragraph("MRIS parses enterprise documents across multiple formats.")
    table = d.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Target"
    table.rows[1].cells[0].text = "MRR"
    table.rows[1].cells[1].text = "0.90"
    d.save(docx_buf)
    parsed_docx = await parser.parse_bytes("spec.docx", docx_buf.getvalue())
    assert {e.modality for e in parsed_docx.elements} >= {"heading", "text", "table"}

    # 2. XLSX spreadsheet
    xlsx_buf = io.BytesIO()
    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Service", "P95_ms"])
    ws.append(["MRIS", 95])
    wb.save(xlsx_buf)
    parsed_xlsx = await parser.parse_bytes("metrics.xlsx", xlsx_buf.getvalue())
    assert parsed_xlsx.elements[0].modality == "spreadsheet"
    assert "95" in parsed_xlsx.elements[0].content

    # 3. CSV
    parsed_csv = await parser.parse_bytes("data.csv", b"col_a,col_b\nalpha,42\n")
    assert parsed_csv.elements[0].modality == "spreadsheet"
    assert "alpha | 42" in parsed_csv.elements[0].content

    # 4. HTML
    parsed_html = await parser.parse_bytes(
        "page.html",
        b"<html><body><h1>Title</h1><p>Paragraph text.</p></body></html>",
    )
    assert any(e.content == "Paragraph text." for e in parsed_html.elements)

    # 5. Image
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=(20, 40, 80)).save(img_buf, format="PNG")
    parsed_img = await parser.parse_bytes("chart.png", img_buf.getvalue())
    assert parsed_img.elements[0].modality == "image_caption"
    assert "64x32" in parsed_img.elements[0].content


async def test_all_three_chunking_strategies() -> None:
    settings = Settings(mris_env="test", mris_embedding_provider="ngram_hash")
    embedder = EmbeddingRouter(settings)
    chunker = MultiStrategyChunker(embedder)
    parser = MultimodalParser()

    long_md = (
        "# Section One\n"
        + "Hybrid retrieval combines sparse BM25 with dense Qdrant embeddings. " * 12
        + "\n\n# Section Two\n"
        + "Knowledge graphs expand entities across multi-hop document relationships. " * 8
    )
    doc = await parser.parse_bytes("guide.md", long_md.encode("utf-8"))

    rec_chunks = chunker.chunk_document(doc, strategy="recursive", chunk_size=260, overlap=30)
    sem_chunks = chunker.chunk_document(doc, strategy="semantic", chunk_size=300)
    hier_chunks = chunker.chunk_document(doc, strategy="hierarchical", chunk_size=250)

    assert len(rec_chunks) >= 3
    assert len(sem_chunks) >= 2
    assert len(hier_chunks) >= 3
    assert all(c.parent_id is not None and c.parent_content is not None for c in hier_chunks)
