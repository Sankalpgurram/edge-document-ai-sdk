
from pathlib import Path

from edge_document_ai.ocr.pdfjs_provider import PDFJSProvider


def test_pdfjs_ocr():
    pdf_path = (
        Path(__file__).resolve().parents[2]
        / "datasets/input/bank_statement.pdf"
    )

    assert pdf_path.exists()

    ocr = PDFJSProvider()
    result = ocr.extract(str(pdf_path))

    assert result.engine == "pdfjs"
    assert result.full_text.strip()
    assert result.processing_time_ms > 0
    assert len(result.regions) > 0
    assert "Nisha Rao" in result.full_text
