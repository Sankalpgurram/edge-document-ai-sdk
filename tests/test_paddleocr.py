
from pathlib import Path

from edge_document_ai.ocr.paddleocr_provider import PaddleOCREngine


def test_paddleocr_ocr():
    image_path = (
        Path(__file__).resolve().parents[2]
        / "datasets/input/pan1_page1_rotated.png"
    )

    assert image_path.exists()

    ocr = PaddleOCREngine(language="en")
    result = ocr.extract(str(image_path))

    assert result.engine == "paddleocr"
    assert result.language == "en"
    assert result.full_text.strip()
    assert result.processing_time_ms > 0
    assert len(result.regions) > 0
    assert "ABCDE1234F" in result.full_text
