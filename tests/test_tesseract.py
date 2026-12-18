
from pathlib import Path

from edge_document_ai.ocr.tesseract_provider import TesseractOCR

def test_tesseract_ocr():
    image_path = (
        Path(__file__).resolve().parents[2]
        / "datasets/classification/images/test/aadhaar/aadhaar_test_synthetic.png"
    )

    assert image_path.exists()

    ocr = TesseractOCR(languages="eng")
    result = ocr.extract(str(image_path))

    assert result.engine == "tesseract"
    assert result.language is not None
    assert result.full_text.strip()
    assert result.processing_time_ms > 0
    assert len(result.regions) > 0

    assert "Anaya Mehta" in result.full_text
