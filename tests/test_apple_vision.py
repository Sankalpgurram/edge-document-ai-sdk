
import platform
from pathlib import Path

import pytest

from edge_document_ai.ocr.apple_vision_provider import AppleVisionOCR


@pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="Apple Vision requires macOS"
)
def test_apple_vision_ocr():
    image_path = (
        Path(__file__).resolve().parents[2]
        / "datasets/input/pan1_page1_rotated.png"
    )

    assert image_path.exists()

    ocr = AppleVisionOCR(
        recognition_level="fast",
        language="en-US"
    )

    result = ocr.extract(str(image_path))

    assert result.engine == "apple_vision"
    assert result.language == "en-US"
    assert result.full_text.strip()
    assert result.processing_time_ms > 0
    assert len(result.regions) > 0
    assert "ABCDE1234F" in result.full_text
