
import pytest

from edge_document_ai.schemas.document import OCRRegion, OCRResult


def test_valid_ocr_region():
    region = OCRRegion(
        text="Sample text",
        confidence=0.95,
        bounding_box=[0.1, 0.2, 0.3, 0.1],
        page_number=1
    )

    assert region.confidence == 0.95


def test_ocr_region_without_optional_metadata():
    region = OCRRegion(text="Sample text")

    assert region.confidence is None
    assert region.bounding_box is None
    assert region.page_number == 1


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan"), float("inf")]
)
def test_invalid_region_confidence(confidence):
    with pytest.raises(ValueError):
        OCRRegion(text="Sample", confidence=confidence)


@pytest.mark.parametrize(
    "confidence",
    ["high", True]
)
def test_invalid_region_confidence_type(confidence):
    with pytest.raises(TypeError):
        OCRRegion(text="Sample", confidence=confidence)


def test_invalid_region_text():
    with pytest.raises(ValueError):
        OCRRegion(text="")


def test_invalid_region_text_type():
    with pytest.raises(ValueError):
        OCRRegion(text=None)


def test_invalid_bounding_box():
    with pytest.raises(ValueError):
        OCRRegion(text="Sample", bounding_box=[0.1, 0.2, -0.5, 0.1])


def test_invalid_bounding_box_length():
    with pytest.raises(ValueError):
        OCRRegion(text="Sample", bounding_box=[0.1, 0.2, 0.3])


def test_invalid_bounding_box_type():
    with pytest.raises(TypeError):
        OCRRegion(text="Sample", bounding_box=[0.1, 0.2, "0.3", 0.1])


@pytest.mark.parametrize(
    "bounding_box",
    [
        [1.1, 0.2, 0.1, 0.1],
        [0.1, 1.1, 0.1, 0.1],
        [0.8, 0.2, 0.3, 0.1],
        [0.1, 0.8, 0.1, 0.3]
    ]
)
def test_bounding_box_outside_image(bounding_box):
    with pytest.raises(ValueError):
        OCRRegion(text="Sample", bounding_box=bounding_box)


def test_invalid_page_number():
    with pytest.raises(ValueError):
        OCRRegion(text="Sample", page_number=0)


def test_invalid_page_number_type():
    with pytest.raises(TypeError):
        OCRRegion(text="Sample", page_number=1.5)


def test_valid_ocr_result():
    result = OCRResult(
        engine="tesseract",
        full_text="Sample document",
        processing_time_ms=100
    )

    assert result.engine == "tesseract"


def test_ocr_result_without_regions():
    result = OCRResult(
        engine="external-router",
        full_text="Sample document"
    )

    assert result.regions == []


def test_empty_engine():
    with pytest.raises(ValueError):
        OCRResult(engine="", full_text="Sample")


def test_invalid_full_text_type():
    with pytest.raises(TypeError):
        OCRResult(engine="tesseract", full_text=None)


def test_invalid_regions_type():
    with pytest.raises(TypeError):
        OCRResult(
            engine="tesseract",
            full_text="Sample",
            regions="invalid"
        )


def test_invalid_region_type():
    with pytest.raises(TypeError):
        OCRResult(
            engine="tesseract",
            full_text="Sample",
            regions=["invalid"]
        )


def test_invalid_language_type():
    with pytest.raises(TypeError):
        OCRResult(
            engine="tesseract",
            full_text="Sample",
            language=123
        )


def test_negative_processing_time():
    with pytest.raises(ValueError):
        OCRResult(
            engine="tesseract",
            full_text="Sample",
            processing_time_ms=-10
        )


def test_invalid_processing_time_type():
    with pytest.raises(TypeError):
        OCRResult(
            engine="tesseract",
            full_text="Sample",
            processing_time_ms="100"
        )
