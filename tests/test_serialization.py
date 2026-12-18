
import json
import pytest

from edge_document_ai.schemas.document import (
    DocumentResult,
    OCRResult,
    OCRRegion,
    ExtractedField
)


def create_document_result():
    ocr_result = OCRResult(
        engine="tesseract",
        full_text="Rahul Sharma Aadhaar",
        regions=[
            OCRRegion(
                text="Rahul Sharma",
                confidence=0.98,
               bounding_box=[0.01, 0.02, 0.15, 0.03],
                page_number=1
            )
        ],
        language="eng",
        processing_time_ms=125.5
    )

    return DocumentResult(
        status="success",
        expected_document="aadhaar",
        detected_document="aadhaar",
        document_match=True,
        classification_confidence=0.97,
        fields={
            "uid": ExtractedField(
                value="XXXX-XXXX-1234",
                confidence=0.98
            ),
            "name": ExtractedField(
                value="Rahul Sharma",
                confidence=0.96
            ),
            "dob": ExtractedField(
                value="2002-05-15",
                confidence=0.94
            )
        },
        ocr_result=ocr_result,
        message="Document processed successfully"
    )


def create_rejected_result():
    return DocumentResult(
        status="rejected",
        expected_document="aadhaar",
        detected_document="aadhaar",
        document_match=True,
        reason="extraction_incomplete",
        fields={
            "uid": ExtractedField(value="XXXX-XXXX-1234")
        },
        missing_fields=["name", "dob"],
        message="Required information could not be extracted"
    )


def test_document_result_to_dict():
    result = create_document_result()
    data = result.to_dict()

    assert data["status"] == "success"
    assert data["detected_document"] == "aadhaar"
    assert data["fields"]["uid"]["value"] == "XXXX-XXXX-1234"
    assert data["fields"]["name"]["value"] == "Rahul Sharma"


def test_nested_ocr_serialization():
    result = create_document_result()
    data = result.to_dict()

    assert data["ocr_result"]["engine"] == "tesseract"
    assert data["ocr_result"]["regions"][0]["text"] == "Rahul Sharma"
    assert data["ocr_result"]["regions"][0]["page_number"] == 1


def test_json_serialization():
    result = create_document_result()
    json_output = json.dumps(result.to_dict())
    parsed_output = json.loads(json_output)

    assert parsed_output["status"] == "success"
    assert parsed_output["fields"]["dob"]["value"] == "2002-05-15"


def test_document_specific_fields():
    result = create_document_result()
    data = result.to_dict()

    assert "uid" in data["fields"]
    assert "name" in data["fields"]
    assert "dob" in data["fields"]
    assert "address" not in data["fields"]


def test_rejected_result_serialization():
    result = create_rejected_result()
    data = result.to_dict()

    assert data["status"] == "rejected"
    assert data["reason"] == "extraction_incomplete"
    assert data["missing_fields"] == ["name", "dob"]


def test_rejected_result_json_serialization():
    result = create_rejected_result()

    parsed_output = json.loads(json.dumps(result.to_dict()))

    assert parsed_output["status"] == "rejected"
    assert parsed_output["missing_fields"] == ["name", "dob"]


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_extracted_field_confidence(confidence):
    with pytest.raises(ValueError):
        ExtractedField(value="Sample", confidence=confidence)


@pytest.mark.parametrize("confidence", ["high", True])
def test_invalid_extracted_field_confidence_type(confidence):
    with pytest.raises(TypeError):
        ExtractedField(value="Sample", confidence=confidence)


def test_invalid_extracted_field_value():
    with pytest.raises(TypeError):
        ExtractedField(value=123)


def test_valid_extracted_field_without_confidence():
    field = ExtractedField(value="Rahul Sharma")

    assert field.value == "Rahul Sharma"
    assert field.confidence is None


def test_invalid_document_status():
    with pytest.raises(ValueError):
        DocumentResult(
            status="pending",
            expected_document="aadhaar",
            detected_document="aadhaar",
            document_match=True
        )


def test_invalid_document_fields():
    with pytest.raises(TypeError):
        DocumentResult(
            status="success",
            expected_document="aadhaar",
            detected_document="aadhaar",
            document_match=True,
            fields={"name": "Rahul Sharma"}
        )


def test_invalid_missing_fields():
    with pytest.raises(TypeError):
        DocumentResult(
            status="rejected",
            expected_document="aadhaar",
            detected_document="aadhaar",
            document_match=True,
            missing_fields="name"
        )
