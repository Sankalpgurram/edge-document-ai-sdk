
import pytest

from edge_document_ai.core.pipeline import DocumentAI
from edge_document_ai.core.interfaces import DocumentClassifier, InformationExtractor
from edge_document_ai.schemas.document import OCRResult
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    ModelExecutionError,
    ConfigurationNotFoundError
)


class MockClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        if "Permanent Account Number" in text:
            return {"document_type": "pan", "confidence": 0.98}

        if "Aadhaar Number" in text:
            return {"document_type": "aadhaar", "confidence": 0.98}

        return {"document_type": "unknown", "confidence": 0.0}


class MockExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        if document_type == "aadhaar":
            return {
                "uid": "XXXX XXXX XXXX",
                "name": "Rahul Sharma",
                "dob": "01-01-2000"
            }

        if document_type == "pan":
            return {
                "pan_number": "ABCDE1234F",
                "name": "Rahul Sharma"
            }

        return {}


class FailingClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        raise RuntimeError("Classification failed")


class FailingExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        raise RuntimeError("Extraction failed")


class EmptyExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {}


class PartialExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {
            "uid": "XXXX XXXX XXXX",
            "name": "",
            "dob": None
        }


class MissingFieldExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {
            "uid": "XXXX XXXX XXXX",
            "name": "Rahul Sharma"
        }


class UnknownClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        return {"document_type": "passport", "confidence": 0.95}


class TrackingExtractor(InformationExtractor):

    def __init__(self):
        self.called = False

    def extract(self, text: str, document_type: str) -> dict:
        self.called = True
        return {}


def create_sdk():
    sdk = DocumentAI()

    sdk.classification_manager.register("mock", MockClassifier())
    sdk.extraction_manager.register("mock", MockExtractor())

    sdk.configuration_manager.register(
        "aadhaar",
        ["uid", "name", "dob"]
    )

    sdk.configuration_manager.register(
        "pan",
        ["pan_number", "name"]
    )

    return sdk


def create_ocr_result(text="Aadhaar Number: XXXX XXXX XXXX"):
    return OCRResult(
        engine="mock",
        full_text=text
    )


def test_successful_aadhaar_processing():
    sdk = create_sdk()

    result = sdk.process(
        create_ocr_result(),
        "aadhaar",
        "mock",
        "mock"
    )

    assert result.status == "success"
    assert result.detected_document == "aadhaar"
    assert result.document_match is True
    assert result.fields["uid"].value == "XXXX XXXX XXXX"
    assert result.fields["name"].value == "Rahul Sharma"
    assert result.fields["dob"].value == "01-01-2000"
    assert result.missing_fields == []


def test_successful_pan_processing():
    sdk = create_sdk()

    result = sdk.process(
        create_ocr_result("Permanent Account Number: ABCDE1234F"),
        "pan",
        "mock",
        "mock"
    )

    assert result.status == "success"
    assert result.detected_document == "pan"
    assert result.document_match is True
    assert result.fields["pan_number"].value == "ABCDE1234F"
    assert result.fields["name"].value == "Rahul Sharma"
    assert result.missing_fields == []


def test_document_mismatch():
    sdk = create_sdk()

    result = sdk.process(
        create_ocr_result("Permanent Account Number: ABCDE1234F"),
        "aadhaar",
        "mock",
        "mock"
    )

    assert result.status == "rejected"
    assert result.reason == "document_mismatch"
    assert result.detected_document == "pan"
    assert result.document_match is False
    assert result.fields == {}


def test_empty_ocr_result():
    sdk = create_sdk()

    result = sdk.process(
        create_ocr_result(""),
        "aadhaar",
        "mock",
        "mock"
    )

    assert result.status == "rejected"
    assert result.reason == "classification_failed"
    assert result.detected_document is None
    assert result.fields == {}


def test_whitespace_ocr_result():
    sdk = create_sdk()

    result = sdk.process(
        create_ocr_result("   \n  "),
        "aadhaar",
        "mock",
        "mock"
    )

    assert result.status == "rejected"
    assert result.reason == "classification_failed"
    assert result.detected_document is None
    assert result.fields == {}


def test_invalid_ocr_input():
    sdk = create_sdk()

    with pytest.raises(InvalidInputError):
        sdk.process(None, "aadhaar", "mock", "mock")


def test_invalid_expected_document():
    sdk = create_sdk()

    with pytest.raises(InvalidInputError):
        sdk.process(create_ocr_result(), "", "mock", "mock")


def test_invalid_classifier_name():
    sdk = create_sdk()

    with pytest.raises(InvalidInputError):
        sdk.process(create_ocr_result(), "aadhaar", "", "mock")


def test_invalid_extractor_name():
    sdk = create_sdk()

    with pytest.raises(InvalidInputError):
        sdk.process(create_ocr_result(), "aadhaar", "mock", "")


def test_classification_failure():
    sdk = DocumentAI()
    sdk.classification_manager.register("failing", FailingClassifier())

    with pytest.raises(ModelExecutionError):
        sdk.process(
            create_ocr_result(),
            "aadhaar",
            "failing",
            "mock"
        )


def test_extraction_failure():
    sdk = create_sdk()
    sdk.extraction_manager.register("failing", FailingExtractor())

    with pytest.raises(ModelExecutionError):
        sdk.process(
            create_ocr_result(),
            "aadhaar",
            "mock",
            "failing"
        )


def test_empty_extraction_result():
    sdk = create_sdk()
    sdk.extraction_manager.register("empty", EmptyExtractor())

    result = sdk.process(
        create_ocr_result(),
        "aadhaar",
        "mock",
        "empty"
    )

    assert result.status == "rejected"
    assert result.reason == "extraction_incomplete"
    assert result.fields == {}
    assert result.missing_fields == ["uid", "name", "dob"]


def test_partial_extraction_result():
    sdk = create_sdk()
    sdk.extraction_manager.register("partial", PartialExtractor())

    result = sdk.process(
        create_ocr_result(),
        "aadhaar",
        "mock",
        "partial"
    )

    assert result.status == "rejected"
    assert result.reason == "extraction_incomplete"
    assert result.fields["uid"].value == "XXXX XXXX XXXX"
    assert result.fields["name"].value == ""
    assert result.fields["dob"].value is None
    assert result.missing_fields == ["name", "dob"]


def test_missing_extracted_field():
    sdk = create_sdk()
    sdk.extraction_manager.register("missing", MissingFieldExtractor())

    result = sdk.process(
        create_ocr_result(),
        "aadhaar",
        "mock",
        "missing"
    )

    assert result.status == "rejected"
    assert result.reason == "extraction_incomplete"
    assert result.missing_fields == ["dob"]


def test_unknown_document_classification():
    sdk = create_sdk()
    sdk.classification_manager.register("unknown", UnknownClassifier())

    result = sdk.process(
        create_ocr_result("Passport Number: P1234567"),
        "aadhaar",
        "unknown",
        "mock"
    )

    assert result.status == "rejected"
    assert result.reason == "document_mismatch"
    assert result.detected_document == "passport"


def test_missing_document_configuration():
    sdk = DocumentAI()
    sdk.classification_manager.register("unknown", UnknownClassifier())

    with pytest.raises(ConfigurationNotFoundError):
        sdk.process(
            create_ocr_result("Passport Number: P1234567"),
            "passport",
            "unknown",
            "mock"
        )


def test_extraction_skipped_after_document_mismatch():
    sdk = create_sdk()
    tracking_extractor = TrackingExtractor()
    sdk.extraction_manager.register("tracking", tracking_extractor)

    result = sdk.process(
        create_ocr_result("Permanent Account Number: ABCDE1234F"),
        "aadhaar",
        "mock",
        "tracking"
    )

    assert result.status == "rejected"
    assert result.reason == "document_mismatch"
    assert tracking_extractor.called is False


def test_ocr_metadata_preserved_in_result():
    sdk = create_sdk()

    ocr_result = OCRResult(
        engine="external-router",
        full_text="Aadhaar Number: XXXX XXXX XXXX",
        language="eng",
        processing_time_ms=125.5
    )

    result = sdk.process(
        ocr_result,
        "aadhaar",
        "mock",
        "mock"
    )

    assert result.status == "success"
    assert result.ocr_result.engine == "external-router"
    assert result.ocr_result.language == "eng"
    assert result.ocr_result.processing_time_ms == 125.5
