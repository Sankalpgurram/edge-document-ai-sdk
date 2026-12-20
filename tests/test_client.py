
import pytest

from edge_document_ai import DocumentAIClient
from edge_document_ai.core.interfaces import (
    OCRProvider,
    DocumentClassifier,
    InformationExtractor
)
from edge_document_ai.schemas.document import OCRResult
from edge_document_ai.exceptions.errors import (
    ComponentNotFoundError,
    ConfigurationNotFoundError,
    InvalidInputError,
    ModelExecutionError
)


class MockOCR(OCRProvider):

    def extract(self, document) -> OCRResult:
        return OCRResult(
            engine="mock",
            full_text="PAN Card\nName: RAHUL KUMAR",
            regions=[]
        )


class FailingOCR(OCRProvider):

    def extract(self, document) -> OCRResult:
        raise RuntimeError("OCR execution failed")


class MockClassifier(DocumentClassifier):

    def classify(self, document) -> dict:
        return {
            "document_type": "pan",
            "confidence": 0.99
        }


class MockExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {
            "name": "RAHUL KUMAR"
        }


def create_client():
    client = DocumentAIClient(
        ocr_engine="mock",
        classifier="mock",
        extractor="mock"
    )

    client.register_ocr_provider(MockOCR())
    client.register_classifier(MockClassifier())
    client.register_extractor(MockExtractor())

    client.configure_document(
        "pan",
        ["name"]
    )

    return client


def test_client_end_to_end_processing():
    client = create_client()

    result = client.process(
        document="sample.png",
        expected_document="pan"
    )

    assert result.status == "success"
    assert result.detected_document == "pan"
    assert result.fields["name"].value == "RAHUL KUMAR"
    assert result.missing_fields == []


def test_client_rejects_unregistered_ocr_provider():
    client = DocumentAIClient(
        ocr_engine="missing",
        classifier="mock",
        extractor="mock"
    )

    with pytest.raises(ComponentNotFoundError):
        client.process(
            document="sample.png",
            expected_document="pan"
        )


def test_client_rejects_empty_component_names():
    with pytest.raises(InvalidInputError):
        DocumentAIClient(
            ocr_engine="",
            classifier="mock",
            extractor="mock"
        )


def test_client_handles_ocr_execution_failure():
    client = DocumentAIClient(
        ocr_engine="failing",
        classifier="mock",
        extractor="mock"
    )

    client.register_ocr_provider(FailingOCR())

    with pytest.raises(ModelExecutionError):
        client.process(
            document="sample.png",
            expected_document="pan"
        )


def test_client_handles_missing_classifier():
    client = DocumentAIClient(
        ocr_engine="mock",
        classifier="missing",
        extractor="mock"
    )

    client.register_ocr_provider(MockOCR())

    with pytest.raises(ComponentNotFoundError):
        client.process(
            document="sample.png",
            expected_document="pan"
        )


def test_client_handles_missing_extractor():
    client = DocumentAIClient(
        ocr_engine="mock",
        classifier="mock",
        extractor="missing"
    )

    client.register_ocr_provider(MockOCR())
    client.register_classifier(MockClassifier())
    client.configure_document("pan", ["name"])

    with pytest.raises(ComponentNotFoundError):
        client.process(
            document="sample.png",
            expected_document="pan"
        )


def test_client_handles_missing_document_configuration():
    client = DocumentAIClient(
        ocr_engine="mock",
        classifier="mock",
        extractor="mock"
    )

    client.register_ocr_provider(MockOCR())
    client.register_classifier(MockClassifier())
    client.register_extractor(MockExtractor())

    with pytest.raises(ConfigurationNotFoundError):
        client.process(
            document="sample.png",
            expected_document="pan"
        )
