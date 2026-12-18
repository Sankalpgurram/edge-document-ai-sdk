
import pytest

from edge_document_ai.classification.manager import ClassificationManager
from edge_document_ai.extraction.manager import ExtractionManager
from edge_document_ai.core.interfaces import DocumentClassifier, InformationExtractor
from edge_document_ai.exceptions.errors import (
    ComponentNotFoundError,
    InvalidInputError,
    InvalidModelOutputError,
    ModelExecutionError
)


class ValidClassifier(DocumentClassifier):

    def classify(self, text):
        return {"document_type": "aadhaar", "confidence": 0.95}


class FailingClassifier(DocumentClassifier):

    def classify(self, text):
        raise RuntimeError("Model crashed")


class InvalidClassifier(DocumentClassifier):

    def classify(self, text):
        return {"document_type": "aadhaar", "confidence": 1.5}


class MissingTypeClassifier(DocumentClassifier):

    def classify(self, text):
        return {"confidence": 0.95}


class InvalidConfidenceClassifier(DocumentClassifier):

    def classify(self, text):
        return {"document_type": "aadhaar", "confidence": None}


class ValidExtractor(InformationExtractor):

    def extract(self, text, document_type):
        return {"name": "Rahul Sharma"}


class FailingExtractor(InformationExtractor):

    def extract(self, text, document_type):
        raise RuntimeError("Extraction failed")


class InvalidExtractor(InformationExtractor):

    def extract(self, text, document_type):
        return {"name": 123}


class EmptyFieldNameExtractor(InformationExtractor):

    def extract(self, text, document_type):
        return {"": "Rahul Sharma"}


def test_unregistered_classifier():
    manager = ClassificationManager()

    with pytest.raises(ComponentNotFoundError):
        manager.classify("missing", "Sample text")


def test_classifier_execution_failure():
    manager = ClassificationManager()
    manager.register("failing", FailingClassifier())

    with pytest.raises(ModelExecutionError):
        manager.classify("failing", "Sample text")


def test_invalid_classifier_output():
    manager = ClassificationManager()
    manager.register("invalid", InvalidClassifier())

    with pytest.raises(InvalidModelOutputError):
        manager.classify("invalid", "Sample text")


def test_classifier_missing_document_type():
    manager = ClassificationManager()
    manager.register("missing", MissingTypeClassifier())

    with pytest.raises(InvalidModelOutputError):
        manager.classify("missing", "Sample text")


def test_classifier_invalid_confidence():
    manager = ClassificationManager()
    manager.register("invalid", InvalidConfidenceClassifier())

    with pytest.raises(InvalidModelOutputError):
        manager.classify("invalid", "Sample text")


def test_empty_classification_input():
    manager = ClassificationManager()

    with pytest.raises(InvalidInputError):
        manager.classify("valid", "")


def test_invalid_classifier_registration():
    manager = ClassificationManager()

    with pytest.raises(InvalidInputError):
        manager.register("", ValidClassifier())


def test_unregistered_extractor():
    manager = ExtractionManager()

    with pytest.raises(ComponentNotFoundError):
        manager.extract("missing", "Sample text", "aadhaar")


def test_extractor_execution_failure():
    manager = ExtractionManager()
    manager.register("failing", FailingExtractor())

    with pytest.raises(ModelExecutionError):
        manager.extract("failing", "Sample text", "aadhaar")


def test_invalid_extractor_output():
    manager = ExtractionManager()
    manager.register("invalid", InvalidExtractor())

    with pytest.raises(InvalidModelOutputError):
        manager.extract("invalid", "Sample text", "aadhaar")


def test_extractor_empty_field_name():
    manager = ExtractionManager()
    manager.register("invalid", EmptyFieldNameExtractor())

    with pytest.raises(InvalidModelOutputError):
        manager.extract("invalid", "Sample text", "aadhaar")


def test_empty_extraction_input():
    manager = ExtractionManager()
    manager.register("valid", ValidExtractor())

    with pytest.raises(InvalidInputError):
        manager.extract("valid", "", "aadhaar")


def test_empty_extraction_document_type():
    manager = ExtractionManager()
    manager.register("valid", ValidExtractor())

    with pytest.raises(InvalidInputError):
        manager.extract("valid", "Sample text", "")


def test_invalid_extractor_registration():
    manager = ExtractionManager()

    with pytest.raises(InvalidInputError):
        manager.register("", ValidExtractor())


def test_valid_classification():
    manager = ClassificationManager()
    manager.register("valid", ValidClassifier())

    result = manager.classify("valid", "Sample text")

    assert result["document_type"] == "aadhaar"
    assert result["confidence"] == 0.95


def test_valid_extraction():
    manager = ExtractionManager()
    manager.register("valid", ValidExtractor())

    result = manager.extract("valid", "Sample text", "aadhaar")

    assert result["name"] == "Rahul Sharma"
