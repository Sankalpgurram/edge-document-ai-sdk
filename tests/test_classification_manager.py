
from pathlib import Path

import pytest

from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.classification.manager import ClassificationManager
from edge_document_ai.exceptions.errors import InvalidInputError


class MockClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        if "Aadhaar" in text:
            return {
                "document_type": "aadhaar",
                "confidence": 0.98
            }

        if "Permanent Account Number" in text:
            return {
                "document_type": "pan",
                "confidence": 0.97
            }

        return {
            "document_type": "unknown",
            "confidence": 0.0
        }


class MockImageClassifier(DocumentClassifier):

    input_type = "image"

    def classify(self, image_path) -> dict:
        return {
            "document_type": "aadhaar",
            "confidence": 0.95
        }


def test_classification_manager():
    manager = ClassificationManager()
    manager.register("mock", MockClassifier())

    text = "GOVERNMENT OF INDIA\nAadhaar Number: XXXX XXXX XXXX"

    result = manager.classify("mock", text)

    assert result["document_type"] == "aadhaar"
    assert result["confidence"] == 0.98


def test_image_classifier_registration():
    manager = ClassificationManager()
    manager.register("image", MockImageClassifier())

    assert isinstance(manager.get_classifier("image"), MockImageClassifier)


def test_image_classifier_execution(tmp_path):
    manager = ClassificationManager()
    manager.register("image", MockImageClassifier())

    image_path = tmp_path / "sample.png"
    image_path.write_bytes(b"test image")

    result = manager.classify("image", image_path)

    assert result["document_type"] == "aadhaar"
    assert result["confidence"] == 0.95


def test_image_classifier_invalid_path():
    manager = ClassificationManager()
    manager.register("image", MockImageClassifier())

    with pytest.raises(InvalidInputError):
        manager.classify("image", "missing_image.png")
