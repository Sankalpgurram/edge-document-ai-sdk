import pytest

from edge_document_ai.verification.validator import DocumentValidator
from edge_document_ai.exceptions.errors import InvalidInputError


def test_matching_document():
    result = DocumentValidator().validate("aadhaar", "aadhaar")

    assert result["status"] == "success"
    assert result["document_match"] is True
    assert result["reason"] is None


def test_mismatched_document():
    result = DocumentValidator().validate("aadhaar", "pan")

    assert result["status"] == "rejected"
    assert result["document_match"] is False
    assert result["reason"] == "document_mismatch"


def test_unknown_document():
    result = DocumentValidator().validate("aadhaar", "")

    assert result["status"] == "rejected"
    assert result["document_match"] is None
    assert result["reason"] == "classification_failed"


def test_missing_expected_document():
    with pytest.raises(InvalidInputError):
        DocumentValidator().validate("", "aadhaar")


def test_invalid_detected_document():
    with pytest.raises(InvalidInputError):
        DocumentValidator().validate("aadhaar", 123)