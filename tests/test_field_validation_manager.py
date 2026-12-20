
from edge_document_ai.validation.manager import FieldValidationManager


def test_valid_aadhaar_fields():
    manager = FieldValidationManager()

    fields = {
        "aadhaar_number": "0000 1111 2222",
        "date_of_birth": "15/08/1994"
    }

    assert manager.validate("aadhaar", fields) == []


def test_invalid_aadhaar_number():
    manager = FieldValidationManager()

    fields = {
        "aadhaar_number": "12345",
        "date_of_birth": "15/08/1994"
    }

    assert manager.validate("aadhaar", fields) == ["aadhaar_number"]


def test_invalid_aadhaar_dob():
    manager = FieldValidationManager()

    fields = {
        "aadhaar_number": "000011112222",
        "date_of_birth": "32/15/1994"
    }

    assert manager.validate("aadhaar", fields) == ["date_of_birth"]


def test_valid_pan_fields():
    manager = FieldValidationManager()

    fields = {
        "pan_number": "ABCDE1234F",
        "date_of_birth": "15-08-1994"
    }

    assert manager.validate("pan", fields) == []


def test_invalid_pan_number():
    manager = FieldValidationManager()

    fields = {
        "pan_number": "ABCDE123",
        "date_of_birth": "15-08-1994"
    }

    assert manager.validate("pan", fields) == ["pan_number"]


def test_missing_fields_are_not_validated():
    manager = FieldValidationManager()

    assert manager.validate("aadhaar", {}) == []


def test_unsupported_document_type():
    manager = FieldValidationManager()

    assert manager.validate("passport", {"number": "123"}) == []
