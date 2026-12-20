
from edge_document_ai.validation.field_validator import FieldValidator


def test_valid_pan():
    assert FieldValidator.validate_pan("ABCDE1234F")


def test_valid_pan_lowercase():
    assert FieldValidator.validate_pan("abcde1234f")


def test_invalid_pan():
    assert not FieldValidator.validate_pan("ABC1234F")


def test_valid_aadhaar_without_spaces():
    assert FieldValidator.validate_aadhaar("000011112222")


def test_valid_aadhaar_with_spaces():
    assert FieldValidator.validate_aadhaar("0000 1111 2222")


def test_valid_aadhaar_with_irregular_spaces():
    assert FieldValidator.validate_aadhaar("000 01111 2222")


def test_invalid_aadhaar_too_short():
    assert not FieldValidator.validate_aadhaar("123456789")


def test_invalid_aadhaar_too_long():
    assert not FieldValidator.validate_aadhaar("1234567890123")


def test_invalid_aadhaar_with_letters():
    assert not FieldValidator.validate_aadhaar("0000 1111 ABCD")


def test_valid_date_of_birth():
    assert FieldValidator.validate_date_of_birth("15/08/1994")


def test_valid_date_of_birth_with_hyphens():
    assert FieldValidator.validate_date_of_birth("15-08-1994")


def test_valid_date_of_birth_iso():
    assert FieldValidator.validate_date_of_birth("1994-08-15")


def test_invalid_date_of_birth():
    assert not FieldValidator.validate_date_of_birth("32/15/1994")


def test_invalid_date_format():
    assert not FieldValidator.validate_date_of_birth("1994 August 15")
