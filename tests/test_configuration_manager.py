
import pytest

from edge_document_ai.configuration.manager import DocumentConfigManager
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    ConfigurationNotFoundError
)


def test_register_and_retrieve_configuration():
    manager = DocumentConfigManager()
    manager.register("aadhaar", ["uid", "name", "dob"])

    assert manager.get_required_fields("aadhaar") == ["uid", "name", "dob"]


def test_case_insensitive_document_type():
    manager = DocumentConfigManager()
    manager.register("Aadhaar", ["uid", "name"])

    assert manager.get_required_fields("AADHAAR") == ["uid", "name"]


def test_separate_document_configurations():
    manager = DocumentConfigManager()
    manager.register("aadhaar", ["uid", "name"])
    manager.register("pan", ["pan_number", "name"])

    assert manager.get_required_fields("aadhaar") == ["uid", "name"]
    assert manager.get_required_fields("pan") == ["pan_number", "name"]


def test_unknown_document_configuration():
    manager = DocumentConfigManager()

    with pytest.raises(ConfigurationNotFoundError):
        manager.get_required_fields("passport")


def test_empty_document_type():
    manager = DocumentConfigManager()

    with pytest.raises(InvalidInputError):
        manager.register("", ["uid"])


def test_empty_required_fields():
    manager = DocumentConfigManager()

    with pytest.raises(InvalidInputError):
        manager.register("aadhaar", [])


def test_invalid_required_fields():
    manager = DocumentConfigManager()

    with pytest.raises(InvalidInputError):
        manager.register("aadhaar", ["uid", "", 123])


def test_duplicate_required_fields():
    manager = DocumentConfigManager()

    with pytest.raises(InvalidInputError):
        manager.register("aadhaar", ["uid", "name", "uid"])


def test_returned_configuration_is_independent():
    manager = DocumentConfigManager()
    manager.register("aadhaar", ["uid", "name"])

    fields = manager.get_required_fields("aadhaar")
    fields.append("dob")

    assert manager.get_required_fields("aadhaar") == ["uid", "name"]


def test_re_register_document_configuration():
    manager = DocumentConfigManager()
    manager.register("aadhaar", ["uid", "name"])
    manager.register("aadhaar", ["uid", "name", "dob"])

    assert manager.get_required_fields("aadhaar") == ["uid", "name", "dob"]


def test_document_type_whitespace_normalization():
    manager = DocumentConfigManager()
    manager.register(" aadhaar ", ["uid", "name"])

    assert manager.get_required_fields("aadhaar") == ["uid", "name"]


def test_invalid_document_type_retrieval():
    manager = DocumentConfigManager()

    with pytest.raises(InvalidInputError):
        manager.get_required_fields("")


def test_configuration_isolation():
    manager = DocumentConfigManager()
    manager.register("aadhaar", ["uid"])
    manager.register("pan", ["pan_number"])

    aadhaar_fields = manager.get_required_fields("aadhaar")
    pan_fields = manager.get_required_fields("pan")

    assert aadhaar_fields == ["uid"]
    assert pan_fields == ["pan_number"]
