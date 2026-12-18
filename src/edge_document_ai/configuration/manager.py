
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    ConfigurationNotFoundError
)


class DocumentConfigManager:

    def __init__(self):
        self.configurations = {}

    def register(self, document_type: str, required_fields: list[str]):

        if not isinstance(document_type, str) or not document_type.strip():
            raise InvalidInputError("Document type must be a non-empty string")

        if not isinstance(required_fields, list):
            raise InvalidInputError("Required fields must be a list")

        if not required_fields:
            raise InvalidInputError("At least one required field must be configured")

        if not all(
            isinstance(field, str) and field.strip()
            for field in required_fields
        ):
            raise InvalidInputError("Every required field must be a non-empty string")

        normalized_type = document_type.strip().casefold()
        normalized_fields = [field.strip() for field in required_fields]

        if len(normalized_fields) != len(set(normalized_fields)):
            raise InvalidInputError("Required fields cannot contain duplicates")

        self.configurations[normalized_type] = normalized_fields

    def get_required_fields(self, document_type: str) -> list[str]:

        if not isinstance(document_type, str) or not document_type.strip():
            raise InvalidInputError("Document type must be a non-empty string")

        key = document_type.strip().casefold()

        if key not in self.configurations:
            raise ConfigurationNotFoundError(
                f"No configuration registered for document type '{document_type}'"
            )

        return self.configurations[key].copy()
