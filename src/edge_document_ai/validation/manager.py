
from edge_document_ai.validation.field_validator import FieldValidator


class FieldValidationManager:

    def __init__(self):
        self.validators = {
            "aadhaar": {
                "aadhaar_number": FieldValidator.validate_aadhaar,
                "date_of_birth": FieldValidator.validate_date_of_birth
            },
            "pan": {
                "pan_number": FieldValidator.validate_pan,
                "date_of_birth": FieldValidator.validate_date_of_birth
            }
        }

    def validate(self, document_type: str, fields: dict) -> list[str]:
        if not isinstance(document_type, str) or not document_type.strip():
            raise ValueError("Document type must be non-empty")

        if not isinstance(fields, dict):
            raise TypeError("Fields must be a dictionary")

        document_type = document_type.strip().casefold()
        rules = self.validators.get(document_type, {})
        invalid_fields = []

        for field_name, validator in rules.items():
            value = fields.get(field_name)

            if value is not None and not validator(value):
                invalid_fields.append(field_name)

        return invalid_fields
