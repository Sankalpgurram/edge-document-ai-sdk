
from edge_document_ai.core.interfaces import InformationExtractor
from edge_document_ai.exceptions.errors import (
    ComponentNotFoundError,
    InvalidInputError,
    InvalidModelOutputError,
    ModelExecutionError
)


class ExtractionManager:

    def __init__(self):
        self.extractors = {}

    def register(self, name: str, extractor: InformationExtractor):

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Extractor name must be a non-empty string")

        if not isinstance(extractor, InformationExtractor):
            raise TypeError("Extractor must implement InformationExtractor")

        normalized_name = name.strip().casefold()
        self.extractors[normalized_name] = extractor

    def get_extractor(self, name: str) -> InformationExtractor:

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Extractor name must be a non-empty string")

        normalized_name = name.strip().casefold()

        if normalized_name not in self.extractors:
            raise ComponentNotFoundError(
                f"Extractor '{name}' is not registered"
            )

        return self.extractors[normalized_name]


    def extract(
        self,
        name: str,
        text: str,
        document_type: str,
        regions: list = None
    ) -> dict:

        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError("Extraction text must be non-empty")

        if not isinstance(document_type, str) or not document_type.strip():
            raise InvalidInputError("Document type must be non-empty")

        extractor = self.get_extractor(name)

        try:
            region_method = getattr(
                extractor,
                "extract_with_regions",
                None
            )

            if callable(region_method) and regions is not None:
                result = region_method(
                    text,
                    document_type.strip(),
                    regions
                )
            else:
                result = extractor.extract(
                    text,
                    document_type.strip()
                )

        except Exception as error:
            raise ModelExecutionError(
                f"Extractor '{name}' failed during execution"
            ) from error

        if not isinstance(result, dict):
            raise InvalidModelOutputError(
                "Extractor must return a dictionary"
            )

        validated_result = {}

        for field_name, value in result.items():

            if not isinstance(field_name, str) or not field_name.strip():
                raise InvalidModelOutputError(
                    "Extracted field names must be non-empty strings"
                )

            if value is not None and not isinstance(value, str):
                raise InvalidModelOutputError(
                    f"Extracted field '{field_name}' must contain a string or None"
                )

            normalized_field_name = field_name.strip()

            if normalized_field_name in validated_result:
                raise InvalidModelOutputError(
                    f"Duplicate extracted field '{normalized_field_name}'"
                )

            validated_result[normalized_field_name] = value

        return validated_result
