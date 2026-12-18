
from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.exceptions.errors import (
    ComponentNotFoundError,
    InvalidInputError,
    ModelExecutionError
)
from edge_document_ai.schemas.document import OCRResult


class OCRManager:

    def __init__(self):
        self.providers = {}

    def register(self, name: str, provider: OCRProvider):

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Provider name must be a non-empty string")

        if not isinstance(provider, OCRProvider):
            raise TypeError("Provider must implement OCRProvider")

        normalized_name = name.strip().casefold()
        self.providers[normalized_name] = provider

    def get_provider(self, name: str) -> OCRProvider:

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Provider name must be a non-empty string")

        normalized_name = name.strip().casefold()

        if normalized_name not in self.providers:
            raise ComponentNotFoundError(
                f"OCR provider '{name}' is not registered"
            )

        return self.providers[normalized_name]

    def extract(self, name: str, document) -> OCRResult:

        if document is None:
            raise InvalidInputError("Document cannot be None")

        provider = self.get_provider(name)

        try:
            result = provider.extract(document)
        except Exception as error:
            raise ModelExecutionError(
                f"OCR provider '{name}' failed during execution"
            ) from error

        if not isinstance(result, OCRResult):
            raise InvalidInputError(
                "OCR provider must return an OCRResult instance"
            )

        return result
