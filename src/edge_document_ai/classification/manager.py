
import math
from pathlib import Path

from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.exceptions.errors import (
    ComponentNotFoundError,
    InvalidInputError,
    InvalidModelOutputError,
    ModelExecutionError
)


class ClassificationManager:

    def __init__(self):
        self.classifiers = {}

    def register(self, name: str, classifier: DocumentClassifier):

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Classifier name must be a non-empty string")

        if not isinstance(classifier, DocumentClassifier):
            raise TypeError("Classifier must implement DocumentClassifier")

        if classifier.input_type not in ("text", "image"):
            raise InvalidInputError("Classifier input_type must be text or image")

        self.classifiers[name.strip().casefold()] = classifier

    def get_classifier(self, name: str) -> DocumentClassifier:

        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError("Classifier name must be a non-empty string")

        normalized_name = name.strip().casefold()

        if normalized_name not in self.classifiers:
            raise ComponentNotFoundError(
                f"Classifier '{name}' is not registered"
            )

        return self.classifiers[normalized_name]

    def classify(self, name: str, document) -> dict:

        if isinstance(document, str) and not document.strip():
            raise InvalidInputError(
                "Classification input must be non-empty"
            )

        classifier = self.get_classifier(name)

        if classifier.input_type == "text":
            if not isinstance(document, str) or not document.strip():
                raise InvalidInputError(
                    "Classification text must be non-empty"
                )

        elif classifier.input_type == "image":
            if not isinstance(document, (str, Path)):
                raise InvalidInputError(
                    "Image classification requires an image file path"
                )

            document = Path(document)

            if not document.is_file():
                raise InvalidInputError(
                    f"Image file not found: {document}"
                )

        try:
            result = classifier.classify(document)
        except Exception as error:
            raise ModelExecutionError(
                f"Classifier '{name}' failed during execution"
            ) from error

        if not isinstance(result, dict):
            raise InvalidModelOutputError(
                "Classifier must return a dictionary"
            )

        document_type = result.get("document_type")
        confidence = result.get("confidence")

        if not isinstance(document_type, str) or not document_type.strip():
            raise InvalidModelOutputError(
                "Classifier must return a valid document_type"
            )

        if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)
        ):
            raise InvalidModelOutputError(
                "Classifier confidence must be numeric"
            )

        if confidence < 0 or confidence > 1 or not math.isfinite(confidence):
            raise InvalidModelOutputError(
                "Classifier confidence must be between 0 and 1"
            )

        return result
