from edge_document_ai.exceptions.errors import InvalidInputError


class DocumentValidator:

    def validate(self, expected_document: str, detected_document: str) -> dict:

        if not isinstance(expected_document, str) or not expected_document.strip():
            raise InvalidInputError(
                "Expected document type must be a non-empty string"
            )

        if detected_document is None:
            return {
                "status": "rejected",
                "document_match": None,
                "reason": "classification_failed",
                "message": "Unable to identify the uploaded document"
            }

        if not isinstance(detected_document, str):
            raise InvalidInputError(
                "Detected document type must be a string or None"
            )

        if not detected_document.strip():
            return {
                "status": "rejected",
                "document_match": None,
                "reason": "classification_failed",
                "message": "Unable to identify the uploaded document"
            }

        if expected_document.strip().casefold() == detected_document.strip().casefold():
            return {
                "status": "success",
                "document_match": True,
                "reason": None,
                "message": "Document type matches"
            }

        return {
            "status": "rejected",
            "document_match": False,
            "reason": "document_mismatch",
            "message": "Uploaded document does not match the expected document"
        }