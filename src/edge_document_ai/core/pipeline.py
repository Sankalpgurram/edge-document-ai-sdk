
from edge_document_ai.classification.manager import ClassificationManager
from edge_document_ai.extraction.manager import ExtractionManager
from edge_document_ai.configuration.manager import DocumentConfigManager
from edge_document_ai.verification.validator import DocumentValidator
from edge_document_ai.validation.manager import FieldValidationManager
from edge_document_ai.schemas.document import DocumentResult, ExtractedField, OCRResult
from edge_document_ai.exceptions.errors import InvalidInputError


class DocumentAI:

    def __init__(self):
        self.classification_manager = ClassificationManager()
        self.extraction_manager = ExtractionManager()
        self.validator = DocumentValidator()
        self.configuration_manager = DocumentConfigManager()
        self.field_validation_manager = FieldValidationManager()

    def process(
        self,
        ocr_result: OCRResult,
        expected_document: str,
        classifier: str,
        extractor: str
    ) -> DocumentResult:

        if not isinstance(ocr_result, OCRResult):
            raise InvalidInputError("ocr_result must be an OCRResult instance")

        if not isinstance(expected_document, str) or not expected_document.strip():
            raise InvalidInputError("Expected document must be a non-empty string")

        if not isinstance(classifier, str) or not classifier.strip():
            raise InvalidInputError("Classifier name must be a non-empty string")

        if not isinstance(extractor, str) or not extractor.strip():
            raise InvalidInputError("Extractor name must be a non-empty string")

        if not ocr_result.full_text.strip():
            return DocumentResult(
                status="rejected",
                reason="classification_failed",
                expected_document=expected_document,
                detected_document=None,
                document_match=None,
                fields={},
                missing_fields=[],
                ocr_result=ocr_result,
                message="OCR returned empty text. Please upload the document again."
            )

        classification_result = self.classification_manager.classify(
            classifier,
            ocr_result.full_text
        )

        detected_document = classification_result["document_type"]
        classification_confidence = classification_result["confidence"]

        validation_result = self.validator.validate(
            expected_document,
            detected_document
        )

        if validation_result["status"] != "success":
            return DocumentResult(
                status="rejected",
                reason=validation_result["reason"],
                expected_document=expected_document,
                detected_document=detected_document,
                document_match=validation_result["document_match"],
                classification_confidence=classification_confidence,
                fields={},
                missing_fields=[],
                ocr_result=ocr_result,
                message=validation_result["message"] + ". Please upload the correct document."
            )

        required_fields = self.configuration_manager.get_required_fields(
            detected_document
        )

        extracted_data = self.extraction_manager.extract(
            extractor,
            ocr_result.full_text,
            detected_document,
            regions=ocr_result.regions
        )

        invalid_fields = self.field_validation_manager.validate(
            detected_document,
            extracted_data
        )

        fields = {
            name: ExtractedField(
                value=None if name in invalid_fields else value
            )
            for name, value in extracted_data.items()
        }

        missing_fields = [
            field_name
            for field_name in required_fields
            if field_name not in extracted_data
            or extracted_data[field_name] is None
            or not extracted_data[field_name].strip()
            or field_name in invalid_fields
        ]

        if missing_fields:
            reason = (
                "field_validation_failed"
                if any(name in invalid_fields for name in missing_fields)
                else "extraction_incomplete"
            )

            return DocumentResult(
                status="rejected",
                reason=reason,
                expected_document=expected_document,
                detected_document=detected_document,
                document_match=True,
                classification_confidence=classification_confidence,
                fields=fields,
                missing_fields=missing_fields,
                ocr_result=ocr_result,
                message="Some required information is missing or invalid. Please upload the document again."
            )

        return DocumentResult(
            status="success",
            reason=None,
            expected_document=expected_document,
            detected_document=detected_document,
            document_match=True,
            classification_confidence=classification_confidence,
            fields=fields,
            missing_fields=[],
            ocr_result=ocr_result,
            message="Document processed successfully"
        )
