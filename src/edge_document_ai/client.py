
from edge_document_ai.core.pipeline import DocumentAI
from edge_document_ai.ocr.manager import OCRManager
from edge_document_ai.core.interfaces import (
    OCRProvider,
    DocumentClassifier,
    InformationExtractor
)
from edge_document_ai.schemas.document import DocumentResult
from edge_document_ai.exceptions.errors import InvalidInputError


class DocumentAIClient:

    def __init__(
        self,
        ocr_engine: str,
        classifier: str,
        extractor: str
    ):
        self._validate_name(ocr_engine, "OCR engine")
        self._validate_name(classifier, "Classifier")
        self._validate_name(extractor, "Extractor")

        self.ocr_engine = ocr_engine.strip()
        self.classifier = classifier.strip()
        self.extractor = extractor.strip()

        self.ocr_manager = OCRManager()
        self.pipeline = DocumentAI()

    @staticmethod
    def _validate_name(name: str, component: str):
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError(
                f"{component} name must be a non-empty string"
            )

    def register_ocr_provider(
        self,
        provider: OCRProvider
    ):
        self.ocr_manager.register(self.ocr_engine, provider)

    def register_classifier(
        self,
        classifier: DocumentClassifier
    ):
        self.pipeline.classification_manager.register(
            self.classifier,
            classifier
        )

    def register_extractor(
        self,
        extractor: InformationExtractor
    ):
        self.pipeline.extraction_manager.register(
            self.extractor,
            extractor
        )

    def configure_document(
        self,
        document_type: str,
        required_fields: list[str]
    ):
        self.pipeline.configuration_manager.register(
            document_type,
            required_fields
        )

    def process(
        self,
        document,
        expected_document: str
    ) -> DocumentResult:
        ocr_result = self.ocr_manager.extract(
            self.ocr_engine,
            document
        )

        return self.pipeline.process(
            ocr_result=ocr_result,
            expected_document=expected_document,
            classifier=self.classifier,
            extractor=self.extractor
        )
