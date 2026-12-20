
from abc import ABC, abstractmethod

from edge_document_ai.schemas.document import OCRResult


class OCRProvider(ABC):

    @abstractmethod
    def extract(self, document) -> OCRResult:
        pass


class DocumentClassifier(ABC):

    input_type = "text"

    @abstractmethod
    def classify(self, document) -> dict:
        pass


class InformationExtractor(ABC):

    @abstractmethod
    def extract(self, text: str, document_type: str) -> dict:
        pass
