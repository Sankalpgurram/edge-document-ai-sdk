
from abc import ABC, abstractmethod

from edge_document_ai.schemas.document import OCRResult


class OCRProvider(ABC):

    @abstractmethod
    def extract(self, document) -> OCRResult:
        pass


class DocumentClassifier(ABC):

    @abstractmethod
    def classify(self, text: str) -> dict:
        pass


class InformationExtractor(ABC):

    @abstractmethod
    def extract(self, text: str, document_type: str) -> dict:
        pass
