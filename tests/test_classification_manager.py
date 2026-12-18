
from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.classification.manager import ClassificationManager

class MockClassifier(DocumentClassifier):
    def classify(self, text: str) -> dict:
        if "Aadhaar" in text:
            return {
                "document_type": "aadhaar",
                "confidence": 0.98
            }
        if "Permanent Account Number" in text:
            return {
                "document_type": "pan",
                "confidence": 0.97
            }
        return {
            "document_type": "unknown",
            "confidence": 0.0
        }

def test_classification_manager():
    manager = ClassificationManager()
    manager.register("mock", MockClassifier())

    text = "GOVERNMENT OF INDIA\nAadhaar Number: XXXX XXXX XXXX"

    result = manager.classify("mock", text)

    assert result["document_type"] == "aadhaar"
    assert result["confidence"] == 0.98
