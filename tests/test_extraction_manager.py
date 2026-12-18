
from edge_document_ai.core.interfaces import InformationExtractor
from edge_document_ai.extraction.manager import ExtractionManager

class MockExtractor(InformationExtractor):
    def extract(self, text: str, document_type: str) -> dict:
        if document_type == "aadhaar":
            return {
                "name": "Rahul Sharma",
                "date_of_birth": "15-08-2002",
                "aadhaar_number": "XXXX XXXX XXXX"
            }
        return {}

def test_extraction_manager():
    manager = ExtractionManager()
    manager.register("mock", MockExtractor())

    result = manager.extract(
        "mock",
        "Aadhaar Number: XXXX XXXX XXXX",
        "aadhaar"
    )

    assert result["name"] == "Rahul Sharma"
    assert result["date_of_birth"] == "15-08-2002"
    assert result["aadhaar_number"] == "XXXX XXXX XXXX"
