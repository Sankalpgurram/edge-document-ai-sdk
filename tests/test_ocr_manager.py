
from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.ocr.manager import OCRManager
from edge_document_ai.schemas.document import OCRResult, OCRRegion

class MockOCR(OCRProvider):
    def extract(self, document) -> OCRResult:
        return OCRResult(
            engine="mock",
            full_text="Name: Rahul Sharma\nDOB: 15-08-2002",
            regions=[
                OCRRegion(text="Name: Rahul Sharma", confidence=0.98),
                OCRRegion(text="DOB: 15-08-2002", confidence=0.96)
            ]
        )

def test_ocr_manager():
    manager = OCRManager()
    manager.register("mock", MockOCR())

    result = manager.extract("mock", "sample.jpg")

    assert result.engine == "mock"
    assert "Rahul Sharma" in result.full_text
    assert len(result.regions) == 2
