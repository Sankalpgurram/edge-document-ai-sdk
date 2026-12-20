
from edge_document_ai import DocumentAI, OCRResult
from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.extraction import RuleBasedExtractor


class MockAadhaarClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        return {
            "document_type": "aadhaar",
            "confidence": 0.98
        }


def test_complete_aadhaar_pipeline():

    document_ai = DocumentAI()

    document_ai.classification_manager.register(
        "aadhaar_classifier",
        MockAadhaarClassifier()
    )

    document_ai.extraction_manager.register(
        "rule_based",
        RuleBasedExtractor()
    )

    document_ai.configuration_manager.register(
        "aadhaar",
        [
            "name",
            "date_of_birth",
            "gender",
            "aadhaar_number",
            "father_name",
            "address"
        ]
    )

    ocr_result = OCRResult(
        engine="tesseract",
        full_text="""
        GOVERNMENT OF INDIA
        Name: Rahul Kumar
        Date of Birth: 15-08-1994
        Gender: Male
        Aadhaar Number: 0000 1111 2222
        Father's Name: Suresh Kumar
        Address: 123 Civil Lines, Lucknow
        """,
        regions=[],
        language="eng",
        processing_time_ms=500
    )

    result = document_ai.process(
        ocr_result=ocr_result,
        expected_document="aadhaar",
        classifier="aadhaar_classifier",
        extractor="rule_based"
    )

    assert result.status == "success"
    assert result.detected_document == "aadhaar"
    assert result.document_match is True
    assert result.missing_fields == []
    assert result.fields["name"].value == "Rahul Kumar"
    assert result.fields["aadhaar_number"].value == "0000 1111 2222"
