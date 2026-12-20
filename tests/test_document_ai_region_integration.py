
from edge_document_ai.core.interfaces import InformationExtractor
from edge_document_ai.core.pipeline import DocumentAI
from edge_document_ai.extraction.rule_based_extractor import RuleBasedExtractor
from edge_document_ai.schemas.document import OCRRegion, OCRResult


def make_region(text, x, y, width, height, confidence=0.95, page=1):
    return OCRRegion(
        text=text,
        confidence=confidence,
        bounding_box=[x, y, width, height],
        page_number=page
    )


def test_regions_travel_through_document_ai_pipeline():
    ai = DocumentAI()

    extractor = RuleBasedExtractor()
    ai.extraction_manager.register("rule_based", extractor)

    ai.classification_manager.classify = lambda name, text: {
        "document_type": "aadhaar",
        "confidence": 0.95
    }

    ai.validator.validate = lambda expected, detected: {
        "status": "success",
        "reason": None,
        "document_match": True,
        "message": "Document type verified"
    }

    ai.configuration_manager.get_required_fields = (
        lambda document_type: ["name"]
    )

    ai.field_validation_manager.validate = (
        lambda document_type, data: []
    )

    ocr_result = OCRResult(
        engine="synthetic",
        full_text="Gender: Male 123456789012",
        regions=[
            make_region(
                "RAHUL KUMAR",
                0.30, 0.40, 0.20, 0.03
            ),
            make_region(
                "Date of Birth",
                0.31, 0.48, 0.20, 0.03
            )
        ]
    )

    result = ai.process(
        ocr_result=ocr_result,
        expected_document="aadhaar",
        classifier="synthetic_classifier",
        extractor="rule_based"
    )

    assert result.status == "success"
    assert result.fields["name"].value == "RAHUL KUMAR"
    assert result.missing_fields == []
    assert result.ocr_result.regions == ocr_result.regions


class TextOnlyExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {
            "name": "RAHUL KUMAR"
        }


def test_text_only_extractor_remains_compatible():
    ai = DocumentAI()

    ai.extraction_manager.register(
        "text_only",
        TextOnlyExtractor()
    )

    regions = [
        make_region(
            "AMIT KUMAR",
            0.30, 0.40, 0.20, 0.03
        )
    ]

    result = ai.extraction_manager.extract(
        "text_only",
        "Sample Aadhaar text",
        "aadhaar",
        regions=regions
    )

    assert result["name"] == "RAHUL KUMAR"


def test_pan_region_extraction_through_document_ai_pipeline():
    ai = DocumentAI()

    extractor = RuleBasedExtractor()
    ai.extraction_manager.register("rule_based", extractor)

    ai.classification_manager.classify = lambda name, text: {
        "document_type": "pan",
        "confidence": 0.95
    }

    ai.validator.validate = lambda expected, detected: {
        "status": "success",
        "reason": None,
        "document_match": True,
        "message": "Document type verified"
    }

    ai.configuration_manager.get_required_fields = (
        lambda document_type: [
            "pan_number",
            "name",
            "father_name",
            "date_of_birth"
        ]
    )

    ai.field_validation_manager.validate = (
        lambda document_type, data: []
    )

    ocr_result = OCRResult(
        engine="synthetic",
        full_text=(
            "Permanent Account Number Card\n"
            "ABCDE1234F\n"
            "/ Name\n"
            "211 212\n"
            "RAHUL KUMAR\n"
            "/ Fathers Name\n"
            "11 162\n"
            "SURESH KUMAR\n"
            "/Date of Birth\n"
            "15/08/1994"
        ),
        regions=[
            make_region("/ Name", 0.3901, 0.4832, 0.0689, 0.0227, 0.8382),
            make_region("211 212", 0.3901, 0.5050, 0.0814, 0.0336, 0.3989),
            make_region("RAHUL KUMAR", 0.3907, 0.5353, 0.1122, 0.0227, 0.9997),
            make_region("/ Fathers Name", 0.3901, 0.5689, 0.1568, 0.0261, 0.8932),
            make_region("11 162", 0.3907, 0.5941, 0.0814, 0.0319, 0.5813),
            make_region("SURESH KUMAR", 0.3919, 0.6235, 0.1241, 0.0227, 0.9999),
            make_region("/Date of Birth", 0.3901, 0.6588, 0.1556, 0.0202, 0.8088),
            make_region("15/08/1994", 0.3919, 0.6824, 0.0861, 0.0227, 0.9999)
        ]
    )

    result = ai.process(
        ocr_result=ocr_result,
        expected_document="pan",
        classifier="synthetic_classifier",
        extractor="rule_based"
    )

    assert result.status == "success"
    assert result.detected_document == "pan"
    assert result.document_match is True
    assert result.fields["pan_number"].value == "ABCDE1234F"
    assert result.fields["name"].value == "RAHUL KUMAR"
    assert result.fields["father_name"].value == "SURESH KUMAR"
    assert result.fields["date_of_birth"].value == "15/08/1994"
    assert result.missing_fields == []
