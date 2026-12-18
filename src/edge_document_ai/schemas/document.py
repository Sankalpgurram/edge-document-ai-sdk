
from dataclasses import dataclass, field, asdict
from typing import Optional
from math import isfinite


@dataclass
class OCRRegion:
    text: str
    confidence: Optional[float] = None
    bounding_box: Optional[list[float]] = None
    page_number: int = 1

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Region text must be a non-empty string")

        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise TypeError("Confidence must be a number")

            if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
                raise ValueError("Confidence must be between 0 and 1")

        if self.bounding_box is not None:
            if not isinstance(self.bounding_box, list) or len(self.bounding_box) != 4:
                raise ValueError("Bounding box must contain four values")

            for value in self.bounding_box:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError("Bounding box values must be numbers")

                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Bounding box values must be between 0 and 1")

            x, y, width, height = self.bounding_box

            if x + width > 1.000001 or y + height > 1.000001:
                raise ValueError("Bounding box must remain within image boundaries")

        if isinstance(self.page_number, bool) or not isinstance(self.page_number, int):
            raise TypeError("Page number must be an integer")

        if self.page_number < 1:
            raise ValueError("Page number must be positive")


@dataclass
class OCRResult:
    engine: str
    full_text: str
    regions: list[OCRRegion] = field(default_factory=list)
    language: Optional[str] = None
    processing_time_ms: Optional[float] = None

    def __post_init__(self):
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise ValueError("Engine must be a non-empty string")

        if not isinstance(self.full_text, str):
            raise TypeError("Full text must be a string")

        if not isinstance(self.regions, list):
            raise TypeError("Regions must be a list")

        if not all(isinstance(region, OCRRegion) for region in self.regions):
            raise TypeError("Every region must be an OCRRegion instance")

        if self.language is not None and not isinstance(self.language, str):
            raise TypeError("Language must be a string")

        if self.processing_time_ms is not None:
            if isinstance(self.processing_time_ms, bool) or not isinstance(self.processing_time_ms, (int, float)):
                raise TypeError("Processing time must be a number")

            if not isfinite(self.processing_time_ms) or self.processing_time_ms < 0:
                raise ValueError("Processing time cannot be negative or non-finite")


@dataclass
class ExtractedField:
    value: Optional[str]
    confidence: Optional[float] = None

    def __post_init__(self):
        if self.value is not None and not isinstance(self.value, str):
            raise TypeError("Extracted field value must be a string or None")

        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise TypeError("Extraction confidence must be a number")

            if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
                raise ValueError("Extraction confidence must be between 0 and 1")


@dataclass
class DocumentResult:
    status: str
    expected_document: Optional[str]
    detected_document: Optional[str]
    document_match: Optional[bool]
    reason: Optional[str] = None
    classification_confidence: Optional[float] = None
    fields: dict[str, ExtractedField] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    ocr_result: Optional[OCRResult] = None
    message: Optional[str] = None

    def __post_init__(self):
        if self.status not in ("success", "rejected"):
            raise ValueError("Status must be 'success' or 'rejected'")

        if self.expected_document is not None and not isinstance(self.expected_document, str):
            raise TypeError("Expected document must be a string or None")

        if self.detected_document is not None and not isinstance(self.detected_document, str):
            raise TypeError("Detected document must be a string or None")

        if self.document_match is not None and not isinstance(self.document_match, bool):
            raise TypeError("Document match must be a boolean or None")

        if self.classification_confidence is not None:
            if isinstance(self.classification_confidence, bool) or not isinstance(self.classification_confidence, (int, float)):
                raise TypeError("Classification confidence must be a number")

            if not isfinite(self.classification_confidence) or not 0 <= self.classification_confidence <= 1:
                raise ValueError("Classification confidence must be between 0 and 1")

        if not isinstance(self.fields, dict):
            raise TypeError("Fields must be a dictionary")

        for name, value in self.fields.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Field names must be non-empty strings")

            if not isinstance(value, ExtractedField):
                raise TypeError("Every field must be an ExtractedField instance")

        if not isinstance(self.missing_fields, list):
            raise TypeError("Missing fields must be a list")

        if not all(isinstance(name, str) and name.strip() for name in self.missing_fields):
            raise ValueError("Missing field names must be non-empty strings")

        if self.ocr_result is not None and not isinstance(self.ocr_result, OCRResult):
            raise TypeError("OCR result must be an OCRResult instance or None")

        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("Reason must be a string or None")

        if self.message is not None and not isinstance(self.message, str):
            raise TypeError("Message must be a string or None")

    def to_dict(self):
        return asdict(self)
