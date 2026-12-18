
import time

import pytesseract

from PIL import Image
from pytesseract import Output

from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.schemas.document import OCRResult, OCRRegion
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    InvalidModelOutputError
)


class TesseractOCR(OCRProvider):

    def __init__(self, languages="eng", config="--oem 3 --psm 3"):
        if not isinstance(languages, str) or not languages.strip():
            raise InvalidInputError("OCR languages must be a non-empty string")

        if not isinstance(config, str):
            raise InvalidInputError("Tesseract configuration must be a string")

        self.languages = languages.strip()
        self.config = config

    def extract(self, document) -> OCRResult:
        if document is None:
            raise InvalidInputError("Document cannot be None")

        try:
            if isinstance(document, Image.Image):
                image_width, image_height = document.size
            else:
                with Image.open(document) as image:
                    image_width, image_height = image.size
        except Exception as error:
            raise InvalidInputError(
                "Unable to read image dimensions"
            ) from error

        if image_width <= 0 or image_height <= 0:
            raise InvalidInputError("Image dimensions must be positive")

        start_time = time.perf_counter()

        data = pytesseract.image_to_data(
            document,
            lang=self.languages,
            config=self.config,
            output_type=Output.DICT
        )

        required_keys = [
            "text",
            "conf",
            "left",
            "top",
            "width",
            "height",
            "page_num"
        ]

        if not isinstance(data, dict) or not all(
            key in data for key in required_keys
        ):
            raise InvalidModelOutputError(
                "Tesseract returned incomplete OCR metadata"
            )

        output_lengths = {
            len(data[key])
            for key in required_keys
        }

        if len(output_lengths) != 1:
            raise InvalidModelOutputError(
                "Tesseract returned inconsistent OCR metadata"
            )

        regions = []
        text_parts = []

        for i, text in enumerate(data["text"]):
            if not isinstance(text, str):
                continue

            cleaned_text = text.strip()

            try:
                confidence = float(data["conf"][i])
                left = float(data["left"][i])
                top = float(data["top"][i])
                width = float(data["width"][i])
                height = float(data["height"][i])
                page_number = int(data["page_num"][i])
            except (TypeError, ValueError):
                continue

            if not cleaned_text or not 0 <= confidence <= 100:
                continue

            x = max(0.0, left)
            y = max(0.0, top)
            right = min(float(image_width), left + width)
            bottom = min(float(image_height), top + height)

            normalized_width = (right - x) / image_width
            normalized_height = (bottom - y) / image_height

            if normalized_width <= 0 or normalized_height <= 0:
                continue

            regions.append(
                OCRRegion(
                    text=cleaned_text,
                    confidence=confidence / 100,
                    bounding_box=[
                        x / image_width,
                        y / image_height,
                        normalized_width,
                        normalized_height
                    ],
                    page_number=page_number
                )
            )

            text_parts.append(cleaned_text)

        processing_time = (time.perf_counter() - start_time) * 1000

        return OCRResult(
            engine="tesseract",
            full_text=" ".join(text_parts),
            regions=regions,
            language=self.languages,
            processing_time_ms=processing_time
        )
