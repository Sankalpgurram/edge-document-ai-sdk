
import time

from pathlib import Path
from PIL import Image
from paddleocr import PaddleOCR

from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.schemas.document import OCRResult, OCRRegion
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    InvalidModelOutputError
)


class PaddleOCREngine(OCRProvider):

    def __init__(self, language="en", device="cpu"):
        if not isinstance(language, str) or not language.strip():
            raise InvalidInputError("OCR language must be a non-empty string")

        if not isinstance(device, str) or not device.strip():
            raise InvalidInputError("Device must be a non-empty string")

        self.language = language.strip()
        self.device = device.strip()

        recognition_model = (
            "en_PP-OCRv5_mobile_rec"
            if self.language == "en"
            else "PP-OCRv5_mobile_rec"
        )

        self.engine = PaddleOCR(
            device=self.device,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name=recognition_model,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False
        )

    def extract(self, document) -> OCRResult:
        if document is None:
            raise InvalidInputError("Document cannot be None")

        if not isinstance(document, (str, Path)):
            raise InvalidInputError(
                "PaddleOCR currently expects an image file path"
            )

        document_path = Path(document)

        if not document_path.is_file():
            raise InvalidInputError("Document file does not exist")

        try:
            with Image.open(document_path) as image:
                image_width, image_height = image.size
        except Exception as error:
            raise InvalidInputError(
                "Unable to read image dimensions"
            ) from error

        if image_width <= 0 or image_height <= 0:
            raise InvalidInputError("Image dimensions must be positive")

        start_time = time.perf_counter()

        output = self.engine.predict(input=str(document_path))

        if not output:
            raise InvalidModelOutputError(
                "PaddleOCR returned no output"
            )

        regions = []
        text_parts = []

        for page in output:
            if not isinstance(page, dict):
                continue

            texts = page.get("rec_texts", [])
            scores = page.get("rec_scores", [])
            boxes = page.get("rec_boxes", [])

            if not isinstance(texts, (list, tuple)):
                continue

            for index, text in enumerate(texts):
                if not isinstance(text, str) or not text.strip():
                    continue

                confidence = None

                if index < len(scores):
                    try:
                        confidence = float(scores[index])
                    except (TypeError, ValueError):
                        confidence = None

                bounding_box = None

                if index < len(boxes):
                    try:
                        box = boxes[index]

                        left = float(box[0])
                        top = float(box[1])
                        right = float(box[2])
                        bottom = float(box[3])

                        x = max(0.0, left)
                        y = max(0.0, top)
                        right = min(float(image_width), right)
                        bottom = min(float(image_height), bottom)

                        width = (right - x) / image_width
                        height = (bottom - y) / image_height

                        if width > 0 and height > 0:
                            bounding_box = [
                                x / image_width,
                                y / image_height,
                                width,
                                height
                            ]

                    except (TypeError, ValueError, IndexError):
                        bounding_box = None

                regions.append(
                    OCRRegion(
                        text=text.strip(),
                        confidence=confidence,
                        bounding_box=bounding_box,
                        page_number=1
                    )
                )

                text_parts.append(text.strip())

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return OCRResult(
            engine="paddleocr",
            full_text=" ".join(text_parts),
            regions=regions,
            language=self.language,
            processing_time_ms=processing_time
        )
