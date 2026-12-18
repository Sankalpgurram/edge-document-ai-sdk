
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.schemas.document import OCRResult, OCRRegion
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    InvalidModelOutputError
)


class AppleVisionOCR(OCRProvider):

    def __init__(self, recognition_level="accurate", language="en-US"):
        if platform.system() != "Darwin":
            raise InvalidInputError(
                "Apple Vision OCR is supported only on macOS"
            )

        if recognition_level not in ("accurate", "fast"):
            raise InvalidInputError(
                "Recognition level must be 'accurate' or 'fast'"
            )

        if not isinstance(language, str) or not language.strip():
            raise InvalidInputError(
                "OCR language must be a non-empty string"
            )

        self.recognition_level = recognition_level
        self.language = language.strip()

        self.source_path = (
            Path(__file__).parent / "native" / "apple_vision.swift"
        )

        if not self.source_path.exists():
            raise InvalidInputError(
                "Apple Vision Swift implementation was not found"
            )

        self.executable_path = (
            Path(tempfile.gettempdir()) / "edge_document_ai_apple_vision"
        )

        self._compile_bridge()

    def _compile_bridge(self):
        result = subprocess.run(
            [
                "swiftc",
                str(self.source_path),
                "-o",
                str(self.executable_path)
            ],
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode != 0:
            raise InvalidModelOutputError(
                f"Apple Vision bridge compilation failed: {result.stderr}"
            )

    def extract(self, document) -> OCRResult:
        if document is None:
            raise InvalidInputError("Document cannot be None")

        image_path = Path(document).expanduser()

        if not image_path.is_file():
            raise InvalidInputError(
                f"Image file does not exist: {image_path}"
            )

        start_time = time.perf_counter()

        result = subprocess.run(
            [
                str(self.executable_path),
                str(image_path.resolve()),
                self.recognition_level,
                self.language
            ],
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode != 0:
            raise InvalidModelOutputError(
                f"Apple Vision OCR failed: {result.stderr.strip()}"
            )

        try:
            output = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise InvalidModelOutputError(
                "Apple Vision returned invalid JSON"
            ) from error

        if not isinstance(output, dict):
            raise InvalidModelOutputError(
                "Apple Vision returned an invalid response"
            )

        required_keys = {
            "engine",
            "full_text",
            "regions",
            "language",
            "processing_time_ms"
        }

        if not required_keys.issubset(output):
            raise InvalidModelOutputError(
                "Apple Vision returned incomplete OCR metadata"
            )

        if not isinstance(output["full_text"], str):
            raise InvalidModelOutputError(
                "Apple Vision returned invalid full text"
            )

        if not isinstance(output["regions"], list):
            raise InvalidModelOutputError(
                "Apple Vision returned invalid regions"
            )

        regions = []

        for item in output["regions"]:
            if not isinstance(item, dict):
                raise InvalidModelOutputError(
                    "Apple Vision returned an invalid OCR region"
                )

            try:
                regions.append(
                    OCRRegion(
                        text=item["text"],
                        confidence=float(item["confidence"]),
                        bounding_box=[
                            float(value)
                            for value in item["bounding_box"]
                        ]
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise InvalidModelOutputError(
                    "Apple Vision returned malformed region metadata"
                ) from error

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return OCRResult(
            engine="apple_vision",
            full_text=output["full_text"],
            regions=regions,
            language=output["language"],
            processing_time_ms=processing_time
        )
