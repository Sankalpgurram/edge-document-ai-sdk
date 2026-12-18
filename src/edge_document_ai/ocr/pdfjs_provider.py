
import json
import shutil
import subprocess
from pathlib import Path

from edge_document_ai.core.interfaces import OCRProvider
from edge_document_ai.schemas.document import OCRResult, OCRRegion
from edge_document_ai.exceptions.errors import (
    InvalidInputError,
    InvalidModelOutputError
)


class PDFJSProvider(OCRProvider):

    def __init__(self, node_executable=None):
        self.node_executable = (
            node_executable or shutil.which("node")
        )

        if not self.node_executable:
            raise InvalidInputError(
                "Node.js executable was not found"
            )

        self.bridge_path = (
            Path(__file__).parent
            / "native"
            / "pdfjs_bridge.mjs"
        )

        if not self.bridge_path.is_file():
            raise InvalidInputError(
                "PDF.js bridge implementation was not found"
            )

    def extract(self, document) -> OCRResult:
        if document is None:
            raise InvalidInputError("Document cannot be None")

        document_path = Path(document).expanduser()

        if not document_path.is_file():
            raise InvalidInputError(
                "Document file does not exist"
            )

        if document_path.suffix.lower() != ".pdf":
            raise InvalidInputError(
                "PDF.js provider accepts PDF files only"
            )

        result = subprocess.run(
            [
                self.node_executable,
                str(self.bridge_path),
                str(document_path.resolve())
            ],
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode != 0:
            raise InvalidModelOutputError(
                f"PDF.js extraction failed: {result.stderr.strip()}"
            )

        try:
            output = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise InvalidModelOutputError(
                "PDF.js returned invalid JSON"
            ) from error

        if not isinstance(output, dict):
            raise InvalidModelOutputError(
                "PDF.js returned an invalid response"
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
                "PDF.js returned incomplete metadata"
            )

        if not isinstance(output["full_text"], str):
            raise InvalidModelOutputError(
                "PDF.js returned invalid full text"
            )

        if not isinstance(output["regions"], list):
            raise InvalidModelOutputError(
                "PDF.js returned invalid regions"
            )

        regions = []

        for item in output["regions"]:
            if not isinstance(item, dict):
                raise InvalidModelOutputError(
                    "PDF.js returned an invalid region"
                )

            try:
                regions.append(
                    OCRRegion(
                        text=item["text"],
                        confidence=item.get("confidence"),
                        bounding_box=item.get("bounding_box"),
                        page_number=item.get("page_number")
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise InvalidModelOutputError(
                    "PDF.js returned malformed region metadata"
                ) from error

        return OCRResult(
            engine="pdfjs",
            full_text=output["full_text"],
            regions=regions,
            language=output["language"],
            processing_time_ms=output["processing_time_ms"]
        )
