
import json

from pathlib import Path

from edge_document_ai.core.pipeline import DocumentAI
from edge_document_ai.classification.tfidf_classifier import TfidfLogisticRegressionClassifier
from edge_document_ai.extraction.rule_based_extractor import RuleBasedExtractor
from edge_document_ai.ocr.paddleocr_provider import PaddleOCREngine


ROOT = Path(__file__).resolve().parents[1]

DOCUMENT = ROOT.parent / "datasets/input/pan1_page1_rotated.png"

MODEL = ROOT / "models/tfidf_logistic_regression.joblib"


def main():
    print("\n" + "=" * 60)
    print("          EDGE DOCUMENT AI SDK - PAN LIVE DEMO")
    print("=" * 60)

    classifier = TfidfLogisticRegressionClassifier.load(MODEL)
    ocr_provider = PaddleOCREngine(language="en", device="cpu")

    document_ai = DocumentAI()

    document_ai.classification_manager.register("tfidf", classifier)
    document_ai.extraction_manager.register("rules", RuleBasedExtractor())

    document_ai.configuration_manager.register(
        "pan",
        ["pan_number", "name", "date_of_birth"]
    )

    print("\n[1/4] Running OCR...")

    ocr_result = ocr_provider.extract(DOCUMENT)

    print(f"OCR engine: {ocr_result.engine}")
    print(f"Processing time: {ocr_result.processing_time_ms:.2f} ms")
    print(f"Detected regions: {len(ocr_result.regions)}")

    print("\n[2/4] Running classification...")

    print("\n[3/4] Verifying document and extracting fields...")

    result = document_ai.process(
        ocr_result=ocr_result,
        expected_document="pan",
        classifier="tfidf",
        extractor="rules"
    )

    print(f"Detected document: {result.detected_document}")
    print(f"Classification confidence: {result.classification_confidence}")

    print("\n[4/4] Final result")

    print(json.dumps(result.to_dict(), indent=4, default=str))

    print("\n" + "=" * 60)
    print(f"DEMO STATUS: {result.status.upper()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
