
import json
import sys
import time
import threading
from pathlib import Path

import psutil

from edge_document_ai.ocr.tesseract_provider import TesseractOCR
from edge_document_ai.ocr.paddleocr_provider import PaddleOCREngine


def main():
    if len(sys.argv) != 4:
        raise ValueError(
            "Usage: python benchmark_worker.py <engine> <document_type> <image_path>"
        )

    engine_name = sys.argv[1]
    document_type = sys.argv[2]
    image_path = Path(sys.argv[3])

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if engine_name == "tesseract":
        engine = TesseractOCR(config="--oem 3 --psm 6")
    elif engine_name == "paddleocr":
        engine = PaddleOCREngine(language="en", device="cpu")
    else:
        raise ValueError(f"Unsupported OCR engine: {engine_name}")

    process = psutil.Process()
    peak_memory = [process.memory_info().rss]
    stop_event = threading.Event()

    def monitor_memory():
        while not stop_event.is_set():
            current = process.memory_info().rss
            peak_memory[0] = max(peak_memory[0], current)
            stop_event.wait(0.005)

    monitor_thread = threading.Thread(target=monitor_memory)
    monitor_thread.start()

    start_time = time.perf_counter()

    try:
        result = engine.extract(str(image_path))
    finally:
        elapsed = (time.perf_counter() - start_time) * 1000
        stop_event.set()
        monitor_thread.join()
        peak_memory[0] = max(
            peak_memory[0],
            process.memory_info().rss
        )

    ground_truth_path = (
        Path(__file__).resolve().parent
        / "ground_truth"
        / f"{document_type}.json"
    )

    with open(ground_truth_path, encoding="utf-8") as file:
        ground_truth = json.load(file)

    normalized_text = "".join(
        char.lower()
        for char in result.full_text
        if char.isalnum()
    )

    field_results = {}

    for field, expected in ground_truth["fields"].items():
        normalized_expected = "".join(
            char.lower()
            for char in expected
            if char.isalnum()
        )

        field_results[field] = (
            bool(normalized_expected)
            and normalized_expected in normalized_text
        )

    correct_fields = sum(field_results.values())
    total_fields = len(field_results)

    output = {
        "document": document_type,
        "engine": engine_name,
        "latency_ms": round(elapsed, 2),
        "provider_processing_time_ms": round(result.processing_time_ms, 2),
        "peak_memory_mb": round(
            peak_memory[0] / (1024 * 1024), 2
        ),
        "correct_fields": correct_fields,
        "total_fields": total_fields,
        "field_accuracy_percent": round(
            correct_fields / total_fields * 100, 2
        ) if total_fields else 0,
        "field_results": field_results,
        "extracted_text": result.full_text
    }

    print(json.dumps(output))


if __name__ == "__main__":
    main()
