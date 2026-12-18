
import csv
import gc
import json
import re
import threading
import time
from pathlib import Path

import psutil

from edge_document_ai.ocr.tesseract_provider import TesseractOCR
from edge_document_ai.ocr.paddleocr_provider import PaddleOCREngine


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "images"
GROUND_TRUTH_DIR = ROOT / "ground_truth"
RESULTS_DIR = ROOT / "results"
OUTPUT_FILE = RESULTS_DIR / "benchmark_results.csv"

DOCUMENTS = {
    "aadhaar": IMAGE_DIR / "aadhaar" / "aadhaar1_page1_processed.png",
    "pan": IMAGE_DIR / "pan" / "pan1_page1_processed.png"
}

PROCESS = psutil.Process()


def normalize_text(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def field_matches(expected, extracted):
    expected_normalized = normalize_text(expected)
    extracted_normalized = normalize_text(extracted)

    return (
        bool(expected_normalized)
        and expected_normalized in extracted_normalized
    )


def measure_memory(function):
    baseline = PROCESS.memory_info().rss
    peak = [baseline]
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            peak[0] = max(peak[0], PROCESS.memory_info().rss)
            stop_event.wait(0.005)

    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()

    start = time.perf_counter()

    try:
        result = function()
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        stop_event.set()
        monitor_thread.join()
        peak[0] = max(peak[0], PROCESS.memory_info().rss)

    return result, elapsed, baseline, peak[0]


def run_engine(engine_name, engine):
    rows = []

    for document_type, image_path in DOCUMENTS.items():
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        ground_truth_path = GROUND_TRUTH_DIR / f"{document_type}.json"

        with open(ground_truth_path, encoding="utf-8") as file:
            ground_truth = json.load(file)

        result, latency, baseline, peak = measure_memory(
            lambda: engine.extract(str(image_path))
        )

        expected_fields = ground_truth["fields"]

        field_results = {
            field: field_matches(value, result.full_text)
            for field, value in expected_fields.items()
        }

        correct_fields = sum(field_results.values())
        total_fields = len(field_results)

        rows.append({
            "document": document_type,
            "engine": engine_name,
            "latency_ms": round(latency, 2),
            "provider_processing_time_ms": round(result.processing_time_ms, 2),
            "baseline_memory_mb": round(baseline / (1024 * 1024), 2),
            "peak_memory_mb": round(peak / (1024 * 1024), 2),
            "memory_increase_mb": round((peak - baseline) / (1024 * 1024), 2),
            "correct_fields": correct_fields,
            "total_fields": total_fields,
            "field_accuracy_percent": round(
                correct_fields / total_fields * 100, 2
            ) if total_fields else 0,
            "field_results": json.dumps(field_results),
            "extracted_text": result.full_text
        })

        print(f"\nDocument: {document_type}")
        print(f"Engine: {engine_name}")
        print(f"Latency: {latency:.2f} ms")
        print(f"Peak memory: {peak / (1024 * 1024):.2f} MB")
        print(f"Field accuracy: {correct_fields}/{total_fields}")
        print(f"Field results: {field_results}")
        print(f"Extracted text: {result.full_text}")

    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    engines = [
        ("tesseract", lambda: TesseractOCR(config="--oem 3 --psm 6")),
        ("paddleocr", lambda: PaddleOCREngine(language="en", device="cpu"))
    ]

    for engine_name, engine_factory in engines:
        print(f"\nInitializing {engine_name}...")
        engine = engine_factory()

        all_rows.extend(run_engine(engine_name, engine))

        del engine
        gc.collect()

    fieldnames = [
        "document",
        "engine",
        "latency_ms",
        "provider_processing_time_ms",
        "baseline_memory_mb",
        "peak_memory_mb",
        "memory_increase_mb",
        "correct_fields",
        "total_fields",
        "field_accuracy_percent",
        "field_results",
        "extracted_text"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nBenchmark completed.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
