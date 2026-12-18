
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "benchmark_worker.py"
IMAGE_DIR = ROOT / "images"
RESULTS_DIR = ROOT / "results"
OUTPUT_FILE = RESULTS_DIR / "isolated_benchmark_results.csv"

DOCUMENTS = {
    "aadhaar": IMAGE_DIR / "aadhaar" / "aadhaar1_page1_processed.png",
    "pan": IMAGE_DIR / "pan" / "pan1_page1_processed.png"
}

ENGINES = ["tesseract", "paddleocr"]
ITERATIONS = 3


def run_worker(engine, document_type, image_path):
    command = [
        sys.executable,
        str(WORKER),
        engine,
        document_type,
        str(image_path)
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False
    )

    if process.returncode != 0:
        raise RuntimeError(
            f"{engine} failed on {document_type}:\n{process.stderr}"
        )

    for line in reversed(process.stdout.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue

    raise RuntimeError(
        f"No valid JSON output from {engine} on {document_type}:\n"
        f"{process.stdout}"
    )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for document_type, image_path in DOCUMENTS.items():
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        for engine in ENGINES:
            print(f"\nBenchmarking {engine} on {document_type}")

            runs = []

            for iteration in range(1, ITERATIONS + 1):
                print(f"Iteration {iteration}/{ITERATIONS}")

                result = run_worker(
                    engine,
                    document_type,
                    image_path
                )

                runs.append(result)

                print(
                    f"Latency: {result['latency_ms']} ms | "
                    f"Peak memory: {result['peak_memory_mb']} MB | "
                    f"Accuracy: {result['correct_fields']}/"
                    f"{result['total_fields']}"
                )

            average_latency = mean(
                run["latency_ms"] for run in runs
            )

            average_memory = mean(
                run["peak_memory_mb"] for run in runs
            )

            average_accuracy = mean(
                run["field_accuracy_percent"] for run in runs
            )

            summary = {
                "document": document_type,
                "engine": engine,
                "iterations": ITERATIONS,
                "average_latency_ms": round(average_latency, 2),
                "min_latency_ms": round(
                    min(run["latency_ms"] for run in runs), 2
                ),
                "max_latency_ms": round(
                    max(run["latency_ms"] for run in runs), 2
                ),
                "average_peak_memory_mb": round(average_memory, 2),
                "max_peak_memory_mb": round(
                    max(run["peak_memory_mb"] for run in runs), 2
                ),
                "average_field_accuracy_percent": round(
                    average_accuracy, 2
                ),
                "field_results": json.dumps(
                    runs[-1]["field_results"]
                ),
                "extracted_text": runs[-1]["extracted_text"]
            }

            all_results.append(summary)

            print("\nSummary:")
            print(json.dumps(summary, indent=2))

    fieldnames = [
        "document",
        "engine",
        "iterations",
        "average_latency_ms",
        "min_latency_ms",
        "max_latency_ms",
        "average_peak_memory_mb",
        "max_peak_memory_mb",
        "average_field_accuracy_percent",
        "field_results",
        "extracted_text"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print("\nIsolated benchmark completed.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
