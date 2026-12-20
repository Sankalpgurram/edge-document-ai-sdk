
import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from edge_document_ai.classification.tfidf_classifier import (
    TfidfLogisticRegressionClassifier
)


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT.parent / "datasets" / "classification"
MANIFEST_PATH = DATASET_DIR / "manifest.csv"
MODEL_PATH = ROOT / "models" / "tfidf_logistic_regression.joblib"


def load_dataset():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(
            csv.DictReader(
                line for line in file if line.strip()
            )
        )

    dataset = {"train": [], "test": []}

    for row in rows:
        text_path = (
            DATASET_DIR
            / "text"
            / f"{Path(row['filename']).stem}.txt"
        )

        if not text_path.is_file():
            raise FileNotFoundError(text_path)

        text = text_path.read_text(encoding="utf-8").strip()

        if not text:
            raise ValueError(f"Empty document: {text_path}")

        split = row["split"].strip()

        if split not in dataset:
            raise ValueError(f"Invalid dataset split: {split}")

        dataset[split].append((text, row["label"].strip()))

    return dataset


def main():
    dataset = load_dataset()

    train_texts = [item[0] for item in dataset["train"]]
    train_labels = [item[1] for item in dataset["train"]]

    test_texts = [item[0] for item in dataset["test"]]
    test_labels = [item[1] for item in dataset["test"]]

    classifier = TfidfLogisticRegressionClassifier()
    classifier.fit(train_texts, train_labels)

    predictions = [
        classifier.classify(text)["document_type"]
        for text in test_texts
    ]

    print(f"Training documents: {len(train_texts)}")
    print(f"Test documents: {len(test_texts)}")
    print(f"Classes: {sorted(set(train_labels))}")
    print(f"Accuracy: {accuracy_score(test_labels, predictions):.2%}")

    print("\nClassification Report:")
    print(classification_report(
        test_labels,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        test_labels,
        predictions,
        labels=sorted(set(train_labels))
    ))

    classifier.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
