
from pathlib import Path

from edge_document_ai.classification.mobilenet_classifier import MobileNetV3Classifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = PROJECT_ROOT.parent / "datasets" / "classification" / "images"
PRETRAINED_PATH = PROJECT_ROOT / "models" / "mobilenet_v3_small_pretrained.pth"
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenet_v3_classifier.pth"


def load_dataset(split):
    image_paths = []
    labels = []

    split_path = IMAGE_ROOT / split

    for class_dir in sorted(split_path.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                image_paths.append(str(image_path))
                labels.append(class_dir.name)

    return image_paths, labels


def main():
    train_paths, train_labels = load_dataset("train")
    test_paths, test_labels = load_dataset("test")

    print(f"Training images: {len(train_paths)}")
    print(f"Testing images: {len(test_paths)}")
    print(f"Classes: {sorted(set(train_labels))}")

    classifier = MobileNetV3Classifier(PRETRAINED_PATH)

    print(f"Device: {classifier.device}")

    classifier.fit(
        train_paths,
        train_labels,
        epochs=15,
        batch_size=4,
        learning_rate=0.001
    )

    correct = 0

    print("\nTest predictions:")

    for image_path, expected in zip(test_paths, test_labels):
        result = classifier.classify(image_path)
        predicted = result["document_type"]

        if predicted == expected:
            correct += 1

        print(
            f"{Path(image_path).name}: "
            f"Expected={expected}, "
            f"Predicted={predicted}, "
            f"Confidence={result['confidence']:.4f}"
        )

    accuracy = correct / len(test_paths) * 100

    print(f"\nAccuracy: {accuracy:.2f}% ({correct}/{len(test_paths)})")

    classifier.save(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
