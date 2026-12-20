
from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.exceptions.errors import InvalidInputError


class MiniLMClassifier(DocumentClassifier):

    def __init__(self, model_path="models/all-MiniLM-L6-v2"):
        self.model_path = Path(model_path)
        self.model = None
        self.classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
        self.is_trained = False

    def load_embedding_model(self):
        if not self.model_path.is_dir():
            raise InvalidInputError(
                f"MiniLM model not found: {self.model_path}"
            )

        if self.model is None:
            self.model = SentenceTransformer(
                str(self.model_path),
                local_files_only=True
            )

        return self.model

    def fit(self, texts, labels):
        if not texts or not labels or len(texts) != len(labels):
            raise InvalidInputError(
                "Texts and labels must be non-empty and have equal lengths"
            )

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise InvalidInputError(
                "All training texts must be non-empty strings"
            )

        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise InvalidInputError(
                "All labels must be non-empty strings"
            )

        if len(set(labels)) < 2:
            raise InvalidInputError(
                "At least two document classes are required"
            )

        model = self.load_embedding_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        self.classifier.fit(embeddings, labels)
        self.is_trained = True

        return self

    def classify(self, text):
        if not self.is_trained:
            raise InvalidInputError(
                "Classifier has not been trained"
            )

        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError(
                "Classification text must be non-empty"
            )

        embedding = self.load_embedding_model().encode(
            [text],
            normalize_embeddings=True
        )

        probabilities = self.classifier.predict_proba(embedding)[0]
        index = probabilities.argmax()

        return {
            "document_type": str(self.classifier.classes_[index]),
            "confidence": float(probabilities[index])
        }

    def save(self, path):
        if not self.is_trained:
            raise InvalidInputError(
                "Cannot save an untrained classifier"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump({
            "classifier": self.classifier,
            "model_path": str(self.model_path.resolve())
        }, path)

    @classmethod
    def load(cls, path):
        path = Path(path)

        if not path.is_file():
            raise InvalidInputError(
                f"Classifier file not found: {path}"
            )

        data = joblib.load(path)

        instance = cls(model_path=data["model_path"])
        instance.classifier = data["classifier"]
        instance.is_trained = True

        return instance
