
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from edge_document_ai.core.interfaces import DocumentClassifier
from edge_document_ai.exceptions.errors import InvalidInputError


class TfidfLogisticRegressionClassifier(DocumentClassifier):

    def __init__(self):
        self.pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=20000
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])
        self.is_trained = False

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

        self.pipeline.fit(texts, labels)
        self.is_trained = True
        return self

    def classify(self, text: str) -> dict:
        if not self.is_trained:
            raise InvalidInputError("Classifier has not been trained")

        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError(
                "Classification text must be non-empty"
            )

        probabilities = self.pipeline.predict_proba([text])[0]
        index = probabilities.argmax()

        return {
            "document_type": str(self.pipeline.classes_[index]),
            "confidence": float(probabilities[index])
        }

    def save(self, path):
        if not self.is_trained:
            raise InvalidInputError(
                "Cannot save an untrained classifier"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path):
        path = Path(path)

        if not path.is_file():
            raise InvalidInputError(
                f"Model file not found: {path}"
            )

        instance = cls()
        instance.pipeline = joblib.load(path)
        instance.is_trained = True
        return instance
