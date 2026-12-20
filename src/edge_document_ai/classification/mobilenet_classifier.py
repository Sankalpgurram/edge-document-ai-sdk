
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from edge_document_ai.core.interfaces import DocumentClassifier


class DocumentImageDataset(Dataset):

    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]


class MobileNetV3Classifier(DocumentClassifier):

    def __init__(self, pretrained_path, device=None):
        self.device = device or (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.pretrained_path = Path(pretrained_path)
        self.model = None
        self.classes = []
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _build_model(self, num_classes):
        model = models.mobilenet_v3_small(weights=None)
        model.load_state_dict(
            torch.load(
                self.pretrained_path,
                map_location="cpu",
                weights_only=True
            )
        )

        for parameter in model.features.parameters():
            parameter.requires_grad = False

        input_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(input_features, num_classes)

        return model.to(self.device)

    def fit(self, image_paths, labels, epochs=15, batch_size=4, learning_rate=0.001):
        if len(image_paths) != len(labels) or not image_paths:
            raise ValueError("Image paths and labels must be non-empty and equal in length")

        self.classes = sorted(set(labels))
        label_map = {label: index for index, label in enumerate(self.classes)}
        encoded_labels = [label_map[label] for label in labels]

        dataset = DocumentImageDataset(
            image_paths,
            encoded_labels,
            self.transform
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

        self.model = self._build_model(len(self.classes))
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            self.model.classifier.parameters(),
            lr=learning_rate
        )

        self.model.train()

        for epoch in range(epochs):
            total_loss = 0.0

            for images, targets in loader:
                images = images.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {total_loss / len(loader):.4f}"
            )

        return self

    def classify(self, image_path):
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded")

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()

        with torch.no_grad():
            probabilities = torch.softmax(self.model(image), dim=1)[0]
            confidence, predicted = torch.max(probabilities, dim=0)

        return {
            "document_type": self.classes[predicted.item()],
            "confidence": float(confidence.item())
        }

    def save(self, path):
        if self.model is None:
            raise RuntimeError("No trained model to save")

        torch.save({
            "model_state_dict": self.model.state_dict(),
            "classes": self.classes
        }, path)

    def load(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.classes = checkpoint["classes"]
        self.model = self._build_model(len(self.classes))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        return self
