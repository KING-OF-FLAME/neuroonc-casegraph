"""Baseline document classifier and parser abstractions."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from neuroonc_casegraph.labeling.rules import WeakLabeler, assemble_profile
from neuroonc_casegraph.schemas import CaseDocument, ParserPrediction
from neuroonc_casegraph.utils import ensure_dir


class SklearnDocumentClassifier:
    """A strong classical baseline for 4-class neuro-oncology text classification."""

    def __init__(
        self,
        backend: str = "logreg",
        feature_mode: str = "word",
        ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        min_df: int = 1,
        max_iter: int = 500,
        sublinear_tf: bool = False,
    ) -> None:
        if feature_mode == "word_char":
            vectorizer = FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=sublinear_tf)),
                    (
                        "char",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=char_ngram_range,
                            min_df=min_df,
                            sublinear_tf=sublinear_tf,
                        ),
                    ),
                ]
            )
        elif feature_mode == "char":
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=char_ngram_range,
                min_df=min_df,
                sublinear_tf=sublinear_tf,
            )
        else:
            vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=sublinear_tf)

        if backend == "linear_svc":
            classifier = LinearSVC(class_weight="balanced")
        else:
            classifier = LogisticRegression(max_iter=max_iter, class_weight="balanced")

        self.pipeline = Pipeline(
            steps=[
                ("vectorizer", vectorizer),
                ("classifier", classifier),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.pipeline.fit(texts, labels)

    def predict(self, texts: list[str]) -> list[str]:
        return self.pipeline.predict(texts).tolist()

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        classes = list(self.pipeline.named_steps["classifier"].classes_)
        classifier = self.pipeline.named_steps["classifier"]
        if hasattr(classifier, "predict_proba"):
            probabilities = self.pipeline.predict_proba(texts)
        else:
            predictions = self.pipeline.predict(texts)
            probabilities = []
            for prediction in predictions:
                row = np.zeros(len(classes), dtype=float)
                row[classes.index(prediction)] = 1.0
                probabilities.append(row)
        return [dict(zip(classes, row)) for row in probabilities]

    def save(self, output_dir: str | Path) -> Path:
        destination = ensure_dir(output_dir) / "classifier.pkl"
        with destination.open("wb") as handle:
            pickle.dump(self.pipeline, handle)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "SklearnDocumentClassifier":
        instance = cls()
        with Path(path).open("rb") as handle:
            instance.pipeline = pickle.load(handle)
        return instance


class EmbeddingDocumentClassifier:
    """Cached transformer encoder + linear classifier for stronger document classification."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        classifier_backend: str = "logreg",
        max_length: int = 256,
        batch_size: int = 32,
        local_files_only: bool = True,
        class_weight: str | dict[str, float] | None = "balanced",
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.encoder.eval()
        self.classifier_backend = classifier_backend
        self.class_weight = class_weight
        self.classifier: LogisticRegression | LinearSVC | None = None
        self.labels_: list[str] = []

    def _embed(self, texts: list[str]) -> np.ndarray:
        device = torch.device("cpu")
        self.encoder.to(device)
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                outputs = self.encoder(**encoded)
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
            summed = (token_embeddings * attention_mask).sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.cpu().numpy())
        return np.asarray(vectors)

    def fit(self, texts: list[str], labels: list[str]) -> None:
        if self.classifier_backend == "linear_svc":
            classifier: LogisticRegression | LinearSVC = LinearSVC(class_weight=self.class_weight)
        else:
            classifier = LogisticRegression(max_iter=2000, class_weight=self.class_weight)
        self.classifier = classifier
        self.labels_ = sorted(set(labels))
        embeddings = self._embed(texts)
        self.classifier.fit(embeddings, labels)

    def predict(self, texts: list[str]) -> list[str]:
        if self.classifier is None:
            raise ValueError("Classifier has not been fit.")
        embeddings = self._embed(texts)
        return self.classifier.predict(embeddings).tolist()

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        if self.classifier is None:
            raise ValueError("Classifier has not been fit.")
        embeddings = self._embed(texts)
        classes = list(getattr(self.classifier, "classes_", self.labels_))
        if hasattr(self.classifier, "predict_proba"):
            probabilities = self.classifier.predict_proba(embeddings)
        else:
            predictions = self.classifier.predict(embeddings)
            probabilities = []
            for prediction in predictions:
                row = np.zeros(len(classes), dtype=float)
                row[classes.index(prediction)] = 1.0
                probabilities.append(row)
        return [dict(zip(classes, row)) for row in probabilities]

    def save(self, output_dir: str | Path) -> Path:
        destination = ensure_dir(output_dir) / "embedding_classifier.pkl"
        payload = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "local_files_only": self.local_files_only,
            "classifier_backend": self.classifier_backend,
            "classifier": self.classifier,
            "labels_": self.labels_,
        }
        with destination.open("wb") as handle:
            pickle.dump(payload, handle)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingDocumentClassifier":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        instance = cls(
            model_name=payload["model_name"],
            classifier_backend=payload.get("classifier_backend", "logreg"),
            max_length=payload.get("max_length", 256),
            batch_size=payload.get("batch_size", 32),
            local_files_only=payload.get("local_files_only", True),
        )
        instance.classifier = payload["classifier"]
        instance.labels_ = payload.get("labels_", [])
        return instance


class RuleBasedParser:
    """Weakly supervised parser that can operate before a learned model is available."""

    def __init__(self) -> None:
        self.labeler = WeakLabeler()

    def predict(self, document: CaseDocument) -> ParserPrediction:
        labeled = self.labeler.label_document(document)
        profile = assemble_profile(
            case_id=labeled.doc_id,
            top_level_label=labeled.label,
            spans=labeled.weak_labels.spans,
        )
        return ParserPrediction(spans=labeled.weak_labels.spans, profile=profile)
