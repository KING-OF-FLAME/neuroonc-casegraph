"""Document classification training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuroonc_casegraph.corpus.builders import load_documents
from neuroonc_casegraph.evaluation.metrics import classification_metrics
from neuroonc_casegraph.models.baselines import EmbeddingDocumentClassifier, SklearnDocumentClassifier
from neuroonc_casegraph.models.transformers import train_transformer_sequence_classifier
from neuroonc_casegraph.utils import dump_json, ensure_dir, load_yaml

DEFAULT_LABELS = ["glioma", "meningioma", "pituitary", "no_tumor"]


def _resolve_labels(config: dict[str, Any], documents: list[Any], label_source: str = "query_label") -> list[str]:
    labels = config.get("labels") or config.get("project", {}).get("labels") or DEFAULT_LABELS
    discovered: list[str] = []
    for document in documents:
        if label_source == "label":
            value = document.label
        elif label_source == "label_or_query":
            value = document.label or (document.metadata or {}).get("query_label")
        else:
            value = (document.metadata or {}).get("query_label") or document.label
        label = str(value or "")
        if label and label not in discovered:
            discovered.append(label)
    resolved = list(labels)
    for label in discovered:
        if label not in resolved:
            resolved.append(label)
    return resolved


def _document_label(document: Any, label_source: str = "query_label") -> str | None:
    query_label = (document.metadata or {}).get("query_label")
    label = document.label
    if label_source == "label":
        return str(label) if label else None
    if label_source == "label_or_query" and label and query_label and str(label) != str(query_label):
        return None
    if label_source == "label_or_query":
        value = label or query_label
    else:
        value = query_label or label
    return str(value) if value else None


def _is_clean_document(document: Any, clean_only: bool = False, allowed_sources: list[str] | None = None) -> bool:
    if allowed_sources and str(document.source) not in allowed_sources:
        return False
    if not clean_only:
        return True
    scores = document.weak_labels.label_scores or {}
    positive_labels = [label for label, score in scores.items() if score > 0]
    return len(positive_labels) <= 1


def train_classifier_from_config(config_path: str | Path) -> dict[str, Any]:
    """Train and evaluate the configured document classifier backend."""
    config = load_yaml(config_path)
    data_filters = config.get("data", {}).get("filter", {})
    clean_only = data_filters.get("clean_only", False)
    allowed_sources = data_filters.get("allowed_sources")
    train_docs = [
        document
        for document in load_documents(config["data"]["train_path"])
        if _is_clean_document(document, clean_only=clean_only, allowed_sources=allowed_sources)
    ]
    dev_docs = [
        document
        for document in load_documents(config["data"]["dev_path"])
        if _is_clean_document(document, clean_only=clean_only, allowed_sources=allowed_sources)
    ]
    label_source = config.get("training", {}).get("label_source", "query_label")
    labels = _resolve_labels(config, [*train_docs, *dev_docs], label_source=label_source)
    output_dir = ensure_dir(config["output"]["model_dir"])
    backend = config.get("model", {}).get("backend", "logreg")

    if not train_docs or not dev_docs:
        raise ValueError("Both train and dev splits must contain documents before training.")

    if backend == "transformer":
        metrics = train_transformer_sequence_classifier(
            train_documents=train_docs,
            dev_documents=dev_docs,
            labels=labels,
            model_name=config["model"].get("transformer_name", "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"),
            output_dir=output_dir,
            label_source=label_source,
            learning_rate=config["training"].get("learning_rate", 2e-5),
            batch_size=config["training"].get("batch_size", 8),
            epochs=config["training"].get("epochs", 3),
            max_length=config["model"].get("max_length", 256),
            warmup_ratio=config["training"].get("warmup_ratio", 0.06),
            weight_decay=config["training"].get("weight_decay", 0.01),
            gradient_accumulation_steps=config["training"].get("gradient_accumulation_steps", 1),
            lr_scheduler_type=config["training"].get("lr_scheduler_type", "linear"),
            fp16=config["training"].get("fp16", False),
            seed=config.get("project", {}).get("random_seed", 42),
        )
        dump_json(metrics, config["output"]["metrics_path"])
        dump_json(
            {
                "backend": backend,
                "labels": labels,
                "config": config,
                "train_documents": len(train_docs),
                "dev_documents": len(dev_docs),
            },
            output_dir / "training_summary.json",
        )
        return metrics

    if backend == "embedding_lr":
        classifier = EmbeddingDocumentClassifier(
            model_name=config["model"].get("embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            classifier_backend=config["model"].get("classifier_backend", "logreg"),
            max_length=config["model"].get("max_length", 256),
            batch_size=config["training"].get("embedding_batch_size", 32),
            local_files_only=config["model"].get("local_files_only", True),
            class_weight=config["training"].get("class_weight", "balanced"),
        )
        train_rows = [(label, document.text) for document in train_docs if (label := _document_label(document, label_source=label_source))]
        dev_rows = [(label, document.text) for document in dev_docs if (label := _document_label(document, label_source=label_source))]
        train_labels = [label for label, _text in train_rows if label]
        train_texts = [text for _label, text in train_rows]
        dev_labels = [label for label, _text in dev_rows if label]
        dev_texts = [text for _label, text in dev_rows]
        if not train_texts or not dev_texts:
            raise ValueError("Training and dev splits must contain labeled examples after weak-label filtering.")
        if len(set(train_labels)) < 2:
            raise ValueError("Classifier training requires at least two classes in the filtered train split.")
        classifier.fit(train_texts, train_labels)
        predictions = classifier.predict(dev_texts)
        metrics = classification_metrics(dev_labels, predictions, label_order=labels, texts=dev_texts)
        classifier.save(output_dir)
        dump_json(metrics, config["output"]["metrics_path"])
        dump_json(
            {
                "backend": backend,
                "labels": labels,
                "config": config,
                "train_documents": len(train_docs),
                "dev_documents": len(dev_docs),
            },
            output_dir / "training_summary.json",
        )
        return metrics

    classifier = SklearnDocumentClassifier(
        backend=config["model"].get("backend", "logreg"),
        feature_mode=config["features"].get("feature_mode", "word"),
        ngram_range=tuple(config["features"].get("ngram_range", [1, 2])),
        char_ngram_range=tuple(config["features"].get("char_ngram_range", [3, 5])),
        min_df=config["features"].get("min_df", 1),
        max_iter=config["training"].get("max_iter", 500),
        sublinear_tf=config["features"].get("sublinear_tf", False),
    )
    train_rows = [(label, document.text) for document in train_docs if (label := _document_label(document, label_source=label_source))]
    dev_rows = [(label, document.text) for document in dev_docs if (label := _document_label(document, label_source=label_source))]
    train_labels = [label for label, _text in train_rows if label]
    train_texts = [text for _label, text in train_rows]
    dev_labels = [label for label, _text in dev_rows if label]
    dev_texts = [text for _label, text in dev_rows]
    if not train_texts or not dev_texts:
        raise ValueError("Training and dev splits must contain labeled examples after weak-label filtering.")
    if len(set(train_labels)) < 2:
        raise ValueError("Classifier training requires at least two classes in the filtered train split.")
    classifier.fit(train_texts, train_labels)
    predictions = classifier.predict(dev_texts)
    metrics = classification_metrics(dev_labels, predictions, label_order=labels, texts=dev_texts)
    classifier.save(output_dir)
    dump_json(metrics, config["output"]["metrics_path"])
    dump_json(
        {
            "backend": backend,
            "labels": labels,
            "config": config,
            "train_documents": len(train_docs),
            "dev_documents": len(dev_docs),
        },
        output_dir / "training_summary.json",
    )
    return metrics
