"""Token-classification parser training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuroonc_casegraph.corpus.builders import load_documents
from neuroonc_casegraph.models.transformers import train_transformer_token_parser
from neuroonc_casegraph.utils import dump_json, ensure_dir, load_yaml

DEFAULT_ENTITY_LABELS = [
    "diagnosis",
    "subtype",
    "grade",
    "biomarker",
    "anatomic_site",
    "imaging_feature",
    "symptom",
    "treatment",
    "negation",
    "uncertainty",
]


def _resolve_entity_labels(config: dict[str, Any]) -> list[str]:
    labels = config.get("entity_labels") or config.get("model", {}).get("entity_labels") or DEFAULT_ENTITY_LABELS
    return list(labels)


def train_parser_from_config(config_path: str | Path) -> dict[str, Any]:
    """Train and evaluate the configured token parser backend."""
    config = load_yaml(config_path)
    train_docs = load_documents(config["data"]["train_path"])
    dev_docs = load_documents(config["data"]["dev_path"])
    entity_labels = _resolve_entity_labels(config)
    output_dir = ensure_dir(config["output"]["model_dir"])
    backend = config.get("model", {}).get("backend", "transformer")

    if not train_docs or not dev_docs:
        raise ValueError("Both train and dev splits must contain documents before parser training.")

    if backend != "transformer":
        raise ValueError(f"Unsupported parser backend: {backend}")

    metrics = train_transformer_token_parser(
        train_documents=train_docs,
        dev_documents=dev_docs,
        entity_labels=entity_labels,
        model_name=config["model"].get("transformer_name", "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"),
        output_dir=output_dir,
        learning_rate=config["training"].get("learning_rate", 2e-5),
        batch_size=config["training"].get("batch_size", 4),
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
            "entity_labels": entity_labels,
            "config": config,
        },
        output_dir / "training_summary.json",
    )
    return metrics

