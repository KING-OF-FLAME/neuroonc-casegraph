"""Utilities for preparing examples and training transformer classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from neuroonc_casegraph.evaluation.metrics import classification_metrics, token_classification_metrics
from neuroonc_casegraph.labeling.rules import assemble_profile
from neuroonc_casegraph.schemas import CaseDocument, ParserPrediction, TextSpan
from neuroonc_casegraph.utils import dump_json, ensure_dir


def build_bio_label_list(entity_labels: list[str]) -> list[str]:
    """Create a flat BIO tag inventory."""
    labels = ["O"]
    for entity in entity_labels:
        labels.extend([f"B-{entity}", f"I-{entity}"])
    return labels


def encode_spans_with_tokenizer(
    tokenizer: Any,
    text: str,
    spans: list[TextSpan],
    label_to_id: dict[str, int],
    max_length: int = 256,
) -> dict[str, Any]:
    """Align character spans to token offsets for token classification."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    labels = [-100 if start == end else label_to_id["O"] for start, end in encoded["offset_mapping"]]
    offsets = encoded["offset_mapping"]
    for span in spans:
        begin = True
        for index, (start, end) in enumerate(offsets):
            if start == end:
                continue
            if start >= span.end or end <= span.start:
                continue
            prefix = "B" if begin else "I"
            labels[index] = label_to_id[f"{prefix}-{span.label}"]
            begin = False
    encoded["labels"] = labels
    encoded.pop("offset_mapping", None)
    return encoded


def build_token_classification_rows(
    documents: list[CaseDocument],
    tokenizer: Any,
    label_to_id: dict[str, int],
    max_length: int = 256,
) -> list[dict[str, Any]]:
    """Convert documents into token-classification rows."""
    rows: list[dict[str, Any]] = []
    for document in documents:
        spans = document.gold_spans or document.weak_labels.spans
        rows.append(encode_spans_with_tokenizer(tokenizer, document.text, spans, label_to_id, max_length=max_length))
    return rows


def build_label_map(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Create stable label-id mappings for a classification run."""
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    return label_to_id, id_to_label


def build_sequence_classification_rows(
    documents: list[CaseDocument],
    label_to_id: dict[str, int],
    label_source: str = "query_label",
) -> list[dict[str, Any]]:
    """Convert documents into text-label rows for sequence classification."""
    rows: list[dict[str, Any]] = []
    for document in documents:
        if label_source == "label":
            label = document.label
        elif label_source == "label_or_query":
            label = document.label
            query_label = (document.metadata or {}).get("query_label")
            if label and query_label and str(label) != str(query_label):
                continue
            label = label or query_label
        else:
            label = (document.metadata or {}).get("query_label") or document.label
        if label is None:
            continue
        label_key = str(label)
        if label_key not in label_to_id:
            continue
        rows.append({"text": document.text, "labels": label_to_id[label_key]})
    return rows


def _compute_class_weights(train_rows: list[dict[str, Any]], num_labels: int) -> torch.Tensor:
    counts = np.zeros(num_labels, dtype=np.float32)
    for row in train_rows:
        counts[int(row["labels"])] += 1
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class WeightedSequenceClassificationTrainer(Trainer):
    """Trainer with inverse-frequency class weights for imbalanced medical corpora."""

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


@dataclass
class TransformerClassifierArtifacts:
    """Metadata emitted alongside transformer checkpoints."""

    labels: list[str]
    model_name: str
    max_length: int


class TransformerSequenceClassifier:
    """Inference helper for saved transformer sequence classification checkpoints."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

    @staticmethod
    def _normalize_id_to_label(raw_mapping: Any) -> dict[int, str]:
        return {int(key): value for key, value in raw_mapping.items()}

    @classmethod
    def load(cls, path: str | Path) -> "TransformerSequenceClassifier":
        checkpoint = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
        return cls(model=model, tokenizer=tokenizer)

    def predict(self, texts: list[str], max_length: int | None = None) -> list[str]:
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length or getattr(self.model.config, "max_position_embeddings", 256),
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits
        ids = torch.argmax(logits, dim=-1).tolist()
        id_to_label = self._normalize_id_to_label(getattr(self.model.config, "id2label", {}))
        return [id_to_label.get(int(index), str(index)) for index in ids]

    def predict_proba(self, texts: list[str], max_length: int | None = None) -> list[dict[str, float]]:
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length or getattr(self.model.config, "max_position_embeddings", 256),
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits
        probabilities = F.softmax(logits, dim=-1).tolist()
        id_to_label = self._normalize_id_to_label(getattr(self.model.config, "id2label", {}))
        return [
            {id_to_label.get(index, str(index)): float(score) for index, score in enumerate(row)}
            for row in probabilities
        ]


class TransformerTokenParser:
    """Inference helper for saved transformer token-classification checkpoints."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

    @staticmethod
    def _normalize_id_to_label(raw_mapping: Any) -> dict[int, str]:
        return {int(key): value for key, value in raw_mapping.items()}

    @classmethod
    def load(cls, path: str | Path) -> "TransformerTokenParser":
        checkpoint = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(checkpoint)
        return cls(model=model, tokenizer=tokenizer)

    def _decode_spans(self, text: str, offsets: list[tuple[int, int]], label_ids: list[int]) -> list[TextSpan]:
        id_to_label = self._normalize_id_to_label(getattr(self.model.config, "id2label", {}))
        spans: list[TextSpan] = []
        current_label: str | None = None
        current_start: int | None = None
        current_end: int | None = None

        def flush() -> None:
            nonlocal current_label, current_start, current_end
            if current_label is None or current_start is None or current_end is None or current_start >= current_end:
                current_label = None
                current_start = None
                current_end = None
                return
            spans.append(
                TextSpan(
                    label=current_label,
                    text=text[current_start:current_end],
                    start=current_start,
                    end=current_end,
                    confidence=0.9,
                    source="transformer_parser",
                )
            )
            current_label = None
            current_start = None
            current_end = None

        for label_id, (start, end) in zip(label_ids, offsets):
            if start == end:
                continue
            raw_label = id_to_label.get(int(label_id), "O")
            if raw_label == "O":
                flush()
                continue
            prefix, entity = raw_label.split("-", maxsplit=1)
            if prefix == "B" or current_label != entity:
                flush()
                current_label = entity
                current_start = start
                current_end = end
            elif prefix == "I":
                current_end = end
        flush()
        return spans

    def predict(self, document: CaseDocument, max_length: int = 256) -> ParserPrediction:
        encoded = self.tokenizer(
            document.text,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        offsets = [tuple(pair) for pair in encoded.pop("offset_mapping")[0].tolist()]
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits[0]
        label_ids = torch.argmax(logits, dim=-1).tolist()
        spans = self._decode_spans(document.text, offsets, label_ids)
        profile = assemble_profile(
            case_id=document.doc_id,
            top_level_label=document.label or document.weak_labels.document_label,
            spans=spans,
        )
        return ParserPrediction(spans=spans, profile=profile)


@dataclass
class TransformerTokenParserArtifacts:
    """Metadata emitted alongside token-classification checkpoints."""

    entity_labels: list[str]
    model_name: str
    max_length: int


class WeightedTokenClassificationTrainer(Trainer):
    """Trainer with inverse-frequency class weights for token classification."""

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight, ignore_index=-100)
        loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _compute_token_class_weights(train_rows: list[dict[str, Any]], num_labels: int) -> torch.Tensor:
    counts = np.zeros(num_labels, dtype=np.float32)
    for row in train_rows:
        labels = np.asarray(row["labels"], dtype=np.int64)
        valid = labels[labels != -100]
        if valid.size == 0:
            continue
        unique, frequency = np.unique(valid, return_counts=True)
        for label_id, freq in zip(unique, frequency, strict=False):
            counts[int(label_id)] += float(freq)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_transformer_token_parser(
    train_documents: list[CaseDocument],
    dev_documents: list[CaseDocument],
    entity_labels: list[str],
    model_name: str,
    output_dir: str | Path,
    learning_rate: float = 2e-5,
    batch_size: int = 4,
    epochs: int = 3,
    max_length: int = 256,
    warmup_ratio: float = 0.06,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    lr_scheduler_type: str = "linear",
    fp16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a transformer token-classification parser."""
    label_list = build_bio_label_list(entity_labels)
    label_to_id, id_to_label = build_label_map(label_list)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    train_rows = build_token_classification_rows(train_documents, tokenizer, label_to_id, max_length=max_length)
    dev_rows = build_token_classification_rows(dev_documents, tokenizer, label_to_id, max_length=max_length)
    if not train_rows or not dev_rows:
        raise ValueError("Token parser training requires non-empty train and dev splits.")
    if not any(
        any(label != -100 and label != label_to_id["O"] for label in row["labels"])
        for row in train_rows
    ):
        raise ValueError("Token parser training requires at least one positive entity span in the train split.")

    train_dataset = Dataset.from_list(train_rows)
    dev_dataset = Dataset.from_list(dev_rows)
    train_dataset.set_format("torch")
    dev_dataset.set_format("torch")

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(label_list),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    class_weights = _compute_token_class_weights(train_rows, len(label_list))
    args = TrainingArguments(
        output_dir=str(ensure_dir(output_dir)),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lr_scheduler_type=lr_scheduler_type,
        fp16=fp16,
        seed=seed,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="entity_macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
    )

    def compute_metrics(eval_pred: Any) -> dict[str, Any]:
        logits, labels_array = eval_pred
        metrics = token_classification_metrics(logits, labels_array, id_to_label)
        return {
            "token_accuracy": metrics["token_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "entity_macro_f1": metrics["entity_macro_f1"],
            "entity_micro_f1": metrics["entity_micro_f1"],
            "entity_weighted_f1": metrics["entity_weighted_f1"],
            "mcc": metrics["mcc"],
        }

    trainer = WeightedTokenClassificationTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    evaluation = trainer.evaluate()
    predictions = trainer.predict(dev_dataset)
    final_metrics = token_classification_metrics(predictions.predictions, predictions.label_ids, id_to_label)
    final_metrics["trainer_eval"] = evaluation
    final_metrics["model_name"] = model_name
    final_metrics["max_length"] = max_length
    final_metrics["artifacts"] = asdict(
        TransformerTokenParserArtifacts(
            entity_labels=entity_labels,
            model_name=model_name,
            max_length=max_length,
        )
    )
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    dump_json({"label_to_id": label_to_id, "id_to_label": {str(key): value for key, value in id_to_label.items()}}, Path(output_dir) / "label_map.json")
    return final_metrics


def train_transformer_sequence_classifier(
    train_documents: list[CaseDocument],
    dev_documents: list[CaseDocument],
    labels: list[str],
    model_name: str,
    output_dir: str | Path,
    label_source: str = "query_label",
    learning_rate: float = 2e-5,
    batch_size: int = 8,
    epochs: int = 3,
    max_length: int = 256,
    warmup_ratio: float = 0.06,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    lr_scheduler_type: str = "linear",
    fp16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a transformer classifier for the 4-class task."""
    label_to_id, id_to_label = build_label_map(labels)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    train_rows = build_sequence_classification_rows(train_documents, label_to_id, label_source=label_source)
    dev_rows = build_sequence_classification_rows(dev_documents, label_to_id, label_source=label_source)
    if not train_rows or not dev_rows:
        raise ValueError("Transformer training requires non-empty train and dev splits.")
    if len({row["labels"] for row in train_rows}) < 2:
        raise ValueError("Transformer classifier training requires at least two classes in the train split.")
    train_dataset = Dataset.from_list(train_rows)
    dev_dataset = Dataset.from_list(dev_rows)

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    dev_dataset = dev_dataset.map(tokenize_batch, batched=True)
    train_dataset = train_dataset.remove_columns(["text"])
    dev_dataset = dev_dataset.remove_columns(["text"])
    train_dataset.set_format("torch")
    dev_dataset.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    class_weights = _compute_class_weights(train_rows, len(labels))
    args = TrainingArguments(
        output_dir=str(ensure_dir(output_dir)),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lr_scheduler_type=lr_scheduler_type,
        fp16=fp16,
        seed=seed,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
    )

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels_array = eval_pred
        predictions = np.argmax(logits, axis=-1).tolist()
        truth = labels_array.tolist()
        scores = classification_metrics(
            [id_to_label[int(label)] for label in truth],
            [id_to_label[int(pred)] for pred in predictions],
            label_order=labels,
        )
        return {
            "accuracy": scores["accuracy"],
            "balanced_accuracy": scores["balanced_accuracy"],
            "macro_f1": scores["macro_f1"],
            "weighted_f1": scores["weighted_f1"],
            "mcc": scores["mcc"],
        }

    trainer = WeightedSequenceClassificationTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    evaluation = trainer.evaluate()
    predictions = trainer.predict(dev_dataset)
    predicted_ids = np.argmax(predictions.predictions, axis=-1).tolist()
    truth_ids = predictions.label_ids.tolist()
    final_metrics = classification_metrics(
        [id_to_label[int(label)] for label in truth_ids],
        [id_to_label[int(pred)] for pred in predicted_ids],
        label_order=labels,
        texts=[row["text"] for row in dev_rows],
    )
    final_metrics["trainer_eval"] = evaluation
    final_metrics["model_name"] = model_name
    final_metrics["max_length"] = max_length
    final_metrics["artifacts"] = asdict(
        TransformerClassifierArtifacts(
            labels=labels,
            model_name=model_name,
            max_length=max_length,
        )
    )
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    dump_json({"label_to_id": label_to_id, "id_to_label": {str(key): value for key, value in id_to_label.items()}}, Path(output_dir) / "label_map.json")
    return final_metrics
