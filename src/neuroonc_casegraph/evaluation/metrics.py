"""Classification and span-evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from neuroonc_casegraph.schemas import TextSpan


def _unique_labels(y_true: list[str], y_pred: list[str], label_order: list[str] | None = None) -> list[str]:
    if label_order:
        return list(label_order)
    seen: list[str] = []
    for label in [*y_true, *y_pred]:
        if label not in seen:
            seen.append(label)
    return seen


def classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    label_order: list[str] | None = None,
    texts: list[str] | None = None,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Return a richer classification summary for experiment tracking."""
    if not y_true or not y_pred:
        return {
            "labels": list(label_order or []),
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "weighted_f1": 0.0,
            "mcc": 0.0,
            "per_class": {},
            "report": {},
            "confusion_matrix": [],
            "examples": [],
        }
    labels = _unique_labels(y_true, y_pred, label_order=label_order)
    report = classification_report(y_true, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    examples: list[dict[str, Any]] = []
    if texts is not None:
        for index, (truth, pred, text) in enumerate(zip(y_true, y_pred, texts)):
            if truth == pred:
                continue
            examples.append(
                {
                    "index": index,
                    "truth": truth,
                    "prediction": pred,
                    "text": text[:240].replace("\n", " "),
                }
            )
            if len(examples) >= max_examples:
                break
    return {
        "labels": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if y_true and y_pred else 0.0,
        "per_class": per_class,
        "report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "examples": examples,
    }


def token_classification_metrics(
    logits: np.ndarray,
    label_ids: np.ndarray,
    id_to_label: dict[int, str],
    ignore_label: int = -100,
) -> dict[str, Any]:
    """Compute masked token-level classification metrics from transformer outputs."""
    pred_ids = np.argmax(logits, axis=-1)
    flat_true: list[str] = []
    flat_pred: list[str] = []
    for predicted_row, true_row in zip(pred_ids, label_ids):
        for predicted_id, true_id in zip(predicted_row, true_row):
            if int(true_id) == ignore_label:
                continue
            flat_true.append(id_to_label.get(int(true_id), str(int(true_id))))
            flat_pred.append(id_to_label.get(int(predicted_id), str(int(predicted_id))))
    if not flat_true:
        return {
            "labels": [],
            "token_accuracy": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "weighted_f1": 0.0,
            "mcc": 0.0,
            "entity_macro_f1": 0.0,
            "entity_micro_f1": 0.0,
            "entity_weighted_f1": 0.0,
            "per_class": {},
            "examples": [],
        }
    labels = list(id_to_label.values())
    metrics = classification_metrics(flat_true, flat_pred, label_order=labels)
    metrics["token_accuracy"] = float(accuracy_score(flat_true, flat_pred))
    entity_labels = [label for label in labels if label != "O"]
    if entity_labels:
        entity_metrics = classification_metrics(flat_true, flat_pred, label_order=entity_labels)
        metrics["entity_macro_f1"] = entity_metrics["macro_f1"]
        metrics["entity_micro_f1"] = entity_metrics["micro_f1"]
        metrics["entity_weighted_f1"] = entity_metrics["weighted_f1"]
    else:
        metrics["entity_macro_f1"] = 0.0
        metrics["entity_micro_f1"] = 0.0
        metrics["entity_weighted_f1"] = 0.0
    return metrics


def span_metrics(gold_spans: list[TextSpan], predicted_spans: list[TextSpan]) -> dict[str, float]:
    """Compute exact-match precision/recall/F1 for labeled spans."""
    gold = {(span.label, span.start, span.end, span.normalized or span.text.lower()) for span in gold_spans}
    pred = {(span.label, span.start, span.end, span.normalized or span.text.lower()) for span in predicted_spans}
    true_positive = len(gold & pred)
    precision = true_positive / len(pred) if pred else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def slice_span_metrics(records: list[dict[str, list[TextSpan] | str]]) -> dict[str, dict[str, float]]:
    """Aggregate exact span metrics by class label."""
    grouped: dict[str, list[dict[str, list[TextSpan] | str]]] = defaultdict(list)
    for record in records:
        grouped[str(record["label"])].append(record)
    output: dict[str, dict[str, float]] = {}
    for label, rows in grouped.items():
        gold = [span for row in rows for span in row["gold"]]  # type: ignore[index]
        pred = [span for row in rows for span in row["pred"]]  # type: ignore[index]
        output[label] = span_metrics(gold, pred)
    return output
