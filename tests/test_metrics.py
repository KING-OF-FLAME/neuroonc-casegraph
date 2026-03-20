from neuroonc_casegraph.evaluation.metrics import classification_metrics, span_metrics
from neuroonc_casegraph.schemas import TextSpan


def test_classification_metrics_returns_macro_f1() -> None:
    metrics = classification_metrics(
        ["glioma", "meningioma", "pituitary", "no_tumor"],
        ["glioma", "meningioma", "pituitary", "glioma"],
    )
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_span_metrics_exact_match() -> None:
    gold = [TextSpan(label="diagnosis", text="glioblastoma", start=0, end=12)]
    pred = [TextSpan(label="diagnosis", text="glioblastoma", start=0, end=12)]
    metrics = span_metrics(gold, pred)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0

