"""Typer CLI for corpus building, training, inference, and retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich import print

from neuroonc_casegraph.corpus.builders import MultisourceCorpusBuilder, load_documents, make_splits, save_splits
from neuroonc_casegraph.labeling.rules import WeakLabeler
from neuroonc_casegraph.retrieval.index import build_index_from_corpus
from neuroonc_casegraph.utils import dump_json, load_yaml, write_jsonl

app = typer.Typer(help="NeuroOnc CaseGraph corpus, training, and inference CLI.")


@app.command("build-corpus")
def build_corpus(
    config_path: Path = typer.Option(Path("configs/data.yaml"), exists=True),
    output_path: Path = typer.Option(Path("data/interim/corpus.jsonl")),
) -> None:
    """Fetch and weakly label a public multi-source corpus."""
    builder = MultisourceCorpusBuilder(config_path=config_path)
    fetched = builder.fetch_documents()
    prepared = builder.prepare_documents(fetched)
    builder.write_corpus(prepared, output_path)
    print(f"[green]Wrote {len(prepared)} documents to {output_path}[/green]")


@app.command("make-splits")
def split_corpus(
    input_path: Path = typer.Option(Path("data/interim/corpus.jsonl"), exists=True),
    config_path: Path = typer.Option(Path("configs/data.yaml"), exists=True),
    output_dir: Path = typer.Option(Path("data/processed")),
) -> None:
    """Create train/dev/test JSONL files."""
    config = load_yaml(config_path)
    documents = load_documents(input_path)
    splits = make_splits(
        documents,
        train_ratio=config["splits"]["train"],
        dev_ratio=config["splits"]["dev"],
        test_ratio=config["splits"]["test"],
    )
    save_splits(splits, output_dir)
    print(f"[green]Saved splits to {output_dir}[/green]")


@app.command("create-weak-labels")
def create_weak_labels(
    input_path: Path = typer.Option(Path("data/interim/corpus.jsonl"), exists=True),
    output_path: Path = typer.Option(Path("data/processed/weak_labeled.jsonl")),
) -> None:
    """Re-run weak supervision over an existing corpus file."""
    labeler = WeakLabeler()
    documents = load_documents(input_path)
    relabeled = [labeler.label_document(document) for document in documents]
    write_jsonl([document.model_dump() for document in relabeled], output_path)
    print(f"[green]Wrote weak labels to {output_path}[/green]")


@app.command("train-classifier")
def train_classifier(
    config_path: Path = typer.Option(Path("configs/train_classifier.yaml"), exists=True),
) -> None:
    """Train the 4-class document classifier."""
    from neuroonc_casegraph.training.classifier import train_classifier_from_config

    metrics = train_classifier_from_config(config_path)
    print(metrics)


@app.command("train-parser")
def train_parser(
    config_path: Path = typer.Option(Path("configs/train_parser.yaml"), exists=True),
) -> None:
    """Fine-tune the transformer token classifier."""
    from neuroonc_casegraph.training.parser import train_parser_from_config

    metrics = train_parser_from_config(config_path)
    print(metrics)


@app.command("build-retrieval-index")
def build_retrieval_index(
    corpus_path: Path = typer.Option(Path("data/processed/train.jsonl"), exists=True),
    output_dir: Path = typer.Option(Path("outputs/checkpoints/retrieval")),
) -> None:
    """Build a BM25 evidence index from a processed corpus."""
    build_index_from_corpus(corpus_path, output_dir)
    print(f"[green]Saved BM25 index to {output_dir}[/green]")


@app.command("infer-text")
def infer_text(
    text: str = typer.Option(..., help="Free-text report, abstract, or case description."),
    classifier_path: Path | None = typer.Option(None, help="Optional trained classifier path."),
    parser_path: Path | None = typer.Option(None, help="Optional trained parser directory."),
    retrieval_dir: Path | None = typer.Option(None, help="Optional BM25 retrieval directory."),
    output_path: Path | None = typer.Option(None, help="Optional JSON output path."),
) -> None:
    """Run end-to-end inference from text to profile JSON and evidence hits."""
    from neuroonc_casegraph.inference.pipeline import CaseGraphPipeline

    pipeline = CaseGraphPipeline(classifier_path=classifier_path, parser_path=parser_path, retrieval_dir=retrieval_dir)
    prediction, evidence = pipeline.infer_text(text)
    payload = {
        "profile": prediction.profile.model_dump(),
        "spans": [span.model_dump() for span in prediction.spans],
        "evidence": [hit.model_dump() for hit in evidence],
    }
    if output_path:
        dump_json(payload, output_path)
    print(payload)


@app.command("show-classifier-metrics")
def show_classifier_metrics(
    metrics_path: Path = typer.Option(Path("outputs/metrics/classifier_metrics.json"), exists=True),
) -> None:
    """Print saved classifier precision, recall, F1, support, and confusion matrix."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    labels = payload.get("labels", [])
    report = payload.get("report", {})
    confusion = payload.get("confusion_matrix", [])

    print(f"[bold]Metrics File:[/bold] {metrics_path}")
    print(
        f"[bold]Accuracy:[/bold] {payload.get('accuracy', 0):.4f}    "
        f"[bold]Macro F1:[/bold] {payload.get('macro_f1', 0):.4f}    "
        f"[bold]Weighted F1:[/bold] {payload.get('weighted_f1', 0):.4f}"
    )
    print("\n[bold]Per-class report[/bold]")
    print("label            precision   recall   f1-score   support")
    for label in labels:
        row = report.get(label, {})
        print(
            f"{label:<15} "
            f"{row.get('precision', 0):>9.4f} "
            f"{row.get('recall', 0):>8.4f} "
            f"{row.get('f1-score', 0):>10.4f} "
            f"{int(row.get('support', 0)):>9}"
        )

    for summary_label in ["macro avg", "weighted avg"]:
        row = report.get(summary_label, {})
        if row:
            print(
                f"{summary_label:<15} "
                f"{row.get('precision', 0):>9.4f} "
                f"{row.get('recall', 0):>8.4f} "
                f"{row.get('f1-score', 0):>10.4f} "
                f"{int(row.get('support', 0)):>9}"
            )

    print("\n[bold]Confusion matrix[/bold]")
    print(f"labels: {labels}")
    for row in confusion:
        print(row)


if __name__ == "__main__":
    app()
