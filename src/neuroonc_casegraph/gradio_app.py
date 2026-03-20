"""Gradio UI for NeuroOnc CaseGraph."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import gradio as gr

from neuroonc_casegraph.inference.pipeline import CaseGraphPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSIFIER_PATH = REPO_ROOT / "outputs" / "checkpoints" / "classifier"
DEFAULT_PARSER_PATH = REPO_ROOT / "outputs" / "checkpoints" / "parser"
DEFAULT_RETRIEVAL_PATH = REPO_ROOT / "outputs" / "checkpoints" / "retrieval"
DEFAULT_METRICS_PATH = REPO_ROOT / "outputs" / "metrics" / "classifier_metrics.json"


def _existing_path(path: Path) -> Path | None:
    return path if path.exists() else None


def _find_available_port(preferred_port: int, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    """Return the preferred port if free, otherwise the first free port after it."""
    for port in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _build_pipeline() -> CaseGraphPipeline:
    return CaseGraphPipeline(
        classifier_path=_existing_path(DEFAULT_CLASSIFIER_PATH),
        parser_path=_existing_path(DEFAULT_PARSER_PATH),
        retrieval_dir=_existing_path(DEFAULT_RETRIEVAL_PATH),
    )


PIPELINE = _build_pipeline()


def _metrics_markdown(metrics_path: Path = DEFAULT_METRICS_PATH) -> str:
    if not metrics_path.exists():
        return "No saved classifier metrics found yet. Train the classifier first."
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    labels = payload.get("labels", [])
    report = payload.get("report", {})
    lines = [
        f"Accuracy: `{payload.get('accuracy', 0):.4f}`",
        f"Macro F1: `{payload.get('macro_f1', 0):.4f}`",
        f"Weighted F1: `{payload.get('weighted_f1', 0):.4f}`",
        "",
        "| Label | Precision | Recall | F1-score | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in labels:
        row = report.get(label, {})
        lines.append(
            f"| {label} | {row.get('precision', 0):.4f} | {row.get('recall', 0):.4f} | "
            f"{row.get('f1-score', 0):.4f} | {int(row.get('support', 0))} |"
        )
    for label in ["macro avg", "weighted avg"]:
        row = report.get(label, {})
        if row:
            lines.append(
                f"| {label} | {row.get('precision', 0):.4f} | {row.get('recall', 0):.4f} | "
                f"{row.get('f1-score', 0):.4f} | {int(row.get('support', 0))} |"
            )
    return "\n".join(lines)


def _confusion_markdown(metrics_path: Path = DEFAULT_METRICS_PATH) -> str:
    if not metrics_path.exists():
        return "No confusion matrix available yet."
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    labels = payload.get("labels", [])
    matrix = payload.get("confusion_matrix", [])
    lines = [f"Labels order: `{labels}`", "", "```text"]
    for row in matrix:
        lines.append(str(row))
    lines.append("```")
    return "\n".join(lines)


def analyze_case(text: str) -> tuple[str, str, str, str, list[list[Any]], dict[str, Any]]:
    if not text.strip():
        empty = {"error": "Please enter a report or case text."}
        return "", "", "", "", [], empty

    prediction, evidence = PIPELINE.infer_text(text)
    profile = prediction.profile.model_dump()
    evidence_rows = [
        [
            hit.source,
            hit.title,
            f"{hit.score:.4f}",
            hit.url or "",
        ]
        for hit in evidence
    ]
    biomarkers = ", ".join(profile.get("biomarkers", []))
    return (
        str(profile.get("top_level_label") or ""),
        str(profile.get("diagnosis") or ""),
        str(profile.get("grade") or ""),
        biomarkers,
        evidence_rows,
        {
            "profile": profile,
            "spans": [span.model_dump() for span in prediction.spans],
            "evidence": [hit.model_dump() for hit in evidence],
        },
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="NeuroOnc CaseGraph") as demo:
        gr.Markdown(
            """
            # NeuroOnc CaseGraph
            Paste a neuro-oncology report, case abstract, or MRI/pathology narrative.
            The app extracts a structured tumor profile, predicts the top-level class, and retrieves related evidence.
            """
        )

        with gr.Tab("Case Analysis"):
            with gr.Row():
                with gr.Column(scale=3):
                    input_text = gr.Textbox(
                        label="Clinical Text",
                        lines=12,
                        placeholder="Paste pathology, radiology, or case-report style text here...",
                    )
                    analyze_button = gr.Button("Analyze Case", variant="primary")
                with gr.Column(scale=2):
                    top_label = gr.Textbox(label="Top-level label")
                    diagnosis = gr.Textbox(label="Diagnosis")
                    grade = gr.Textbox(label="Grade")
                    biomarkers = gr.Textbox(label="Biomarkers")

            evidence_table = gr.Dataframe(
                headers=["Source", "Title", "Score", "URL"],
                datatype=["str", "str", "str", "str"],
                label="Retrieved Evidence",
                wrap=True,
            )
            json_output = gr.JSON(label="Structured Output")

            examples = gr.Examples(
                examples=[
                    [
                        "MRI demonstrates a frontal lobe glioblastoma WHO grade IV with MGMT methylation after resection."
                    ],
                    [
                        "Sellar mass consistent with pituitary macroadenoma causing visual disturbance and amenorrhea."
                    ],
                    [
                        "Brain MRI is unremarkable with no intracranial mass and no evidence of tumor."
                    ],
                ],
                inputs=[input_text],
            )

            analyze_button.click(
                analyze_case,
                inputs=[input_text],
                outputs=[top_label, diagnosis, grade, biomarkers, evidence_table, json_output],
            )

        with gr.Tab("Model Metrics"):
            gr.Markdown("## Saved Classifier Performance")
            metrics_md = gr.Markdown(_metrics_markdown())
            confusion_md = gr.Markdown(_confusion_markdown())
            refresh_button = gr.Button("Refresh Metrics")
            refresh_button.click(
                lambda: (_metrics_markdown(), _confusion_markdown()),
                outputs=[metrics_md, confusion_md],
            )

    return demo


def launch_app(
    demo: gr.Blocks | None = None,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Launch the Gradio UI."""
    demo = demo or build_demo()
    resolved_port = _find_available_port(server_port, host=server_name)
    if resolved_port != server_port:
        print(f"Port {server_port} is busy; launching on {resolved_port} instead.")
    demo.launch(server_name=server_name, server_port=resolved_port, share=share)
