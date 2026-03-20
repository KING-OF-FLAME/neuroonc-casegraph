"""Rule-based weak supervision for document labels and span extraction."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from neuroonc_casegraph.labeling.dictionaries import ENTITY_TERMS, NORMALIZATION_MAP, TOP_LEVEL_TERMS
from neuroonc_casegraph.schemas import CaseDocument, DocumentLabels, TextSpan, TumorProfile


def _term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    return re.compile(rf"(?<!\w){escaped}(?!\w)", flags=re.IGNORECASE)


class WeakLabeler:
    """Find domain spans and infer the most likely top-level tumor label."""

    def __init__(self) -> None:
        self.entity_patterns = {
            label: [(_term_pattern(term), term) for term in terms]
            for label, terms in ENTITY_TERMS.items()
        }
        self.label_patterns = {
            label: [(_term_pattern(term), term) for term in terms]
            for label, terms in TOP_LEVEL_TERMS.items()
        }

    def extract_spans(self, text: str) -> list[TextSpan]:
        """Find exact text matches for medical entities."""
        spans: list[TextSpan] = []
        seen: set[tuple[int, int, str]] = set()
        for label, patterns in self.entity_patterns.items():
            for pattern, _term in patterns:
                for match in pattern.finditer(text):
                    key = (match.start(), match.end(), label)
                    if key in seen:
                        continue
                    seen.add(key)
                    normalized = NORMALIZATION_MAP.get(label, {}).get(match.group(0).lower())
                    spans.append(
                        TextSpan(
                            label=label,
                            text=text[match.start() : match.end()],
                            start=match.start(),
                            end=match.end(),
                            normalized=normalized,
                            confidence=0.7 if label in {"negation", "uncertainty"} else 0.85,
                        )
                    )
        return sorted(spans, key=lambda span: (span.start, span.end, span.label))

    def score_document_label(self, text: str, spans: list[TextSpan]) -> tuple[str | None, dict[str, float]]:
        """Compute simple class scores from term frequencies and explicit no-tumor cues."""
        scores: Counter[str] = Counter()
        lower_text = text.lower()
        for label, patterns in self.label_patterns.items():
            for pattern, _term in patterns:
                scores[label] += len(pattern.findall(lower_text))
        negation_hits = sum(1 for span in spans if span.label == "negation")
        tumor_hits = scores["glioma"] + scores["meningioma"] + scores["pituitary"]
        if scores["no_tumor"] > 0 and tumor_hits <= 1:
            scores["no_tumor"] += 2
        if negation_hits and tumor_hits == 0:
            scores["no_tumor"] += 1
        total = sum(scores.values()) or 1
        normalized_scores = {label: count / total for label, count in scores.items()}
        if not normalized_scores:
            return None, {}
        best_label, best_score = max(normalized_scores.items(), key=lambda item: item[1])
        return (best_label if best_score > 0 else None), normalized_scores

    def label_document(self, document: CaseDocument) -> CaseDocument:
        """Attach weak spans and a document label."""
        spans = self.extract_spans(document.text)
        inferred_label, label_scores = self.score_document_label(document.text, spans)
        weak_labels = DocumentLabels(document_label=inferred_label, label_scores=label_scores, spans=spans)
        metadata = dict(document.metadata)
        if document.label and "query_label" not in metadata:
            metadata["query_label"] = document.label
        if inferred_label:
            metadata["weak_label"] = inferred_label
        return document.model_copy(
            update={
                "weak_labels": weak_labels,
                "label": inferred_label or document.label,
                "metadata": metadata,
            }
        )


def assemble_profile(case_id: str, top_level_label: str | None, spans: list[TextSpan]) -> TumorProfile:
    """Map extracted spans into a normalized profile object."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for span in spans:
        value = span.normalized or span.text.lower()
        if value not in by_label[span.label]:
            by_label[span.label].append(value)
    diagnosis = next(iter(by_label.get("diagnosis", [])), None)
    subtype = next(iter(by_label.get("subtype", [])), None)
    grade = next(iter(by_label.get("grade", [])), None)
    notes: list[str] = []
    if top_level_label == "no_tumor":
        notes.append("Negative-control neuroimaging style text or explicit no-tumor finding.")
    return TumorProfile(
        case_id=case_id,
        top_level_label=top_level_label,  # type: ignore[arg-type]
        diagnosis=diagnosis,
        subtype=subtype,
        grade=grade,
        biomarkers=by_label.get("biomarker", []),
        anatomic_sites=by_label.get("anatomic_site", []),
        imaging_features=by_label.get("imaging_feature", []),
        symptoms=by_label.get("symptom", []),
        treatments=by_label.get("treatment", []),
        negated_findings=by_label.get("negation", []),
        uncertainty_cues=by_label.get("uncertainty", []),
        evidence_spans=spans,
        notes=notes,
    )
