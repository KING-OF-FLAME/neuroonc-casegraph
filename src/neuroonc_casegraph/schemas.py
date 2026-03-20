"""Typed schemas shared across ingestion, training, inference, and retrieval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TumorLabel = Literal["glioma", "meningioma", "pituitary", "no_tumor"]
SourceName = Literal["pubmed", "pmc", "clinicaltrials", "medpix", "manual", "demo"]


class TextSpan(BaseModel):
    """A labeled text span with normalization and provenance."""

    label: str
    text: str
    start: int
    end: int
    normalized: str | None = None
    confidence: float = 1.0
    source: str = "weak_rule"


class Section(BaseModel):
    """A named text section extracted from semi-structured text."""

    name: str
    text: str


class DocumentLabels(BaseModel):
    """Document-level labels and confidence scores."""

    document_label: TumorLabel | None = None
    label_scores: dict[str, float] = Field(default_factory=dict)
    spans: list[TextSpan] = Field(default_factory=list)


class CaseDocument(BaseModel):
    """Raw or normalized document stored in the corpus."""

    model_config = ConfigDict(extra="allow")

    doc_id: str
    source: SourceName | str
    label: TumorLabel | None = None
    title: str | None = None
    text: str
    abstract: str | None = None
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[Section] = Field(default_factory=list)
    weak_labels: DocumentLabels = Field(default_factory=DocumentLabels)
    gold_spans: list[TextSpan] = Field(default_factory=list)


class TumorProfile(BaseModel):
    """Normalized, medically meaningful case summary assembled from text."""

    case_id: str
    top_level_label: TumorLabel | None = None
    diagnosis: str | None = None
    subtype: str | None = None
    grade: str | None = None
    biomarkers: list[str] = Field(default_factory=list)
    anatomic_sites: list[str] = Field(default_factory=list)
    imaging_features: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    treatments: list[str] = Field(default_factory=list)
    negated_findings: list[str] = Field(default_factory=list)
    uncertainty_cues: list[str] = Field(default_factory=list)
    evidence_spans: list[TextSpan] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvidenceHit(BaseModel):
    """Retrieved document associated with a case profile."""

    doc_id: str
    source: str
    title: str
    snippet: str
    score: float
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParserPrediction(BaseModel):
    """Output from parser inference before profile assembly."""

    spans: list[TextSpan] = Field(default_factory=list)
    profile: TumorProfile

