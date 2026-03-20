"""End-to-end inference pipeline from free text to profile and evidence hits."""

from __future__ import annotations

from pathlib import Path

from neuroonc_casegraph.models.baselines import RuleBasedParser, SklearnDocumentClassifier
from neuroonc_casegraph.models.transformers import TransformerSequenceClassifier, TransformerTokenParser
from neuroonc_casegraph.preprocessing.text import preprocess_document
from neuroonc_casegraph.retrieval.index import BM25EvidenceIndex
from neuroonc_casegraph.schemas import CaseDocument, EvidenceHit, ParserPrediction


class CaseGraphPipeline:
    """Compose classification, parsing, and retrieval into one call."""

    def __init__(
        self,
        classifier_path: str | Path | None = None,
        parser_path: str | Path | None = None,
        retrieval_dir: str | Path | None = None,
    ) -> None:
        self.classifier = self._load_classifier(classifier_path) if classifier_path else None
        self.parser = self._load_parser(parser_path) if parser_path else RuleBasedParser()
        self.retriever = BM25EvidenceIndex.load(retrieval_dir) if retrieval_dir else None

    @staticmethod
    def _load_classifier(classifier_path: str | Path) -> SklearnDocumentClassifier | TransformerSequenceClassifier:
        path = Path(classifier_path)
        if path.is_dir() and (path / "config.json").exists():
            return TransformerSequenceClassifier.load(path)
        if path.is_dir() and (path / "classifier.pkl").exists():
            return SklearnDocumentClassifier.load(path / "classifier.pkl")
        return SklearnDocumentClassifier.load(path)

    @staticmethod
    def _load_parser(parser_path: str | Path) -> RuleBasedParser | TransformerTokenParser:
        path = Path(parser_path)
        if path.is_dir() and (path / "config.json").exists():
            return TransformerTokenParser.load(path)
        return RuleBasedParser()

    def infer_text(self, text: str, doc_id: str = "manual:input") -> tuple[ParserPrediction, list[EvidenceHit]]:
        """Parse a raw text snippet into a structured tumor profile."""
        document = preprocess_document(CaseDocument(doc_id=doc_id, source="manual", text=text))
        prediction = self.parser.predict(document)
        if isinstance(prediction, dict):
            prediction = ParserPrediction(**prediction)
        if self.classifier is not None:
            top_label = self.classifier.predict([document.text])[0]
            prediction.profile.top_level_label = top_label  # type: ignore[assignment]
        evidence: list[EvidenceHit] = []
        if self.retriever is not None:
            query = " ".join(part for part in [prediction.profile.diagnosis, prediction.profile.grade, document.text] if part)
            evidence = self.retriever.search(query)
        return prediction, evidence
