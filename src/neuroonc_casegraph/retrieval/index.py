"""BM25 evidence retrieval over the processed corpus."""

from __future__ import annotations

import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from neuroonc_casegraph.corpus.builders import load_documents
from neuroonc_casegraph.schemas import CaseDocument, EvidenceHit
from neuroonc_casegraph.utils import ensure_dir


class BM25EvidenceIndex:
    """Tokenized BM25 search over local evidence documents."""

    def __init__(self, documents: list[CaseDocument] | None = None) -> None:
        self.documents = documents or []
        self.tokenized = [self._tokenize(document.text) for document in self.documents]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()

    def build(self, documents: list[CaseDocument]) -> None:
        self.documents = documents
        self.tokenized = [self._tokenize(document.text) for document in documents]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None

    def search(self, query: str, top_k: int = 5) -> list[EvidenceHit]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(self._tokenize(query))
        top_indices = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]
        results: list[EvidenceHit] = []
        for index in top_indices:
            document = self.documents[index]
            snippet = document.text[:320].replace("\n", " ")
            results.append(
                EvidenceHit(
                    doc_id=document.doc_id,
                    source=document.source,
                    title=document.title or document.doc_id,
                    snippet=snippet,
                    score=float(scores[index]),
                    url=document.source_url,
                    metadata=document.metadata,
                )
            )
        return results

    def save(self, output_dir: str | Path) -> None:
        target_dir = ensure_dir(output_dir)
        with (target_dir / "bm25.pkl").open("wb") as handle:
            pickle.dump({"documents": [document.model_dump() for document in self.documents]}, handle)

    @classmethod
    def load(cls, output_dir: str | Path | None) -> "BM25EvidenceIndex" | None:
        if output_dir is None:
            return None
        path = Path(output_dir) / "bm25.pkl"
        if not path.exists():
            return None
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        documents = [CaseDocument(**row) for row in payload.get("documents", [])]
        return cls(documents=documents)


def build_index_from_corpus(corpus_path: str | Path, output_dir: str | Path) -> BM25EvidenceIndex:
    """Load a processed corpus and persist a BM25 index."""
    documents = load_documents(corpus_path)
    index = BM25EvidenceIndex(documents=documents)
    index.save(output_dir)
    return index

