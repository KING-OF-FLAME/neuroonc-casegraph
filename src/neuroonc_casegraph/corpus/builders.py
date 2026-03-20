"""Corpus assembly helpers for fetching, normalization, weak labeling, and dataset splits."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from neuroonc_casegraph.corpus.fetchers import ClinicalTrialsClient, MedPixClient, PMCClient, PubMedClient
from neuroonc_casegraph.corpus.query_bank import DEFAULT_QUERY_BANK
from neuroonc_casegraph.labeling.rules import WeakLabeler
from neuroonc_casegraph.preprocessing.text import preprocess_document
from neuroonc_casegraph.schemas import CaseDocument
from neuroonc_casegraph.utils import ensure_dir, load_yaml, read_jsonl, set_seed, write_jsonl


def deduplicate_documents(documents: list[CaseDocument]) -> list[CaseDocument]:
    """Drop near-duplicate documents using text hashes."""
    seen: set[str] = set()
    deduped: list[CaseDocument] = []
    for document in documents:
        fingerprint = hashlib.sha1(document.text.lower().encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        deduped.append(document)
    return deduped


class MultisourceCorpusBuilder:
    """Build a weakly labeled corpus from public text sources."""

    def __init__(self, config_path: str | Path = "configs/data.yaml") -> None:
        self.config = load_yaml(config_path)
        self.query_bank = self.config.get("label_queries", DEFAULT_QUERY_BANK)
        self.sources = self.config.get("sources", {})
        self.labeler = WeakLabeler()
        self.pubmed = PubMedClient()
        self.pmc = PMCClient()
        self.trials = ClinicalTrialsClient()
        self.medpix = MedPixClient()

    def _source_config(self, source_name: str) -> dict[str, object]:
        """Return a per-source config block with sensible defaults."""
        config = self.sources.get(source_name, {})
        return config if isinstance(config, dict) else {}

    def fetch_documents(self) -> list[CaseDocument]:
        """Collect query expansions for each label bucket."""
        documents: list[CaseDocument] = []
        source_errors: list[dict[str, str]] = []
        for label, queries in self.query_bank.items():
            for query in queries:
                fetch_plan = []
                pubmed_config = self._source_config("pubmed")
                pmc_config = self._source_config("pmc")
                clinicaltrials_config = self._source_config("clinicaltrials")
                medpix_config = self._source_config("medpix")

                if pubmed_config.get("enabled", True):
                    fetch_plan.append(
                        (
                            "pubmed",
                            lambda q=query, lbl=label: self.pubmed.fetch_query(
                                q, label=lbl, retmax=int(pubmed_config.get("retmax", 25))
                            ),
                        )
                    )
                if pmc_config.get("enabled", True):
                    fetch_plan.append(
                        (
                            "pmc",
                            lambda q=query, lbl=label: self.pmc.fetch_query(
                                q, label=lbl, retmax=int(pmc_config.get("retmax", 10))
                            ),
                        )
                    )
                if label != "no_tumor" and clinicaltrials_config.get("enabled", True):
                    fetch_plan.append(
                        (
                            "clinicaltrials",
                            lambda q=query, lbl=label: self.trials.fetch_query(
                                q,
                                label=lbl,
                                page_size=int(clinicaltrials_config.get("page_size", 25)),
                            ),
                        )
                    )
                if medpix_config.get("enabled", True):
                    fetch_plan.append(
                        (
                            "medpix",
                            lambda q=query, lbl=label: self.medpix.fetch_query(
                                q, label=lbl, retmax=int(medpix_config.get("retmax", 10))
                            ),
                        )
                    )
                for source_name, fetch_fn in fetch_plan:
                    try:
                        documents.extend(fetch_fn())
                    except Exception as exc:
                        source_errors.append({"source": source_name, "label": label, "query": query, "error": str(exc)})
        if source_errors:
            print(f"Skipped {len(source_errors)} source/query failures during corpus build.")
        return deduplicate_documents(documents)

    def prepare_documents(self, documents: list[CaseDocument]) -> list[CaseDocument]:
        """Normalize text and attach weak labels."""
        prepared: list[CaseDocument] = []
        for document in documents:
            cleaned = preprocess_document(document)
            prepared.append(self.labeler.label_document(cleaned))
        return prepared

    def write_corpus(self, documents: list[CaseDocument], output_path: str | Path) -> None:
        """Persist a list of documents to JSONL."""
        write_jsonl([document.model_dump() for document in documents], output_path)


def load_documents(path: str | Path) -> list[CaseDocument]:
    """Read JSONL documents into typed models."""
    return [CaseDocument(**row) for row in read_jsonl(path)]


def make_splits(
    documents: list[CaseDocument],
    train_ratio: float = 0.7,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[CaseDocument]]:
    """Create deterministic, label-aware corpus splits."""
    set_seed(seed)
    buckets: dict[str, list[CaseDocument]] = {}
    for document in documents:
        label = (
            document.weak_labels.document_label
            or document.label
            or str((document.metadata or {}).get("query_label", "unlabeled"))
        )
        buckets.setdefault(str(label), []).append(document)
    splits = {"train": [], "dev": [], "test": []}
    for bucket_documents in buckets.values():
        random.shuffle(bucket_documents)
        total = len(bucket_documents)
        train_count = int(total * train_ratio)
        dev_count = int(total * dev_ratio)
        if total >= 3:
            train_count = max(train_count, 1)
            dev_count = max(dev_count, 1)
            test_count = max(total - train_count - dev_count, 1)
            overflow = train_count + dev_count + test_count - total
            while overflow > 0 and train_count > 1:
                train_count -= 1
                overflow -= 1
            while overflow > 0 and dev_count > 1:
                dev_count -= 1
                overflow -= 1
        else:
            test_count = max(total - train_count - dev_count, 0)
        dev_end = train_count + dev_count
        splits["train"].extend(bucket_documents[:train_count])
        splits["dev"].extend(bucket_documents[train_count:dev_end])
        splits["test"].extend(bucket_documents[dev_end : dev_end + test_count] if total >= 3 else bucket_documents[dev_end:])
    for split_rows in splits.values():
        random.shuffle(split_rows)
    return splits


def save_splits(splits: dict[str, list[CaseDocument]], output_dir: str | Path) -> None:
    """Write train/dev/test JSONL files."""
    target_dir = ensure_dir(output_dir)
    for split_name, rows in splits.items():
        write_jsonl([row.model_dump() for row in rows], target_dir / f"{split_name}.jsonl")
