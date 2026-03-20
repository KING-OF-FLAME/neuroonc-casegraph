"""Query banks for corpus expansion across the four top-level classes."""

from __future__ import annotations

from collections.abc import Iterable

DEFAULT_QUERY_BANK: dict[str, list[str]] = {
    "glioma": [
        "glioma pathology report molecular profile",
        "glioblastoma case report MRI pathology",
        "astrocytoma IDH mutation report",
        "oligodendroglioma 1p/19q pathology report",
    ],
    "meningioma": [
        "meningioma pathology report WHO grade",
        "atypical meningioma MRI case report",
        "skull base meningioma pathology case",
        "intracranial meningioma recurrence case report",
    ],
    "pituitary": [
        "pituitary adenoma pathology report",
        "pituitary macroadenoma MRI case report",
        "pituitary tumor pathology endocrine findings",
        "sellar mass pituitary adenoma report",
    ],
    "no_tumor": [
        "normal brain MRI radiology report",
        "no intracranial abnormality MRI report",
        "unremarkable brain MRI report headache",
        "brain MRI no evidence of mass lesion",
    ],
}


def iter_queries(query_bank: dict[str, list[str]] | None = None) -> Iterable[tuple[str, str]]:
    """Yield `(label, query)` pairs from the configured query bank."""
    bank = query_bank or DEFAULT_QUERY_BANK
    for label, queries in bank.items():
        for query in queries:
            yield label, query

