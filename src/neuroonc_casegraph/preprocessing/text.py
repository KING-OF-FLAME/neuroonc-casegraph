"""Text normalization and lightweight section detection."""

from __future__ import annotations

import re

from neuroonc_casegraph.schemas import CaseDocument, Section

SECTION_HEADER_RE = re.compile(r"^(?P<header>[A-Z][A-Za-z /_-]{2,40}):\s*(?P<rest>.*)$")
UPPER_HEADER_RE = re.compile(r"^[A-Z][A-Z ]{3,40}$")


def normalize_text(text: str) -> str:
    """Clean OCR-style whitespace noise while preserving sentence content."""
    cleaned = text.replace("\r", "\n").replace("\xa0", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip()


def extract_sections(text: str) -> list[Section]:
    """Infer sections from colon-style or uppercase headers."""
    sections: list[Section] = []
    current_name = "body"
    current_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header_match = SECTION_HEADER_RE.match(line)
        if header_match:
            if current_lines:
                sections.append(Section(name=current_name.lower(), text="\n".join(current_lines).strip()))
                current_lines = []
            current_name = header_match.group("header").strip()
            remainder = header_match.group("rest").strip()
            if remainder:
                current_lines.append(remainder)
            continue
        if UPPER_HEADER_RE.match(line):
            if current_lines:
                sections.append(Section(name=current_name.lower(), text="\n".join(current_lines).strip()))
                current_lines = []
            current_name = line.title()
            continue
        current_lines.append(line)
    if current_lines:
        sections.append(Section(name=current_name.lower(), text="\n".join(current_lines).strip()))
    return sections


def preprocess_document(document: CaseDocument) -> CaseDocument:
    """Return a normalized copy of a document with inferred sections."""
    text = normalize_text(document.text)
    return document.model_copy(update={"text": text, "sections": extract_sections(text)})

