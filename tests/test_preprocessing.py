from neuroonc_casegraph.preprocessing.text import extract_sections, normalize_text


def test_normalize_text_collapses_spacing() -> None:
    raw = "Findings:   frontal lobe mass\r\n\r\nImpression: glioblastoma"
    normalized = normalize_text(raw)
    assert "  " not in normalized
    assert "\r" not in normalized


def test_extract_sections_finds_headers() -> None:
    text = "Findings: Frontal lobe mass\nImpression: Glioblastoma WHO grade IV"
    sections = extract_sections(text)
    names = [section.name for section in sections]
    assert "findings" in names
    assert "impression" in names

