from __future__ import annotations

from pathlib import Path

import yaml

from neuroonc_casegraph.corpus.builders import MultisourceCorpusBuilder


def test_fetch_documents_handles_missing_source_config_blocks(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "label_queries": {"glioma": ["glioma pathology report"]},
                "sources": {},
            }
        ),
        encoding="utf-8",
    )

    builder = MultisourceCorpusBuilder(config_path=config_path)
    monkeypatch.setattr(builder.pubmed, "fetch_query", lambda *args, **kwargs: [])
    monkeypatch.setattr(builder.pmc, "fetch_query", lambda *args, **kwargs: [])
    monkeypatch.setattr(builder.trials, "fetch_query", lambda *args, **kwargs: [])
    monkeypatch.setattr(builder.medpix, "fetch_query", lambda *args, **kwargs: [])

    documents = builder.fetch_documents()
    assert documents == []
