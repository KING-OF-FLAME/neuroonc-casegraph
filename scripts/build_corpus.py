"""Build the combined weakly labeled neuro-oncology corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from neuroonc_casegraph.corpus.builders import MultisourceCorpusBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="Data config path.")
    parser.add_argument("--output", type=Path, default=Path("data/interim/corpus.jsonl"), help="Output JSONL path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    builder = MultisourceCorpusBuilder(config_path=args.config)
    fetched = builder.fetch_documents()
    prepared = builder.prepare_documents(fetched)
    builder.write_corpus(prepared, args.output)
    print(f"Wrote {len(prepared)} documents to {args.output}")


if __name__ == "__main__":
    main()
