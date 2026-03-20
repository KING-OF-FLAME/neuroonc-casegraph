"""Rebuild weak labels for an existing corpus JSONL file."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from neuroonc_casegraph.corpus.builders import load_documents
from neuroonc_casegraph.labeling.rules import WeakLabeler
from neuroonc_casegraph.utils import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/interim/corpus.jsonl"), help="Input corpus path.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/weak_labeled.jsonl"), help="Output JSONL path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labeler = WeakLabeler()
    documents = load_documents(args.input)
    relabeled = [labeler.label_document(document) for document in documents]
    write_jsonl([document.model_dump() for document in relabeled], args.output)
    print(f"Wrote {len(relabeled)} weak-labeled documents to {args.output}")


if __name__ == "__main__":
    main()
