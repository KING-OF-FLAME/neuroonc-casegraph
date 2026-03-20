"""Create train/dev/test splits from the combined corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from neuroonc_casegraph.corpus.builders import load_documents, make_splits, save_splits
from neuroonc_casegraph.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/interim/corpus.jsonl"), help="Combined corpus path.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="Data config path.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Directory for split JSONL files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    documents = load_documents(args.input)
    splits = make_splits(
        documents,
        train_ratio=config["splits"]["train"],
        dev_ratio=config["splits"]["dev"],
        test_ratio=config["splits"]["test"],
    )
    save_splits(splits, args.output_dir)
    print(f"Saved splits to {args.output_dir}")


if __name__ == "__main__":
    main()
