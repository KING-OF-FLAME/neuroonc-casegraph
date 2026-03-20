"""Fetch ClinicalTrials.gov records for neuro-oncology corpus construction."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from neuroonc_casegraph.corpus.fetchers import ClinicalTrialsClient
from neuroonc_casegraph.corpus.query_bank import DEFAULT_QUERY_BANK
from neuroonc_casegraph.utils import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="ClinicalTrials.gov query string. If omitted, all non-no_tumor queries are used.")
    parser.add_argument("--label", help="Optional label for a single query run.")
    parser.add_argument("--page-size", type=int, default=25, help="Maximum number of studies per query.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/trials.jsonl"), help="Output JSONL path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = ClinicalTrialsClient()
    documents = []
    if args.query:
        label = args.label or "glioma"
        documents = client.fetch_query(args.query, label=label, page_size=args.page_size)
    else:
        for label, queries in DEFAULT_QUERY_BANK.items():
            if label == "no_tumor":
                continue
            for query in queries:
                documents.extend(client.fetch_query(query, label=label, page_size=args.page_size))
    write_jsonl([document.model_dump() for document in documents], args.output)
    print(f"Wrote {len(documents)} trial documents to {args.output}")


if __name__ == "__main__":
    main()
