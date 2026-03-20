"""Fetch PMC full text for neuro-oncology corpus construction."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_src_to_path

add_src_to_path()

from neuroonc_casegraph.corpus.fetchers import PMCClient
from neuroonc_casegraph.corpus.query_bank import DEFAULT_QUERY_BANK
from neuroonc_casegraph.utils import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="PMC query string. If omitted, all configured query-bank queries are used.")
    parser.add_argument("--label", help="Optional label for a single query run.")
    parser.add_argument("--retmax", type=int, default=10, help="Maximum number of PMC ids to fetch per query.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/pmc.jsonl"), help="Output JSONL path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = PMCClient()
    documents = []
    if args.query:
        label = args.label or "glioma"
        documents = client.fetch_query(args.query, label=label, retmax=args.retmax)
    else:
        for label, queries in DEFAULT_QUERY_BANK.items():
            for query in queries:
                documents.extend(client.fetch_query(query, label=label, retmax=args.retmax))
    write_jsonl([document.model_dump() for document in documents], args.output)
    print(f"Wrote {len(documents)} PMC documents to {args.output}")


if __name__ == "__main__":
    main()
