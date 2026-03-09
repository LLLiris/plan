from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config_loader import load_settings
from .indexer import IncrementalIndexer
from .vector_store import ChromaStore


def cmd_index(root_dir: Path, schema: str | None) -> int:
    console = Console()
    indexer = IncrementalIndexer(root_dir)
    stats = indexer.run(only_schema=schema)

    table = Table(title="Index Result")
    table.add_column("Schema")
    table.add_column("Total")
    table.add_column("Upserted")
    table.add_column("Deleted")
    table.add_column("Unchanged")

    for s in stats:
        table.add_row(
            s.schema,
            str(s.total_rows),
            str(s.inserted_or_updated),
            str(s.deleted),
            str(s.unchanged),
        )

    console.print(table)
    return 0


def cmd_search(root_dir: Path, collection: str, query: str, top_k: int) -> int:
    console = Console()

    settings = load_settings(root_dir / "config")
    chroma_dir = Path(settings["paths"]["chroma_dir"])
    if not chroma_dir.is_absolute():
        chroma_dir = root_dir / chroma_dir

    store = ChromaStore(chroma_dir, settings["embedding"]["model_name"])
    result = store.query(collection_name=collection, query_text=query, top_k=top_k)

    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]

    for i, doc in enumerate(docs):
        console.print(f"\n[bold]Result {i + 1}[/bold]")
        if i < len(dists):
            console.print(f"Distance: {dists[i]}")
        if i < len(metas):
            console.print(f"Metadata: {metas[i]}")
        console.print(doc)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KB Agent index/search CLI")
    parser.add_argument("--root", default=".", help="Project root directory")

    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Incremental index all schemas")
    p_index.add_argument("--schema", default=None, help="Only index one schema name")

    p_search = sub.add_parser("search", help="Search one collection")
    p_search.add_argument("--collection", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=5)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    root_dir = Path(args.root).resolve()

    if args.command == "index":
        return cmd_index(root_dir=root_dir, schema=args.schema)

    if args.command == "search":
        return cmd_search(
            root_dir=root_dir,
            collection=args.collection,
            query=args.query,
            top_k=args.top_k,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
