from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from .config_loader import load_schema_configs, load_settings
from .processor import RowDoc, SchemaProcessor
from .state_store import StateStore
from .vector_store import ChromaStore


@dataclass
class IndexStats:
    schema: str
    total_rows: int
    inserted_or_updated: int
    deleted: int
    unchanged: int


class IncrementalIndexer:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.console = Console()

        config_dir = root_dir / "config"
        settings = load_settings(config_dir)

        source_dir = Path(settings["paths"]["source_dir"])
        chroma_dir = Path(settings["paths"]["chroma_dir"])
        state_dir = Path(settings["paths"]["state_dir"])

        if not source_dir.is_absolute():
            source_dir = root_dir / source_dir
        if not chroma_dir.is_absolute():
            chroma_dir = root_dir / chroma_dir
        if not state_dir.is_absolute():
            state_dir = root_dir / state_dir

        self.source_dir = source_dir
        self.state_store = StateStore(state_dir)
        self.vector_store = ChromaStore(chroma_dir, settings["embedding"]["model_name"])
        self.schemas = load_schema_configs(config_dir / "schemas")

    def run(self, only_schema: str | None = None) -> list[IndexStats]:
        stats: list[IndexStats] = []
        for schema in self.schemas:
            if only_schema and schema["name"] != only_schema:
                continue
            s = self._index_one(schema)
            stats.append(s)
        return stats

    def _index_one(self, schema: dict[str, Any]) -> IndexStats:
        processor = SchemaProcessor(schema)
        src_file = processor.pick_source_file(self.source_dir)
        self.console.print(f"[cyan]Indexing schema={processor.schema_name} file={src_file.name}[/cyan]")

        df = processor.load_dataframe(src_file)
        docs = processor.build_docs(df)

        old_state = self.state_store.load(processor.schema_name)
        old_rows: dict[str, str] = old_state.get("rows", {})
        old_schema_fp: str = old_state.get("schema_fingerprint", "")
        new_schema_fp = self._schema_fingerprint(schema)
        schema_changed = old_schema_fp != new_schema_fp

        new_rows: dict[str, str] = {d.doc_id: d.row_hash for d in docs}

        if schema_changed:
            self.console.print(
                f"[yellow]Schema changed for {processor.schema_name}, force reindex all rows.[/yellow]"
            )
            changed_docs = docs
        else:
            changed_docs = [d for d in docs if old_rows.get(d.doc_id) != d.row_hash]
        deleted_ids = [doc_id for doc_id in old_rows if doc_id not in new_rows]

        self.vector_store.upsert(
            processor.collection,
            ids=[d.doc_id for d in changed_docs],
            docs=[d.text for d in changed_docs],
            metadatas=[d.metadata for d in changed_docs],
        )
        self.vector_store.delete(processor.collection, ids=deleted_ids)

        self.state_store.save(
            processor.schema_name,
            {
                "schema": processor.schema_name,
                "source_file": src_file.name,
                "schema_fingerprint": new_schema_fp,
                "rows": new_rows,
            },
        )

        unchanged = len(docs) - len(changed_docs)
        return IndexStats(
            schema=processor.schema_name,
            total_rows=len(docs),
            inserted_or_updated=len(changed_docs),
            deleted=len(deleted_ids),
            unchanged=unchanged,
        )

    def _schema_fingerprint(self, schema: dict[str, Any]) -> str:
        # Any change in schema definition should invalidate incremental state.
        stable = {
            "name": schema.get("name"),
            "collection": schema.get("collection"),
            "file_pattern": schema.get("file_pattern"),
            "sheet_name": schema.get("sheet_name"),
            "id_field": schema.get("id_field"),
            "text_template": schema.get("text_template"),
            "metadata_fields": schema.get("metadata_fields", []),
            "drop_if_null_ratio_above": schema.get("drop_if_null_ratio_above"),
        }
        raw = json.dumps(stable, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
