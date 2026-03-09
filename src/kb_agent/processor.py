from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .text_utils import clean_html, normalize_value, try_parse_json


@dataclass
class RowDoc:
    doc_id: str
    text: str
    metadata: dict[str, Any]
    row_hash: str


class SchemaProcessor:
    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema
        self.schema_name = schema["name"]
        self.collection = schema["collection"]
        self.file_pattern = schema["file_pattern"]
        self.sheet_name = schema["sheet_name"]
        self.id_field = schema["id_field"]
        self.metadata_fields: list[str] = schema.get("metadata_fields", [])
        self.text_template = schema["text_template"]
        self.drop_null_ratio = float(schema.get("drop_if_null_ratio_above", 0.98))

    def pick_source_file(self, source_dir):
        candidates = sorted(source_dir.glob(self.file_pattern))
        if not candidates:
            raise FileNotFoundError(
                f"No source file found for pattern={self.file_pattern} under {source_dir}"
            )
        return candidates[-1]

    def load_dataframe(self, file_path):
        df = pd.read_excel(file_path, sheet_name=self.sheet_name)

        drop_cols = []
        for col in df.columns:
            null_ratio = float(df[col].isna().mean())
            if null_ratio > self.drop_null_ratio and col not in {self.id_field}:
                drop_cols.append(col)
        if drop_cols:
            df = df.drop(columns=drop_cols)

        return df

    def _normalize_row(self, row: pd.Series) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in row.to_dict().items():
            parsed = try_parse_json(value)
            if isinstance(parsed, str) and key.lower() == "content":
                parsed = clean_html(parsed)
            result[key] = normalize_value(parsed)

        for ts_field in ("gmtCreate", "updateTime", "gmtPublish", "topTime"):
            if ts_field in result and result[ts_field].isdigit():
                ms = int(result[ts_field])
                if ms > 10_000_000_000:
                    dt = pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Asia/Shanghai")
                    result[ts_field] = dt.strftime("%Y-%m-%d %H:%M:%S")

        return result

    def _row_text(self, normalized_row: dict[str, Any]) -> str:
        safe_row = {k: v for k, v in normalized_row.items()}
        for key in self._template_keys():
            safe_row.setdefault(key, "")
        return self.text_template.format(**safe_row).strip()

    def _template_keys(self) -> set[str]:
        keys: set[str] = set()
        parts = self.text_template.split("{")
        for p in parts[1:]:
            k = p.split("}", 1)[0]
            if k:
                keys.add(k)
        return keys

    def _make_hash(self, payload: dict[str, Any]) -> str:
        raw = "\n".join(f"{k}={payload[k]}" for k in sorted(payload))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def build_docs(self, df: pd.DataFrame) -> list[RowDoc]:
        docs: list[RowDoc] = []
        for _, row in df.iterrows():
            normalized = self._normalize_row(row)
            row_id = str(normalized.get(self.id_field, "")).strip()
            if not row_id:
                continue

            text = self._row_text(normalized)
            doc_id = f"{self.schema_name}:{row_id}"

            metadata: dict[str, Any] = {"schema": self.schema_name, "row_id": row_id}
            for field in self.metadata_fields:
                if field in normalized:
                    metadata[field] = normalized[field]

            row_hash = self._make_hash({**normalized, "_text": text})
            docs.append(RowDoc(doc_id=doc_id, text=text, metadata=metadata, row_hash=row_hash))

        return docs
