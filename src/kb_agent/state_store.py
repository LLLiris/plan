from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class StateStore:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _file(self, schema_name: str) -> Path:
        return self.state_dir / f"{schema_name}.json"

    def load(self, schema_name: str) -> dict[str, Any]:
        path = self._file(schema_name)
        if not path.exists():
            return {"rows": {}}
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, schema_name: str, data: dict[str, Any]) -> None:
        path = self._file(schema_name)
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
