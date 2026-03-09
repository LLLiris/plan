from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(config_dir: Path) -> dict[str, Any]:
    return load_yaml(config_dir / "settings.yaml")


def load_schema_configs(schema_dir: Path) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for path in sorted(schema_dir.glob("*.yaml")):
        data = load_yaml(path)
        data["_schema_file"] = str(path)
        schemas.append(data)
    return schemas
