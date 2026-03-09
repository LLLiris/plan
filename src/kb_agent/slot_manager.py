"""Load activity_slots.yaml and provide slot/intent/depth helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class SlotManager:
    """Loads slot definitions from activity_slots.yaml and supports
    intent classification, depth detection, and slot gap analysis."""

    def __init__(self, config_dir: Path) -> None:
        path = config_dir / "agent" / "activity_slots.yaml"
        with path.open("r", encoding="utf-8") as f:
            self._cfg: dict[str, Any] = yaml.safe_load(f) or {}

        self.activity_types: list[dict[str, Any]] = self._cfg.get("activity_types", [])
        self.depth_levels: list[dict[str, Any]] = self._cfg.get("depth_levels", [])
        self.intent_instructions: str = self._cfg.get("intent_instructions", "")
        self.depth_detection_instructions: str = self._cfg.get("depth_detection_instructions", "")
        self.common_slots: dict[str, list[dict[str, Any]]] = self._cfg.get("common_slots", {})
        self.purpose_type_mapping: dict[str, list[str]] = self._cfg.get("purpose_type_mapping", {})

    # ---- look-up helpers ------------------------------------------------

    def get_activity_type(self, type_id: str) -> dict[str, Any] | None:
        for at in self.activity_types:
            if at["id"] == type_id:
                return at
        return None

    def get_depth_level(self, level_id: str) -> dict[str, Any] | None:
        for dl in self.depth_levels:
            if dl["id"] == level_id:
                return dl
        return None

    def all_type_ids(self) -> list[str]:
        return [at["id"] for at in self.activity_types]

    def all_depth_ids(self) -> list[str]:
        return [dl["id"] for dl in self.depth_levels]

    # ---- slot gap analysis ----------------------------------------------

    def common_required_slots(self) -> list[dict[str, str]]:
        return self.common_slots.get("required", [])

    def common_optional_slots(self) -> list[dict[str, str]]:
        return self.common_slots.get("optional", [])

    def required_slots(self, type_id: str) -> list[dict[str, str]]:
        at = self.get_activity_type(type_id)
        if not at:
            return []
        return at.get("slots", {}).get("required", [])

    def optional_slots(self, type_id: str) -> list[dict[str, str]]:
        at = self.get_activity_type(type_id)
        if not at:
            return []
        return at.get("slots", {}).get("optional", [])

    def find_missing_slots(
        self,
        type_id: str,
        filled_slot_names: set[str],
        depth_id: str = "outline",
    ) -> dict[str, list[dict[str, str]]]:
        """Return {"required": [...], "optional": [...]} of unfilled slots,
        merging common_slots and activity-type-specific slots."""
        depth = self.get_depth_level(depth_id)
        need_optional = depth and "optional" in (depth.get("required_slots") or [])

        # Merge common required + type-specific required
        all_required = list(self.common_required_slots()) + list(self.required_slots(type_id))
        missing_req = [
            s for s in all_required
            if s["name"] not in filled_slot_names
        ]

        # Merge common optional + type-specific optional
        missing_opt: list[dict[str, str]] = []
        if need_optional:
            all_optional = list(self.common_optional_slots()) + list(self.optional_slots(type_id))
            missing_opt = [
                s for s in all_optional
                if s["name"] not in filled_slot_names
            ]
        return {"required": missing_req, "optional": missing_opt}

    def recommend_types_by_purpose(self, purpose: str) -> list[str]:
        """Given an activity purpose, return recommended activity type IDs."""
        return self.purpose_type_mapping.get(purpose, [])

    # ---- prompt fragments -----------------------------------------------

    def activity_types_summary(self) -> str:
        """Build a concise text block describing all activity types and their slots."""
        parts: list[str] = []

        # Common slots section
        common_req = self.common_required_slots()
        common_opt = self.common_optional_slots()
        if common_req or common_opt:
            lines = ["## 公共槽位（所有活动类型通用）"]
            if common_req:
                lines.append("公共必填槽位:")
                for s in common_req:
                    enum_hint = f"（候选值: {', '.join(s['enum'])}）" if "enum" in s else ""
                    lines.append(f"  - {s['name']}: {s['desc']}{enum_hint}")
            if common_opt:
                lines.append("公共可选槽位:")
                for s in common_opt:
                    lines.append(f"  - {s['name']}: {s['desc']}")
            parts.append("\n".join(lines))

        # Purpose → type mapping
        if self.purpose_type_mapping:
            lines = ["## 活动目的 → 推荐活动类型"]
            for purpose, types in self.purpose_type_mapping.items():
                lines.append(f"  - {purpose}: {', '.join(types)}")
            parts.append("\n".join(lines))

        for at in self.activity_types:
            lines = [f"## {at['id']} — {at['name']}（{at['category']}）"]
            lines.append(at.get("description", ""))
            lines.append(f"映射原始类型: {', '.join(at.get('mapped_types', []))}")
            req = at.get("slots", {}).get("required", [])
            opt = at.get("slots", {}).get("optional", [])
            if req:
                lines.append("必填槽位:")
                for s in req:
                    lines.append(f"  - {s['name']}: {s['desc']}")
            if opt:
                lines.append("可选槽位:")
                for s in opt:
                    lines.append(f"  - {s['name']}: {s['desc']}")
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    def depth_levels_summary(self) -> str:
        """Build a concise text block describing depth levels."""
        parts: list[str] = []
        for dl in self.depth_levels:
            lines = [f"## {dl['id']} — {dl['name']}"]
            lines.append(f"触发信号: {dl.get('trigger_hint', '')}")
            lines.append(f"输出章节: {', '.join(dl.get('output_sections', []))}")
            parts.append("\n".join(lines))
        return "\n\n".join(parts)
