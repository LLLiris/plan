from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class ValidationResult:
    ok: bool
    issues: list[str]
    citations: list[int]


class OutputValidator:
    """Validate grounded output and citation consistency."""

    CITATION_RE = re.compile(r"\[E(\d+)\]")

    def validate(self, text: str, planner_context: dict[str, Any]) -> ValidationResult:
        issues: list[str] = []
        constraints = planner_context.get("constraints", {}) or {}
        evidence_count = len(planner_context.get("static_evidence", []) or [])

        citations = [int(x) for x in self.CITATION_RE.findall(text or "")]

        if constraints.get("citation_required") and not citations:
            issues.append("missing_citation")

        if constraints.get("grounded_only") and citations:
            for idx in citations:
                if idx < 1 or idx > evidence_count:
                    issues.append(f"invalid_citation:E{idx}")

        if constraints.get("no_unverified_claims"):
            # Lightweight check: reject very absolute wording when no citations exist.
            absolutes = ["一定", "必然", "百分之百", "绝对"]
            if any(w in (text or "") for w in absolutes) and not citations:
                issues.append("absolute_claim_without_citation")

        return ValidationResult(ok=not issues, issues=issues, citations=citations)
