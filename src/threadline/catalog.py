"""Adaptive catalog-depth policy for model fact selection."""

from __future__ import annotations

from typing import Any


THREADLINE_CATALOG_TIER1 = 60


class ThreadlineCatalog:
    @staticmethod
    def should_escalate(selector_meta: dict[str, Any], selected_ids: list[int]) -> bool:
        return (
            selector_meta.get("premise") != "supported"
            or bool(selector_meta.get("missing"))
            or not selected_ids
        )

    @staticmethod
    def row(*, tier: str, tier1_size: int | None, tier2_size: int) -> dict[str, Any]:
        return {"strategy": "threadline-rank-adaptive-v1", "tier": tier, "tier1_size": tier1_size, "tier2_size": tier2_size}
