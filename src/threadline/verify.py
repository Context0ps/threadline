"""Bounded retrieve-again controller for Threadline semantic evaluation."""

from __future__ import annotations

from typing import Any

THREADLINE_VERIFY_EXTRA_SESSIONS = 2
THREADLINE_VERIFY_SELECTOR_BUDGET = 40_000
THREADLINE_VERIFY_MAX_ROUNDS = 2


class ThreadlineVerify:
    _rank = {"unsupported": 0, "partial": 1, "supported": 2}

    @classmethod
    def should_run(cls, meta: dict[str, Any], selector_input_tokens: int) -> tuple[bool, str]:
        premise = meta.get("premise")
        missing = [value for value in meta.get("missing", []) if isinstance(value, str) and value.strip()]
        if premise == "supported":
            return False, "premise_supported"
        if premise not in cls._rank or not missing:
            return False, "no_missing"
        if 2 * (selector_input_tokens or 0) > THREADLINE_VERIFY_SELECTOR_BUDGET:
            return False, "budget"
        return True, "completed"

    @classmethod
    def accept(cls, original: dict[str, Any], replacement: dict[str, Any], old_ids: list[int], new_ids: list[int]) -> bool:
        old_rank = cls._rank.get(original.get("premise"), -1)
        new_rank = cls._rank.get(replacement.get("premise"), -1)
        return new_rank > old_rank or (new_rank == old_rank and bool(set(new_ids) - set(old_ids)))

    @staticmethod
    def row(*, fired: bool, reason: str, sessions: list[str] | None = None, premise: str | None = None, new_fact_ids: list[int] | None = None, accepted: bool = False, selector_input_tokens: int = 0, query_terms: list[str] | None = None) -> dict[str, Any]:
        return {"strategy": "threadline-verify-v1", "round2_fired": fired, "stop_reason": reason,
            "round2_query_terms": query_terms or [], "round2_sessions": sessions or [],
            "round2_premise": premise, "round2_new_fact_ids": new_fact_ids or [],
            "round2_accepted": accepted, "round2_selector_input_tokens": selector_input_tokens}
