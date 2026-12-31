"""Deterministic, no-provider evaluation gates for Threadline memory policies."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

from threadline.longmemeval import SmokeConfig, _category, lexical_packet, lexical_session_ids
from threadline.memory import FactDraft, SemanticMemory, preference_trigger_fires
from threadline.runtime import Runtime


@dataclass(frozen=True)
class _MemoryCase:
    name: str
    facts: tuple[FactDraft, ...]
    query: str
    expected_values: tuple[str, ...]
    excluded_values: tuple[str, ...] = ()


_MEMORY_CASES = (
    _MemoryCase(
        "update_supersedes_current_value",
        (
            FactDraft("project", "status", "planning", operation="assert", evidence="The project is in planning."),
            FactDraft("project", "status", "launched", operation="update", evidence="The project launched today."),
        ),
        "What is the current project status?",
        ("launched",),
        ("planning",),
    ),
    _MemoryCase(
        "history_query_retains_superseded_value",
        (
            FactDraft("project", "status", "planning", operation="assert", evidence="The project is in planning."),
            FactDraft("project", "status", "launched", operation="update", evidence="The project launched today."),
        ),
        "What was the project status before it launched?",
        ("planning", "launched"),
    ),
    _MemoryCase(
        "assistant_decision_is_durable",
        (FactDraft("release", "recommendation", "ship the green plan on Tuesday", source_role="assistant", evidence="Ship the green plan on Tuesday."),),
        "Which release plan was recommended?",
        ("ship the green plan on Tuesday",),
    ),
    _MemoryCase(
        "distinct_preferences_coexist",
        (
            FactDraft("user", "preference", "dark mode", evidence="I prefer dark mode."),
            FactDraft("user", "preference", "weekly summaries", evidence="I prefer weekly summaries."),
        ),
        "What preferences did the user state?",
        ("dark mode", "weekly summaries"),
    ),
)


def run_local_memory_regression() -> dict[str, Any]:
    """Exercise critical memory invariants without a model or token estimate."""
    rows: list[dict[str, Any]] = []
    with TemporaryDirectory() as directory:
        runtime = Runtime(directory)
        memory = SemanticMemory(runtime)
        for index, case in enumerate(_MEMORY_CASES):
            session_id = f"case-{index}"
            runtime.create_session(session_id, {"memory_policy": "typed-fact-hybrid-v2"})
            memory.remember(session_id, list(case.facts), source="offline-regression", observed_at=1_700_000_000 + index)
            recalled = memory.recall(session_id, case.query)
            values = tuple(str(fact["value"]) for fact in recalled.facts)
            missing = [value for value in case.expected_values if value not in values]
            forbidden = [value for value in case.excluded_values if value in values]
            rows.append({
                "case": case.name,
                "passed": not missing and not forbidden,
                "expected_values": list(case.expected_values),
                "retrieved_values": list(values),
                "missing": missing,
                "unexpected": forbidden,
                "strategy": recalled.strategy,
            })
    return {
        "protocol": {
            "benchmark": "Threadline local-memory regression",
            "provider_calls": 0,
            "token_claim": "none; this is deterministic behavior coverage, not API usage evidence.",
        },
        "summary": {"cases": len(rows), "passed": sum(row["passed"] for row in rows), "failed": sum(not row["passed"] for row in rows)},
        "rows": rows,
    }


def _percent(numerator: int | float, denominator: int | float) -> float | None:
    return round(100 * numerator / denominator, 2) if denominator else None


def _summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    cases = len(rows)
    gold_total = sum(row["gold_sessions"] for row in rows)
    retrieved_gold = sum(row["retrieved_gold_sessions"] for row in rows)
    covered = sum(row["all_gold_sessions_retrieved"] for row in rows)
    full_chars = sum(row["full_history_characters"] for row in rows)
    packet_chars = sum(row["packet_characters"] for row in rows)
    return {
        "cases": cases,
        "mean_session_recall_pct": _percent(retrieved_gold, gold_total),
        "answer_session_coverage_pct": _percent(covered, cases),
        "mean_selected_sessions": round(sum(row["selected_sessions"] for row in rows) / cases, 2) if cases else 0.0,
        "full_history_characters": full_chars,
        "retrieved_packet_characters": packet_chars,
        "character_reduction_pct": _percent(full_chars - packet_chars, full_chars),
    }


def run_longmemeval_retrieval_audit(
    dataset: Path, *, session_limits: tuple[int, ...] = (1, 4, 8), max_state_chars: int = 48_000,
) -> dict[str, Any]:
    """Measure label-free lexical session retrieval against LongMemEval labels locally.

    The labels are used only after retrieval as a diagnostic. This is not a
    task-accuracy test, semantic-memory evaluation, or provider billing metric.
    """
    if not session_limits or any(limit < 1 for limit in session_limits):
        raise ValueError("session_limits must contain positive integers.")
    items = json.loads(dataset.read_text())
    policies: dict[str, Any] = {}
    for limit in sorted(set(session_limits)):
        rows: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            selected = lexical_session_ids(item, limit)
            _, packet = lexical_packet(item, limit, max_state_chars)
            gold = {str(session_id) for session_id in item["answer_session_ids"]}
            retrieved = set(selected) & gold
            row = {
                "case": item["question_id"],
                "category": _category(item),
                "gold_sessions": len(gold),
                "retrieved_gold_sessions": len(retrieved),
                "all_gold_sessions_retrieved": gold.issubset(set(selected)),
                "selected_sessions": len(selected),
                "full_history_characters": len("\n".join(str(session) for session in item["haystack_sessions"])),
                "packet_characters": len(packet),
            }
            rows.append(row)
            grouped[row["category"]].append(row)
        policies[f"lexical_top_{limit}"] = {
            "summary": _summary(rows),
            "by_category": {category: _summary(category_rows) for category, category_rows in sorted(grouped.items())},
        }
    return {
        "protocol": {
            "benchmark": "LongMemEval-S retrieval audit",
            "dataset": str(dataset),
            "cases": len(items),
            "retrieval": "lexical-question-term-v1",
            "provider_calls": 0,
            "disclosure": "LongMemEval answer-session labels are used only for offline diagnostic scoring. Character counts describe serialized context size and are not provider token or billing measurements.",
        },
        "policies": policies,
    }


def session_recall(dataset: Path, *, ranker: str, ks: tuple[int, ...] = (4, 8, 12)) -> dict[str, Any]:
    """Score a named label-free session ranker against LongMemEval labels offline."""
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive integers.")
    items = json.loads(dataset.read_text())
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    for item in items:
        category = _category(item)
        gold = {str(session_id) for session_id in item["answer_session_ids"]}
        ranking = lexical_session_ids(item, max(ks), ranker=ranker)
        row: dict[str, Any] = {"case": item["question_id"], "category": category, "gold_sessions": sorted(gold), "ranks": {}}
        for k in sorted(set(ks)):
            selected = set(ranking[:k])
            row["ranks"][str(k)] = {"any": bool(gold & selected), "all": gold.issubset(selected)}
        rows.append(row)
        by_category[category].append(row)

    def metrics(group: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
        return {
            str(k): {
                "cases": len(group),
                "any_pct": _percent(sum(bool(row["ranks"][str(k)]["any"]) for row in group), len(group)),
                "all_pct": _percent(sum(bool(row["ranks"][str(k)]["all"]) for row in group), len(group)),
            }
            for k in sorted(set(ks))
        }

    return {
        "protocol": {
            "benchmark": "LongMemEval-S session recall", "dataset": str(dataset), "cases": len(rows),
            "ranker": ranker, "ks": list(sorted(set(ks))), "provider_calls": 0,
            "disclosure": "Answer-session labels are used only after label-free ranking for offline retrieval diagnostics; this is not answer quality or billing evidence.",
        },
        "summary": metrics(rows),
        "by_category": {category: metrics(group) for category, group in sorted(by_category.items())},
        "rows": rows,
    }


def preference_trigger_audit(dataset: Path) -> dict[str, Any]:
    """Count preference-trigger coverage by LongMemEval-S category locally."""
    items = json.loads(dataset.read_text())
    # Keep LongMemEval's source question_type (rather than the evaluation
    # helper's abstention normalization) so these counts are directly
    # comparable to the published 500-case trigger table.
    categories = sorted({str(item["question_type"]) for item in items})
    triggers: dict[str, dict[str, dict[str, int]]] = {}
    for trigger in ("v1", "v2"):
        by_category: dict[str, dict[str, int]] = {}
        for category in categories:
            group = [item for item in items if str(item["question_type"]) == category]
            fired = sum(preference_trigger_fires(str(item["question"]), trigger) for item in group)
            by_category[category] = {"questions": len(group), "triggered": fired}
        triggers[trigger] = by_category
    return {
        "protocol": {
            "benchmark": "LongMemEval-S preference-trigger audit",
            "dataset": str(dataset),
            "cases": len(items),
            "provider_calls": 0,
            "disclosure": "This is a deterministic question-pattern coverage audit, not an answer-quality or billing measurement.",
        },
        "triggers": triggers,
    }
