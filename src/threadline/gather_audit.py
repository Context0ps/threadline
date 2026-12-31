"""Offline audit of entity-gather recall against cached LoCoMo memories."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

from threadline.gather import ThreadlineGather
from threadline.locomo import ThreadlineLoCoMoLoader, dataset_sha256, locomo_stratified_cases
from threadline.locomo_eval import ThreadlineConversationCache
from threadline.memory import PrefilterConfig, prefilter_facts
from threadline.runtime import Runtime
from threadline.store import ThreadlineFactStore, ThreadlineHub


class _NoCallsProvider:
    def complete(self, **_kwargs):
        raise AssertionError("gather audit must not call a provider")


def run_gather_audit(
    *, dataset: Path, memory_cache_dir: Path, model: str = "gpt-6-luna",
    cases_per_category: int = 50, categories: tuple[int, ...] = (1, 2, 3, 4),
    seed: int = 20261006, ingest_workers: int = 1,
    ingest_schedule: str | None = None, role_map: str = "both-user",
    image_render: str = "caption", question_date: str = "last-session",
    date_format: str = "lme", provider: Any | None = None,
) -> dict[str, Any]:
    """Compare tier-1 fact evidence-session recall with tier-1 plus gathered facts."""
    provider = provider or _NoCallsProvider()
    loader = ThreadlineLoCoMoLoader(role_map, image_render, question_date, date_format)
    items = loader.load(dataset)
    cases = [item for item in locomo_stratified_cases(items, cases_per_category, seed)
             if item["locomo"]["category"] in categories]
    config = type("GatherAuditConfig", (), {
        "ingest_policy": "eager", "ingest_workers": ingest_workers,
        "threadline_ingest_schedule": ingest_schedule,
    })()
    cache = ThreadlineConversationCache(memory_cache_dir, policy="reuse")
    gatherer = ThreadlineGather()
    rows: list[dict[str, Any]] = []
    for item in cases:
        sample_id = str(item["locomo"]["sample_id"])
        cached = cache.open_existing(sample_id=sample_id, item=item, model=model, config=config)
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime = Runtime(temp_dir)
            with closing(sqlite3.connect(cached.db_path)) as source, closing(sqlite3.connect(runtime.db_path)) as target:
                source.backup(target)
            facts = runtime.memory_facts("case", include_superseded=True)
            tier1, _meta = prefilter_facts(item["question"], facts, config=PrefilterConfig(
                max_facts=60, preference_quota=6, temporal_quota=6, preference_trigger="v2"))
            gather = gatherer.gather(item["question"], facts, ThreadlineHub.build(facts))
            tier1_sessions = {sid for fact in tier1
                if (sid := ThreadlineFactStore.source_session_id(fact.get("source"))) is not None}
            gathered_sessions = {sid for fact in gather["facts"]
                if (sid := ThreadlineFactStore.source_session_id(fact.get("source"))) is not None}
            gold = set(item["locomo"]["evidence_session_ids"])
            denominator = len(gold)
            rows.append({
                "case": item["question_id"], "category": item["locomo"]["category"],
                "shape": gather["shape"], "keys": gather["keys"],
                "tier1_fact_ids": [int(fact["id"]) for fact in tier1],
                "gathered_fact_ids": [int(fact["id"]) for fact in gather["facts"]],
                "gold_evidence_session_ids": sorted(gold),
                "tier1_evidence_session_recall": len(gold & tier1_sessions) / denominator if denominator else None,
                "tier1_plus_gather_evidence_session_recall": len(gold & (tier1_sessions | gathered_sessions)) / denominator if denominator else None,
            })

    def mean(key: str, selected: list[dict[str, Any]]) -> float | None:
        values = [float(row[key]) for row in selected if row[key] is not None]
        return sum(values) / len(values) if values else None

    fired = [row for row in rows if row["shape"] is not None]
    novel_facts = [set(row["gathered_fact_ids"]) - set(row["tier1_fact_ids"]) for row in rows]
    ids = [row["case"] for row in rows]
    return {
        "protocol": {
            "benchmark": "LoCoMo", "dataset": str(dataset), "dataset_sha256": dataset_sha256(dataset),
            "memory_cache_dir": str(memory_cache_dir), "model": model, "cases": len(rows),
            "cases_per_category": cases_per_category, "categories": list(categories), "seed": seed,
            "planned_case_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "provider_calls": 0, "gold_use": "Labels are read only for this offline evidence-session recall audit.",
            **loader.as_protocol(),
        },
        "summary": {
            "gather_fired_cases": len(fired),
            "gather_fire_rate": len(fired) / len(rows) if rows else None,
            "mean_gathered_facts": sum(len(row["gathered_fact_ids"]) for row in rows) / len(rows) if rows else None,
            "cases_with_gathered_facts_outside_tier1": sum(bool(ids) for ids in novel_facts),
            "mean_gathered_facts_outside_tier1": sum(len(ids) for ids in novel_facts) / len(rows) if rows else None,
            "tier1_evidence_session_recall": mean("tier1_evidence_session_recall", rows),
            "tier1_plus_gather_evidence_session_recall": mean("tier1_plus_gather_evidence_session_recall", rows),
            "fired_tier1_evidence_session_recall": mean("tier1_evidence_session_recall", fired),
            "fired_tier1_plus_gather_evidence_session_recall": mean("tier1_plus_gather_evidence_session_recall", fired),
            "by_category": {
                str(category): {"cases": len(selected), "gather_fired": sum(row["shape"] is not None for row in selected),
                    "tier1_recall": mean("tier1_evidence_session_recall", selected),
                    "tier1_plus_gather_recall": mean("tier1_plus_gather_evidence_session_recall", selected)}
                for category in categories if (selected := [row for row in rows if row["category"] == category])
            },
        },
        "rows": rows,
    }
