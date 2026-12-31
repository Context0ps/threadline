"""Create/check deterministic pre-v4 LongMemEval rows for refactor regression tests."""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
from pathlib import Path

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, run_semantic_smoke
from threadline.memory import FACT_EXTRACTION_SYSTEM


class GoldenProvider:
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        if system == FACT_EXTRACTION_SYSTEM:
            return ProviderResult('[{"subject":"user","predicate":"note","value":"GOLDFACT","confidence":1,"source_role":"user","operation":"assert"}]', Usage(10, 2))
        if system == FACT_SELECTOR_SYSTEM:
            return ProviderResult('{"ids":[1],"premise":"supported","missing":[]}', Usage(10, 2))
        if "strict benchmark grader" in system:
            return ProviderResult("PASS", Usage(1, 1))
        return ProviderResult("GOLDFACT", Usage(10, 2))


def _item(identifier: str, category: str, sessions: int = 3) -> dict:
    return {
        "question_id": identifier, "question_type": category,
        "question": "What is the GOLDFACT note?", "answer": "GOLDFACT",
        "question_date": "2023/05/06 (Sat) 09:18",
        "haystack_session_ids": [f"{identifier}-s{i}" for i in range(sessions)],
        "haystack_dates": [f"2023/05/{i + 1:02d} (Mon) 09:00" for i in range(sessions)],
        "haystack_sessions": [[{"role": "user", "content": f"GOLDFACT session {i}"}] for i in range(sessions)],
    }


GOLDEN_ITEMS = [
    _item("g-ssu", "single-session-user"), _item("g-ms", "multi-session", 10),
    _item("g-tr", "temporal-reasoning"), _item("g-ku", "knowledge-update"),
    _item("g-fb", "single-session-preference"), _item("g-abs_abs", "single-session-user"),
]


def generate() -> dict:
    configs = {
        "eager-model": SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, retrieval="model"),
        "lazy-fallback": SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, retrieval="model", ingest_policy="lazy"),
        "lexical": SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, retrieval="lexical"),
    }
    result = {"base_commit": "ea42db8edf515271de06a1a4ab17305072ec801f", "configs": {}}
    with tempfile.TemporaryDirectory() as directory:
        dataset = Path(directory) / "golden.json"; dataset.write_text(json.dumps(GOLDEN_ITEMS))
        for name, config in configs.items():
            report = run_semantic_smoke(GoldenProvider(), model="fake-answer", judge_model="fake-judge", dataset=dataset, config=config, price_card=PriceCard("fake", .1, .5, "2026-10-23"), judge_price_card=PriceCard("fake-judge", 10, 50, "2026-10-23"))
            rows = [{key: value for key, value in row.items() if key not in {
                "latency_ms", "latency_breakdown_ms", "baseline_call_ms", "answer_latency_ms",
            }} for row in report["rows"]]
            # V4's opt-in mechanism fields were added after this pre-v4
            # fixture. Their defaults do not change legacy execution, rows, or
            # prompt compatibility, so exclude them from this legacy oracle.
            config_payload = {key: value for key, value in dataclasses.asdict(config).items() if key in {
                "abstain_detector", "abstain_retry", "answer_prompt", "answer_selector_hints",
                "baseline_question_date", "cap_usd", "cases_per_category", "ingest_policy",
                "ingest_workers", "lazy_observed_order", "max_inflight", "max_retries",
                "max_state_chars", "preference_trigger", "require_independent_judge", "retrieval",
                "seed", "session_ranker", "store_context", "use_prefilter", "use_snippet_fallback", "workers",
            }}
            summary = {key: value for key, value in report["summary"].items() if key in {
                "answer_time_fact_selection_input_tokens", "answer_time_input_reduction_pct",
                "answer_time_total_reduction_pct", "baseline_accuracy", "baseline_input_tokens",
                "by_category", "one_time_ingestion_input_tokens", "reported_cost_usd", "retry_count_429",
                "semantic_accuracy", "semantic_answer_input_tokens",
            }}
            result["configs"][name] = {"config": config_payload, "prompt_hash": report["protocol"]["prompt_hash"], "summary": summary, "rows": rows}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path); group.add_argument("--check", type=Path); args = parser.parse_args()
    payload = json.dumps(generate(), indent=1, sort_keys=True) + "\n"
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True); args.write.write_text(payload)
    elif not args.check.exists() or args.check.read_text() != payload:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
