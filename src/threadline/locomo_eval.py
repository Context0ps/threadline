"""Amortized LoCoMo evaluation with a verified, content-addressed memory cache."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from threadline.locomo import (
    ADVERSARIAL_GOLD, LOCOMO_CATEGORY_NAMES, LOCOMO_HEADLINE_EXCLUDES,
    ThreadlineLoCoMoLoader, dataset_sha256, locomo_stratified_cases,
)
from threadline.locomo_scoring import ThreadlineLoCoMoScorer, normalize_answer
from threadline.longmemeval import _cost
from threadline.memory import FACT_EXTRACTION_SYSTEM, ChunkConfig, IngestConfig, _chunk_session
from threadline.models import Usage
from threadline.reporting import PriceCard
from threadline.runtime import Runtime
from threadline.semantic_eval import (
    SemanticSmokeConfig, _answer_case_from_memory, _build_case_memory, _process_case,
    _resolved_ingest_schedule, _validate_mechanism_config,
)


LOCOMO_MEMORY_CACHE_FORMAT = "locomo-memory-v1"
LOCOMO_SELECTION = "locomo-incremental-typed-fact-model-v1"


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_report_exclude_ids(path: Path) -> tuple[str, ...]:
    """Read newline IDs or case IDs from a saved report's rows."""
    text = Path(path).read_text()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, list):
        ids = [str(item) for item in value]
    elif isinstance(value, dict):
        if isinstance(value.get("rows"), list):
            ids = [str(row["case"]) for row in value["rows"] if isinstance(row, dict) and row.get("case")]
        elif isinstance(value.get("case_ids"), list):
            ids = [str(item) for item in value["case_ids"]]
        else:
            ids = []
    else:
        ids = [line.strip() for line in text.splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"No case IDs found in report-exclude file: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate case IDs in report-exclude file: {path}")
    return tuple(ids)


def _cache_entry_directory(root: Path, sample_id: str, key: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sample_id)
    return Path(root) / f"{safe_id}-{key[:16]}"


def memory_cache_key(conversation_hash: str, model: str, config: SemanticSmokeConfig) -> str:
    payload = {
        "cache_format": LOCOMO_MEMORY_CACHE_FORMAT,
        "conversation_hash": conversation_hash,
        "model": model,
        "fact_extraction_system_sha256": _sha(FACT_EXTRACTION_SYSTEM),
        "ingest_policy": config.ingest_policy,
        "ingest_mode": "parallel" if config.ingest_workers > 1 else "serial",
        "chunk_config": dataclasses.asdict(ChunkConfig()),
        "max_digest_keys": IngestConfig().max_digest_keys,
        "memory_policy": "typed-fact-hybrid-v2",
    }
    if config.threadline_ingest_schedule == "threadline-wave-digest-v1":
        payload["ingest_schedule"] = config.threadline_ingest_schedule
    return _sha(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def memory_cache_key_inputs(model: str, config: SemanticSmokeConfig) -> dict[str, Any]:
    payload = {
        "cache_format": LOCOMO_MEMORY_CACHE_FORMAT,
        "model": model,
        "fact_extraction_system_sha256": _sha(FACT_EXTRACTION_SYSTEM),
        "ingest_policy": config.ingest_policy,
        "ingest_mode": "parallel" if config.ingest_workers > 1 else "serial",
        "chunk_config": dataclasses.asdict(ChunkConfig()),
        "max_digest_keys": IngestConfig().max_digest_keys,
        "memory_policy": "typed-fact-hybrid-v2",
    }
    if config.threadline_ingest_schedule == "threadline-wave-digest-v1":
        payload["ingest_schedule"] = config.threadline_ingest_schedule
    return payload


def estimate_locomo(
    items: list[dict[str, Any]], *, cases_per_category: int, seed: int,
    categories: tuple[int, ...] = (1, 2, 3, 4, 5), role_map: str = "both-user",
    image_render: str = "caption", question_date: str = "last-session", date_format: str = "lme",
    price_card: PriceCard | None = None, judge_price_card: PriceCard | None = None,
    memory_cache_dir: Path | None = None, model: str = "gpt-6-luna",
    conversations_filter: tuple[str, ...] = (),
    case_ids: tuple[str, ...] = (), semantic_config: SemanticSmokeConfig | None = None,
) -> dict[str, Any]:
    """Estimate LoCoMo run cost offline using the registered sample and study ratios.

    This intentionally returns a range: ingestion output varies substantially
    by extractor and the spec's lower and upper ratios are historical estimates.
    It never constructs or contacts a provider.
    """
    loader = ThreadlineLoCoMoLoader(role_map, image_render, question_date, date_format)
    # `items` are already loader-shaped, so re-rendering is unnecessary; sampling
    # preserves the benchmark's shared RNG ordering exactly.
    cases = [item for item in locomo_stratified_cases(items, cases_per_category, seed)
             if item["locomo"]["category"] in categories]
    if len(set(conversations_filter)) != len(conversations_filter) or len(set(case_ids)) != len(case_ids):
        raise ValueError("LoCoMo conversation and case filters must not contain duplicates")
    if conversations_filter:
        cases = [item for item in cases if item["locomo"]["sample_id"] in conversations_filter]
    if case_ids:
        wanted = set(case_ids)
        cases = [item for item in cases if str(item["question_id"]) in wanted]
        unknown = wanted - {str(item["question_id"]) for item in cases}
        if unknown:
            raise ValueError(f"Unknown --case-ids: {', '.join(sorted(unknown))}")
    conversations = {item["locomo"]["sample_id"]: item for item in cases}
    answer_card = price_card or PriceCard("gpt-6-luna", 0.10, 0.50, "2026-10-23")
    judge_card = judge_price_card or PriceCard("gpt-6-astra", 10.0, 50.0, "2026-10-23")
    chars_per_token = 4.74
    source_tokens = 0
    chunk_count = 0
    cache_misses = set(conversations)
    if memory_cache_dir is not None:
        for sample_id, item in conversations.items():
            key = memory_cache_key(str(item["locomo"]["conversation_hash"]), model, semantic_config or SemanticSmokeConfig(retrieval="model", ingest_policy="eager"))
            directory = _cache_entry_directory(memory_cache_dir, sample_id, key)
            try:
                manifest = json.loads((directory / "manifest.json").read_text())
                db_path = directory / "threadline.db"
                valid = manifest.get("complete") is True and manifest.get("memory_cache_key") == key and db_path.is_file() and hashlib.sha256(db_path.read_bytes()).hexdigest() == manifest.get("memory_db_sha256")
            except (OSError, ValueError, json.JSONDecodeError):
                valid = False
            if valid:
                cache_misses.discard(sample_id)
    for item in conversations.values():
        if item["locomo"]["sample_id"] not in cache_misses:
            continue
        for sid, date, turns in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
            chunks = _chunk_session(sid, date, turns, ChunkConfig())
            chunk_count += len(chunks)
            source_tokens += sum(len(str(turn.get("content", ""))) for turn in turns) / chars_per_token
    n = len(cases)
    # The study estimates use the same average token profile for both arms;
    # baseline history is included in its independently measured full-context cost.
    baseline_input = round(n * 39_100_000 / 1_986)
    selector_input = n * 14_083
    semantic_input = n * 3_259
    baseline_output = n * 112
    semantic_output = n * 95
    judge_input = n * 377
    judge_output = 0
    ingestion_input = round(source_tokens * 1.8 + chunk_count * 2_150)
    ingestion_output_low = round(source_tokens * 1.87)
    ingestion_output_high = round(source_tokens * 2.5)

    def priced(input_tokens: int, output_tokens: int, card: PriceCard) -> float:
        return (input_tokens * card.input_per_million_usd + output_tokens * card.output_per_million_usd) / 1_000_000

    ingestion_low = priced(ingestion_input, ingestion_output_low, answer_card)
    ingestion_high = priced(ingestion_input, ingestion_output_high, answer_card)
    baseline_cost = priced(baseline_input, baseline_output, answer_card)
    selector_cost = priced(selector_input, n * 249, answer_card)
    semantic_cost = priced(semantic_input, semantic_output, answer_card)
    judge_cost = priced(judge_input, judge_output, judge_card)
    total_low = ingestion_low + baseline_cost + selector_cost + semantic_cost + judge_cost
    total_high = ingestion_high + baseline_cost + selector_cost + semantic_cost + judge_cost
    return {
        "estimate": True, "planned_cases": n,
        "planned_case_ids_sha256": _sha("\n".join(str(item["question_id"]) for item in cases)),
        "sampling_seed": seed, "locomo_categories": list(categories),
        "prompt_hash": _locomo_prompt_hash(semantic_config or SemanticSmokeConfig(retrieval="model", ingest_policy="eager"), loader),
        "estimated_cost_usd_low": round(total_low, 4), "estimated_cost_usd_high": round(total_high, 4),
        "cache_misses_estimate": sorted(cache_misses),
        "cost_breakdown_usd_estimate": {"ingestion_low": round(ingestion_low, 4),
            "ingestion_high": round(ingestion_high, 4), "baseline": round(baseline_cost, 4),
            "selector": round(selector_cost, 4), "semantic_answer": round(semantic_cost, 4), "judge": round(judge_cost, 4)},
        "token_estimates": {"source_tokens": round(source_tokens), "chunks": chunk_count,
            "ingestion_input": ingestion_input, "ingestion_output_low": ingestion_output_low,
            "ingestion_output_high": ingestion_output_high, "baseline_input": baseline_input,
            "selector_input": selector_input, "semantic_answer_input": semantic_input,
            "judge_input": judge_input},
        "estimate_note": "Range estimate based on the registered LoCoMo token ratios and current price cards; not a measurement. Provider calls are zero.",
    }


@dataclass(frozen=True)
class ThreadlineCachedConversation:
    sample_id: str
    conversation_hash: str
    memory_cache_key: str
    directory: Path
    db_path: Path
    manifest: dict[str, Any]
    cache_hit: bool


class ThreadlineConversationCache:
    def __init__(self, root: Path, *, policy: str = "reuse") -> None:
        if policy not in ("reuse", "rebuild"):
            raise ValueError("memory_cache policy must be reuse or rebuild")
        self.root, self.policy = Path(root), policy
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, sample_id: str, key: str) -> Path:
        return _cache_entry_directory(self.root, sample_id, key)

    def open_existing(self, *, sample_id: str, item: dict[str, Any], model: str,
                      config: SemanticSmokeConfig) -> ThreadlineCachedConversation:
        """Open only a complete matching cache; resume must never rebuild paid state."""
        conv_hash = str(item["locomo"]["conversation_hash"])
        key = memory_cache_key(conv_hash, model, config)
        directory = self._directory(sample_id, key)
        db_path = directory / "threadline.db"
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
            valid = (manifest.get("complete") is True and manifest.get("memory_cache_key") == key
                and manifest.get("conversation_hash") == conv_hash and db_path.is_file()
                and hashlib.sha256(db_path.read_bytes()).hexdigest() == manifest.get("memory_db_sha256"))
        except (OSError, ValueError, json.JSONDecodeError):
            valid, manifest = False, {}
        if not valid:
            raise ValueError(f"memory for {sample_id} changed since the checkpoint; answers would mix two memories — start a new --output")
        return ThreadlineCachedConversation(sample_id, conv_hash, key, directory, db_path, manifest, True)

    def resolve(self, *, sample_id: str, item: dict[str, Any], provider: Any, model: str,
                config: SemanticSmokeConfig, price_card: PriceCard) -> ThreadlineCachedConversation:
        if config.ingest_policy != "eager":
            raise ValueError("LoCoMo supports --ingest-policy eager only")
        conv_hash = str(item["locomo"]["conversation_hash"])
        key = memory_cache_key(conv_hash, model, config)
        final_dir = self._directory(sample_id, key)
        manifest_path, db_path = final_dir / "manifest.json", final_dir / "threadline.db"
        if self.policy == "reuse" and final_dir.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
                valid = manifest.get("complete") is True and manifest.get("memory_cache_key") == key and manifest.get("conversation_hash") == conv_hash and db_path.is_file() and hashlib.sha256(db_path.read_bytes()).hexdigest() == manifest.get("memory_db_sha256")
            except (OSError, ValueError, json.JSONDecodeError):
                valid = False
                manifest = {}
            if not valid:
                raise ValueError(f"memory cache {final_dir} is corrupt or stale; delete it or use --memory-cache rebuild")
            return ThreadlineCachedConversation(sample_id, conv_hash, key, final_dir, db_path, manifest, True)
        temp_dir = self.root / f".building-{sample_id}-{key[:16]}-{os.getpid()}-{time.time_ns()}"
        temp_dir.mkdir(parents=True)
        started = time.perf_counter()
        runtime = Runtime(temp_dir)
        temp_db_path = temp_dir / "threadline.db"
        memory, usages, _selector_meta = _build_case_memory(provider, model, item, config, runtime)
        with closing(sqlite3.connect(runtime.db_path)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        facts = runtime.memory_facts("case", include_superseded=True)
        chunk_count = sum(len(_chunk_session(sid, date, turns, ChunkConfig())) for sid, date, turns in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]))
        cost = _cost(price_card, usages)
        manifest = {
            "cache_format": LOCOMO_MEMORY_CACHE_FORMAT, "memory_cache_key": key,
            "conversation_hash": conv_hash, "sample_id": sample_id, "model": model,
            "sessions": len(item["haystack_session_ids"]), "chunks": chunk_count,
            "stored_facts": len(facts),
            "ingestion_usage": {
                "calls": len(usages), "input_tokens": sum(u.input_tokens or 0 for u in usages),
                "output_tokens": sum(u.output_tokens or 0 for u in usages),
                "reasoning_tokens": sum(u.reasoning_tokens or 0 for u in usages),
                "rate_limit_retries": sum(u.rate_limit_retries for u in usages),
            },
            "ingestion_cost_usd_at_build": cost,
            "price_card_at_build": dataclasses.asdict(price_card),
            "built_at": datetime.now(timezone.utc).isoformat(),
            "build_wall_seconds": round(time.perf_counter() - started, 6),
            "complete": True,
        }
        manifest["memory_db_sha256"] = hashlib.sha256(temp_db_path.read_bytes()).hexdigest()
        (temp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if final_dir.exists() and self.policy == "rebuild":
            shutil.rmtree(final_dir)
        try:
            os.replace(temp_dir, final_dir)
        except OSError:
            # A concurrent builder may have won; use only a verified complete cache.
            if not final_dir.exists():
                raise
            shutil.rmtree(temp_dir, ignore_errors=True)
            return self.resolve(sample_id=sample_id, item=item, provider=provider, model=model, config=config, price_card=price_card)
        return ThreadlineCachedConversation(sample_id, conv_hash, key, final_dir, final_dir / "threadline.db", manifest, False)

    def answer(self, cache: ThreadlineCachedConversation, provider: Any, model: str, item: dict[str, Any], config: SemanticSmokeConfig):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            with closing(sqlite3.connect(cache.db_path)) as src, closing(sqlite3.connect(runtime.db_path)) as dst:
                src.backup(dst)
            from threadline.memory import SemanticMemory
            memory = SemanticMemory(runtime)
            return _answer_case_from_memory(provider, model, item, config, runtime, memory, {}, [])


@dataclass(frozen=True)
class ThreadlineLoCoMoRunConfig:
    semantic: SemanticSmokeConfig = dataclasses.field(default_factory=lambda: SemanticSmokeConfig(retrieval="model", ingest_policy="eager"))
    cases_per_category: int = 10
    seed: int = 20261006
    categories: tuple[int, ...] = (1, 2, 3, 4, 5)
    role_map: str = "both-user"
    image_render: str = "caption"
    question_date: str = "last-session"
    date_format: str = "lme"
    f1_stemmer: str = "porter-nltk"
    memory_cache_dir: Path = Path("reports/locomo-memory-cache")
    memory_cache: str = "reuse"
    conversations_filter: tuple[str, ...] = ()
    case_ids: tuple[str, ...] = ()
    total_cap_usd: float = 3.0
    workers: int = 1
    checkpoint_path: Path | None = None
    resume: bool = False
    ingest_policy_label: str = "eager"
    report_exclude_ids: tuple[str, ...] = ()


def _is_pass(row: dict[str, Any], key: str) -> bool:
    return bool(row.get(key, {}).get("passed"))


class _LimitedProvider:
    """Per-run request limiter, independent of concurrent evaluator globals."""
    def __init__(self, provider: Any, limit: int, semaphore: threading.BoundedSemaphore | None = None) -> None:
        self.provider = provider
        self.semaphore = semaphore or threading.BoundedSemaphore(limit)

    def complete(self, *, model: str, system: str, user: str):
        with self.semaphore:
            return self.provider.complete(model=model, system=system, user=user)


def _answer_locomo_item(
    cache: ThreadlineConversationCache, provider: Any, judge: Any, model: str, judge_model: str, item: dict[str, Any],
    semantic: SemanticSmokeConfig, price_card: PriceCard, judge_price_card: PriceCard,
    case_index: int, cached: ThreadlineCachedConversation, scorer: ThreadlineLoCoMoScorer,
) -> tuple[dict[str, Any], float]:
    sample_id = item["locomo"]["sample_id"]
    row, row_cost = _process_case(provider, judge, model, judge_model, item, semantic, price_card, judge_price_card, case_index,
        ingest_fn=lambda _provider, _model, _item, _semantic: cache.answer(cached, _provider, _model, _item, _semantic),
        record_initial_passed=True)
    row["conversation_id"] = sample_id
    row["conversation_hash"] = item["locomo"]["conversation_hash"]
    row["locomo_category"] = item["locomo"]["category"]
    row["gold_kind"] = item["locomo"]["gold_kind"]
    row["evidence_session_ids"] = item["locomo"]["evidence_session_ids"]
    row["evidence_parse_errors"] = item["locomo"]["evidence_parse_errors"]
    category = item["locomo"]["category"]
    if category == 5:
        row["f1_baseline"] = row["f1_semantic"] = None
        row["official_adversarial_match_baseline"] = scorer.score(5, row["baseline"]["answer"], item["answer"])
        row["official_adversarial_match_semantic"] = scorer.score(5, row["semantic_context"]["answer"], item["answer"])
        trap = item["locomo"].get("adversarial_answer")
        row["trap_hit_baseline"] = bool(trap and normalize_answer(trap) in normalize_answer(row["baseline"]["answer"])) if item["locomo"]["gold_kind"] == "abstain" else False
        row["trap_hit_semantic"] = bool(trap and normalize_answer(trap) in normalize_answer(row["semantic_context"]["answer"])) if item["locomo"]["gold_kind"] == "abstain" else False
    else:
        row["f1_baseline"] = scorer.score(category, row["baseline"]["answer"], item["answer"])
        row["f1_semantic"] = scorer.score(category, row["semantic_context"]["answer"], item["answer"])
    row["ingestion"] = {"input_tokens": 0, "output_tokens": 0}
    row["ingestion_attribution"] = "conversation"
    return row, row_cost


def _estimate_case_cost(item: dict[str, Any], answer_card: PriceCard, judge_card: PriceCard) -> float:
    from threadline.longmemeval import _session_text
    baseline_tokens = round(len(_session_text(item)) / 4.74)
    return sum((
        _cost(answer_card, [Usage(baseline_tokens, 112)]),
        _cost(answer_card, [Usage(14_083, 249)]),
        _cost(answer_card, [Usage(3_259, 95)]),
        _cost(judge_card, [Usage(377, 0)]),
    ))


def run_locomo_semantic_holdout(provider: Any, *, judge_provider: Any | None = None, model: str,
    judge_model: str, dataset: Path, config: ThreadlineLoCoMoRunConfig,
    price_card: PriceCard, judge_price_card: PriceCard) -> dict[str, Any]:
    _validate_mechanism_config(config.semantic)
    if config.semantic.ingest_policy != "eager":
        raise ValueError("LoCoMo v1 supports --ingest-policy eager only")
    if len(set(config.case_ids)) != len(config.case_ids) or len(set(config.conversations_filter)) != len(config.conversations_filter):
        raise ValueError("LoCoMo conversation and case filters must not contain duplicates")
    loader = ThreadlineLoCoMoLoader(config.role_map, config.image_render, config.question_date, config.date_format)
    items = loader.load(dataset)
    cases = locomo_stratified_cases(items, config.cases_per_category, config.seed)
    # Apply the quick-check category and diagnostic id filters only after the shared-RNG sampler.
    cases = [it for it in cases if it["locomo"]["category"] in config.categories]
    if config.conversations_filter:
        known_conversations = {str(it["locomo"]["sample_id"]) for it in items}
        unknown = set(config.conversations_filter) - known_conversations
        if unknown:
            raise ValueError(f"Unknown --conversations: {', '.join(sorted(unknown))}")
        cases = [it for it in cases if it["locomo"]["sample_id"] in config.conversations_filter]
    if config.case_ids:
        wanted = set(config.case_ids)
        cases = [it for it in cases if it["question_id"] in wanted]
        unknown = wanted - {it["question_id"] for it in cases}
        if unknown:
            raise ValueError(f"Unknown --case-ids: {', '.join(sorted(unknown))}")
    planned_ids_sha = _sha("\n".join(it["question_id"] for it in cases))
    if len(set(config.report_exclude_ids)) != len(config.report_exclude_ids):
        raise ValueError("report_exclude_ids must not contain duplicates")
    unknown_report_excludes = set(config.report_exclude_ids) - {it["question_id"] for it in cases}
    if unknown_report_excludes:
        raise ValueError("report_exclude_ids include cases outside this sample: " + ", ".join(sorted(unknown_report_excludes)))
    # Reject an incompatible checkpoint before resolving/building any memory cache;
    # a cache miss can make provider calls and must not precede resume validation.
    rows: list[dict[str, Any]] = []
    prior_conversation_ledger: list[dict[str, Any]] = []
    if config.resume:
        if config.checkpoint_path is None or not config.checkpoint_path.is_file():
            raise ValueError("LoCoMo resume requires an existing --output checkpoint")
        checkpoint = json.loads(config.checkpoint_path.read_text())
        protocol = checkpoint.get("protocol", {})
        expected_hash = _locomo_prompt_hash(config.semantic, loader)
        expected = {
            "dataset_sha256": dataset_sha256(dataset), "prompt_hash": expected_hash,
            "planned_case_ids_sha256": planned_ids_sha, "locomo_categories": list(config.categories),
            "conversations_filter": list(config.conversations_filter), "case_ids_filter": list(config.case_ids),
            "ingest_policy": config.ingest_policy_label, "model": model, "judge_model": judge_model,
            "memory_cache_key_inputs": memory_cache_key_inputs(model, config.semantic),
            "memory_cache_policy": config.memory_cache, "f1_stemmer": config.f1_stemmer,
            "seed": config.seed, "cases_per_category": config.cases_per_category,
            "price_card": dataclasses.asdict(price_card), "judge_price_card": dataclasses.asdict(judge_price_card),
        }
        mismatched = [key for key, value in expected.items()
            if key not in ("f1_stemmer", "price_card", "judge_price_card") and protocol.get(key) != value]
        recorded_stemmer = protocol.get("f1_stemmer_config", protocol.get("f1_stemmer"))
        accepted_stemmers = {config.f1_stemmer, ThreadlineLoCoMoScorer(config.f1_stemmer).protocol_name}
        if recorded_stemmer not in accepted_stemmers:
            mismatched.append("f1_stemmer")
        for key, value in (("price_card", dataclasses.asdict(price_card)),
                           ("judge_price_card", dataclasses.asdict(judge_price_card))):
            if key in protocol and protocol[key] != value:
                mismatched.append(key)
        if mismatched:
            raise ValueError("LoCoMo checkpoint is incompatible with: " + ", ".join(mismatched))
        rows = list(checkpoint.get("rows", []))
        prior_conversation_ledger = list(checkpoint.get("conversations", []))
        planned_ids = {str(it["question_id"]) for it in cases}
        if any(str(row.get("case")) not in planned_ids for row in rows):
            raise ValueError("LoCoMo checkpoint contains cases outside the planned sample")
        if len({str(row.get("case")) for row in rows}) != len(rows):
            raise ValueError("LoCoMo checkpoint contains duplicate case IDs")
    conversations = {it["locomo"]["sample_id"]: it for it in cases}
    cache = ThreadlineConversationCache(config.memory_cache_dir, policy=config.memory_cache)
    cache_rows: dict[str, ThreadlineCachedConversation] = {}
    if config.workers < 1 or config.semantic.max_inflight < 1:
        raise ValueError("workers and max_inflight must be positive")
    if not config.resume:
        ingestion_preflight = estimate_locomo(
            items, cases_per_category=config.cases_per_category, seed=config.seed,
            categories=config.categories, role_map=config.role_map, image_render=config.image_render,
            question_date=config.question_date, date_format=config.date_format,
            price_card=price_card, judge_price_card=judge_price_card,
            memory_cache_dir=config.memory_cache_dir if config.memory_cache == "reuse" else None, model=model,
            conversations_filter=config.conversations_filter, case_ids=config.case_ids,
            semantic_config=config.semantic,
        )
        if float(ingestion_preflight["cost_breakdown_usd_estimate"]["ingestion_high"]) > config.total_cap_usd:
            raise ValueError("estimated cache ingestion alone exceeds --cap-usd; increase the cap or warm the conversation cache first")
    request_semaphore = threading.BoundedSemaphore(config.semantic.max_inflight)
    op = _LimitedProvider(provider, config.semantic.max_inflight, request_semaphore)
    judge_provider = judge_provider or provider
    judge = _LimitedProvider(judge_provider, config.semantic.max_inflight, request_semaphore)
    cache_items = sorted(conversations.items())
    if config.resume:
        ledger_by_id = {str(entry.get("sample_id")): entry for entry in prior_conversation_ledger}
        for sample_id, item in cache_items:
            if sample_id not in ledger_by_id:
                raise ValueError(f"LoCoMo checkpoint lacks the conversation cache ledger for {sample_id}")
            cached = cache.open_existing(sample_id=sample_id, item=item, model=model, config=config.semantic)
            if ledger_by_id[sample_id].get("memory_db_sha256") != cached.manifest.get("memory_db_sha256"):
                raise ValueError(f"memory for {sample_id} changed since the checkpoint; answers would mix two memories — start a new --output")
            cache_rows[sample_id] = cached
    elif cache_items:
        with ThreadPoolExecutor(max_workers=min(config.workers, len(cache_items))) as executor:
            futures = {executor.submit(cache.resolve, sample_id=sample_id, item=item, provider=op, model=model,
                config=config.semantic, price_card=price_card): sample_id for sample_id, item in cache_items}
            for future in as_completed(futures):
                cache_rows[futures[future]] = future.result()
    scorer = ThreadlineLoCoMoScorer(config.f1_stemmer)
    completed_ids = {str(row["case"]) for row in rows}
    previous_incurred = {str(entry.get("sample_id")): float(entry.get("incurred_this_run_usd", 0)) for entry in prior_conversation_ledger}
    previous_cache_hit = {str(entry.get("sample_id")): bool(entry.get("cache_hit")) for entry in prior_conversation_ledger}
    conversation_costs = {
        sample_id: previous_incurred[sample_id] if sample_id in previous_incurred
        else (0.0 if entry.cache_hit else float(entry.manifest["ingestion_cost_usd_at_build"]))
        for sample_id, entry in cache_rows.items()
    }
    spent = sum(conversation_costs.values()) + sum(float(row.get("reported_cost_usd", 0)) for row in rows)
    per_conversation_qa: dict[str, list[dict[str, Any]]] = {key: [] for key in conversations}
    for row in rows:
        sid = str(row.get("conversation_id", ""))
        if sid in per_conversation_qa:
            per_conversation_qa[sid].append(row)
    def write_partial() -> None:
        if config.checkpoint_path is None:
            return
        partial = {"protocol": {"benchmark": "LoCoMo", "dataset_sha256": dataset_sha256(dataset), "prompt_hash": _locomo_prompt_hash(config.semantic, loader), "ingest_policy": config.ingest_policy_label,
            "model": model, "judge_model": judge_model, "memory_cache_key_inputs": memory_cache_key_inputs(model, config.semantic),
            "memory_cache_policy": config.memory_cache, "f1_stemmer": config.f1_stemmer, "seed": config.seed,
            "report_exclude_case_ids": list(config.report_exclude_ids),
            "ingest_workers": config.semantic.ingest_workers,
            "ingest_schedule": _resolved_ingest_schedule(config.semantic),
            "ingest_fanout": config.semantic.threadline_ingest_fanout,
            "extract_cache_mode": config.semantic.threadline_extract_cache_mode,
            "cases_per_category": config.cases_per_category, "price_card": dataclasses.asdict(price_card),
            "judge_price_card": dataclasses.asdict(judge_price_card),
            "planned_case_ids_sha256": planned_ids_sha, "locomo_categories": list(config.categories),
            "conversations_filter": list(config.conversations_filter), "case_ids_filter": list(config.case_ids)}, "rows": rows,
            "conversations": [{**value.manifest, "sample_id": value.sample_id, "incurred_this_run_usd": previous_incurred.get(value.sample_id, 0.0 if value.cache_hit else float(value.manifest["ingestion_cost_usd_at_build"]))} for value in cache_rows.values()]}
        config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temp = config.checkpoint_path.with_suffix(config.checkpoint_path.suffix + ".tmp")
        temp.write_text(json.dumps(partial, indent=2))
        temp.replace(config.checkpoint_path)

    pending = [(index, item) for index, item in enumerate(cases) if str(item["question_id"]) not in completed_ids]
    stopped_at_cap = False
    mean_cost = (sum(float(row["reported_cost_usd"]) for row in rows) / len(rows)) if rows else None
    cursor = 0
    while cursor < len(pending):
        batch = pending[cursor:cursor + config.workers]
        projected_per_case = mean_cost or (sum(_estimate_case_cost(item, price_card, judge_price_card) for _, item in batch) / max(1, len(batch)))
        if spent + 1.5 * projected_per_case * len(batch) > config.total_cap_usd:
            stopped_at_cap = True
            break
        futures = {}
        with ThreadPoolExecutor(max_workers=min(config.workers, len(batch))) as executor:
            for index, item in batch:
                sid = str(item["locomo"]["sample_id"])
                future = executor.submit(_answer_locomo_item, cache, op, judge, model, judge_model, item,
                    config.semantic, price_card, judge_price_card, index, cache_rows[sid], scorer)
                futures[future] = (index, item)
            errors: list[BaseException] = []
            for future in as_completed(futures):
                index, item = futures[future]
                try:
                    row, row_cost = future.result()
                except BaseException as exc:
                    errors.append(exc)
                    continue
                rows.append(row)
                rows.sort(key=lambda value: value["case"])
                per_conversation_qa[str(item["locomo"]["sample_id"])].append(row)
                spent += row_cost
                write_partial()
            if errors:
                raise errors[0]
        cursor += len(batch)
        if spent >= config.total_cap_usd:
            stopped_at_cap = cursor < len(pending)
            break

    def accuracy(selected: list[dict[str, Any]], arm: str) -> float | None:
        return sum(_is_pass(row, arm) for row in selected) / len(selected) if selected else None
    cats: dict[str, Any] = {}
    for category, name in LOCOMO_CATEGORY_NAMES.items():
        selected = [r for r in rows if r["locomo_category"] == category]
        if not selected:
            continue
        nonnull = [r for r in selected if r["f1_semantic"] is not None]
        cats[f"locomo-{name}"] = {
            "cases": len(selected), "baseline_accuracy": accuracy(selected, "baseline"), "semantic_accuracy": accuracy(selected, "semantic_context"),
            "baseline_passed": sum(_is_pass(r, "baseline") for r in selected), "semantic_passed": sum(_is_pass(r, "semantic_context") for r in selected),
            "delta_cases": sum(_is_pass(r, "semantic_context") for r in selected) - sum(_is_pass(r, "baseline") for r in selected),
            "baseline_f1_mean": sum(r["f1_baseline"] for r in nonnull) / len(nonnull) if nonnull else None,
            "semantic_f1_mean": sum(r["f1_semantic"] for r in nonnull) / len(nonnull) if nonnull else None,
            "fallback_retry_fired": sum(r["fallback_retry_fired"] for r in selected), "snippet_fallback_fired": sum(r["snippet_fallback_fired"] for r in selected),
            "verify_round2_fired": sum(bool(r.get("verify", {}).get("round2_fired")) for r in selected), "catalog_escalated": sum(r.get("catalog", {}).get("tier") == "escalated" for r in selected),
        }
    headline = [r for r in rows if r["locomo_category"] != 5]
    baseline_accuracy, semantic_accuracy = accuracy(headline, "baseline"), accuracy(headline, "semantic_context")
    all_base, all_sem = accuracy(rows, "baseline"), accuracy(rows, "semantic_context")
    base_f1_rows = [r for r in headline if r["f1_baseline"] is not None]
    semantic_f1_rows = [r for r in headline if r["f1_semantic"] is not None]
    adv = [r for r in rows if r["locomo_category"] == 5]
    conv_manifest = []
    by_conv = {}
    for sid, entry in sorted(cache_rows.items()):
        qrows = per_conversation_qa[sid]
        m = entry.manifest
        incurred = previous_incurred.get(sid, 0.0 if entry.cache_hit else float(m["ingestion_cost_usd_at_build"]))
        conv_manifest.append({**m, "cache_hit": previous_cache_hit.get(sid, entry.cache_hit),
            "incurred_this_run_usd": incurred, "interrupted_builds": []})
        b = [r["baseline"]["input_tokens"] or 0 for r in qrows]
        t = [sum((r.get("fact_selection", {}).get("input_tokens", 0) or 0, r.get("semantic_context", {}).get("input_tokens", 0) or 0)) for r in qrows]
        bcost = (sum(_cost(price_card, [Usage(r["baseline"]["input_tokens"], r["baseline"]["output_tokens"])]) for r in qrows) / len(qrows)) if qrows else None
        tcost = (sum(_cost(price_card, [Usage(r["fact_selection"].get("input_tokens"), r["fact_selection"].get("output_tokens")),
            Usage(r["semantic_context"].get("input_tokens"), r["semantic_context"].get("output_tokens")),
            Usage(r["semantic_context"].get("retry_input_tokens") or 0, r["semantic_context"].get("retry_output_tokens") or 0)]) for r in qrows) / len(qrows)) if qrows else None
        qa_total = sum(it["locomo"]["sample_id"] == sid for it in items)
        break_even = math.ceil(float(m["ingestion_cost_usd_at_build"]) / (bcost - tcost)) if bcost is not None and tcost is not None and bcost > tcost else None
        by_conv[sid] = {"questions_answered": len(qrows), "qa_total": qa_total, "baseline_accuracy": accuracy(qrows, "baseline"), "semantic_accuracy": accuracy(qrows, "semantic_context"),
            "stored_facts": m["stored_facts"], "sessions": m["sessions"], "chunks": m["chunks"],
            "cache_hit": previous_cache_hit.get(sid, entry.cache_hit),
            "ingestion_cost_usd_attributed": m["ingestion_cost_usd_at_build"], "ingestion_cost_usd_incurred_this_run": incurred,
            "baseline_answer_usd_per_q": bcost, "threadline_answer_time_usd_per_q": tcost,
            "amortized_cost_per_question_full_conversation": float(m["ingestion_cost_usd_at_build"]) / qa_total + tcost if qa_total and tcost is not None else None,
            "amortized_cost_per_question_this_run": float(m["ingestion_cost_usd_at_build"]) / len(qrows) + tcost if qrows and tcost is not None else None,
            "break_even_questions": break_even, "break_even_within_conversation": bool(break_even is not None and break_even <= qa_total)}
    prompt_hash = _locomo_prompt_hash(config.semantic, loader)
    protocol = {
        "benchmark": "LoCoMo", "dataset": str(dataset), "dataset_sha256": dataset_sha256(dataset), "model": model, "judge_model": judge_model,
        "selection": LOCOMO_SELECTION, "prompt_hash": prompt_hash, **loader.as_protocol(),
        "locomo_category_names": LOCOMO_CATEGORY_NAMES, "headline_excludes": list(LOCOMO_HEADLINE_EXCLUDES), "adversarial_gold": ADVERSARIAL_GOLD,
        "f1_stemmer": scorer.protocol_name, "memory_cache_dir": str(config.memory_cache_dir), "memory_cache_policy": config.memory_cache,
        "f1_stemmer_config": config.f1_stemmer,
        "price_card": dataclasses.asdict(price_card), "judge_price_card": dataclasses.asdict(judge_price_card),
        "memory_cache_key_inputs": memory_cache_key_inputs(model, config.semantic), "conversations_filter": list(config.conversations_filter),
        "case_ids_filter": list(config.case_ids), "locomo_categories": list(config.categories), "seed": config.seed,
        "cases_per_category": config.cases_per_category,
        "report_exclude_case_ids": list(config.report_exclude_ids),
        "planned_case_ids_sha256": planned_ids_sha, "planned_cases": len(cases), "cases": len(rows),
        "ingest_policy": config.ingest_policy_label,
        "retrieval": config.semantic.retrieval, "session_ranker": config.semantic.session_ranker,
        "preference_trigger": config.semantic.preference_trigger, "baseline_question_date": config.semantic.baseline_question_date,
        "abstain_detector": config.semantic.abstain_detector, "answer_selector_hints": config.semantic.answer_selector_hints,
        "answer_prompt": config.semantic.answer_prompt, "abstain_retry": config.semantic.abstain_retry,
        "answer_inference": config.semantic.answer_inference, "entity_gather": config.semantic.entity_gather,
        "use_prefilter": config.semantic.use_prefilter, "use_snippet_fallback": config.semantic.use_snippet_fallback,
        "session_cue": config.semantic.session_cue, "cue_expansion": config.semantic.cue_expansion,
        "cue_weight": config.semantic.cue_weight, "retrieval_control": config.semantic.retrieval_control,
        "catalog_depth": config.semantic.catalog_depth, "version_policy": config.semantic.version_policy,
        "workers": config.workers, "ingest_workers": config.semantic.ingest_workers,
        "ingest_schedule": _resolved_ingest_schedule(config.semantic),
        "ingest_fanout": config.semantic.threadline_ingest_fanout,
        "extract_cache_mode": config.semantic.threadline_extract_cache_mode,
        "disclosure": "One-time per-conversation ingestion is attributed per conversation. The judge is PASS/FAIL and stricter than Mem0's J. F1 is the official LoCoMo port. Adversarial cases are excluded from the headline. QUESTION_DATE follows the configured loader policy. Accuracy is judge evidence, not model-quality ground truth.",
    }
    base_tokens = sum(r["baseline"]["input_tokens"] or 0 for r in rows)
    answer_tokens = sum(r["semantic_context"]["input_tokens"] or 0 for r in rows)
    selection_tokens = sum(r["fact_selection"]["input_tokens"] or 0 for r in rows)
    ingest_in = sum(c["ingestion_usage"]["input_tokens"] for c in conv_manifest)
    ingest_out = sum(c["ingestion_usage"]["output_tokens"] for c in conv_manifest)
    base_usd = sum((r["baseline"]["input_tokens"] or 0) * price_card.input_per_million_usd + (r["baseline"]["output_tokens"] or 0) * price_card.output_per_million_usd for r in rows) / 1e6
    thread_usd = sum(((r["fact_selection"]["input_tokens"] or 0) + (r["semantic_context"]["input_tokens"] or 0)) * price_card.input_per_million_usd + ((r["fact_selection"]["output_tokens"] or 0) + (r["semantic_context"]["output_tokens"] or 0)) * price_card.output_per_million_usd for r in rows) / 1e6
    judge_usd = sum((r["reported_cost_usd"] or 0) for r in rows) - sum(((r["baseline"]["input_tokens"] or 0) + (r["fact_selection"]["input_tokens"] or 0) + (r["semantic_context"]["input_tokens"] or 0)) * price_card.input_per_million_usd + ((r["baseline"]["output_tokens"] or 0) + (r["fact_selection"]["output_tokens"] or 0) + (r["semantic_context"]["output_tokens"] or 0)) * price_card.output_per_million_usd for r in rows) / 1e6
    ingestion_attributed = sum(float(c["ingestion_cost_usd_at_build"]) for c in conv_manifest)
    ingestion_incurred = sum(float(c["incurred_this_run_usd"]) for c in conv_manifest)
    delta = (semantic_accuracy - baseline_accuracy) * 100 if semantic_accuracy is not None and baseline_accuracy is not None else None
    drops = [int(v["baseline_passed"]) - int(v["semantic_passed"]) for v in cats.values()]
    max_drop = max(drops, default=0)
    gate_kind = "full" if config.cases_per_category == 0 else "quick"
    within_two = delta is not None and delta >= -2.0
    category_drop_ok = max_drop <= 1
    summary = {
        "status": "complete" if len(rows) == len(cases) else "stopped_at_cap", "planned_cases": len(cases), "completed_cases": len(rows),
        "headline": {"scope": "non-adversarial", "cases": len(headline), "baseline_accuracy": baseline_accuracy, "semantic_accuracy": semantic_accuracy, "delta_pts": delta},
        "all_categories": {"cases": len(rows), "baseline_accuracy": all_base, "semantic_accuracy": all_sem, "delta_pts": (all_sem - all_base) * 100 if all_base is not None and all_sem is not None else None},
        "by_category": cats,
        "f1": {"stemmer": scorer.protocol_name, "headline_baseline_mean": sum(r["f1_baseline"] for r in base_f1_rows) / len(base_f1_rows) if base_f1_rows else None,
               "headline_semantic_mean": sum(r["f1_semantic"] for r in semantic_f1_rows) / len(semantic_f1_rows) if semantic_f1_rows else None,
               "by_category": {key: {"baseline_mean": value["baseline_f1_mean"], "semantic_mean": value["semantic_f1_mean"]} for key, value in cats.items()}},
        "adversarial": {"cases": len(adv), "gold_kinds": {kind: sum(r["gold_kind"] == kind for r in adv) for kind in ("abstain", "explicit")},
            "baseline_judge_accuracy": accuracy(adv, "baseline"), "semantic_judge_accuracy": accuracy(adv, "semantic_context"),
            "baseline_official_match": sum(bool(r.get("official_adversarial_match_baseline")) for r in adv) / len(adv) if adv else None,
            "semantic_official_match": sum(bool(r.get("official_adversarial_match_semantic")) for r in adv) / len(adv) if adv else None,
            "semantic_trap_hits": sum(bool(r.get("trap_hit_semantic")) for r in adv), "baseline_trap_hits": sum(bool(r.get("trap_hit_baseline")) for r in adv),
            "abstain_retry_fired": sum(bool(r["fallback_retry_fired"]) for r in adv),
            "abstain_retry_flipped_to_fail": sum(bool(r["semantic_context"].get("initial_passed")) and not _is_pass(r, "semantic_context") for r in adv)},
        "by_conversation": by_conv,
        "cost": {"ingestion_usd_attributed": ingestion_attributed, "ingestion_usd_incurred_this_run": ingestion_incurred,
            "answer_time_usd_baseline": base_usd, "answer_time_usd_threadline": thread_usd, "judge_usd": judge_usd,
            "total_incurred_usd": spent, "amortized_cost_per_question_full_conversation_mean": sum(v["amortized_cost_per_question_full_conversation"] or 0 for v in by_conv.values()) / len(by_conv) if by_conv else None,
            "break_even_questions_per_conversation_mean": sum(v["break_even_questions"] for v in by_conv.values() if v["break_even_questions"] is not None) / max(1, sum(v["break_even_questions"] is not None for v in by_conv.values()))},
        "tokens": {"baseline_input": base_tokens, "semantic_answer_input": answer_tokens, "selection_input": selection_tokens, "ingestion_input": ingest_in,
            "ingestion_output": ingest_out, "answer_time_total_reduction_pct": (1 - (answer_tokens + selection_tokens) / base_tokens) * 100 if base_tokens else None},
        "gate": {"kind": gate_kind, "headline_delta_pts": delta,
            "within_2pts": within_two, "max_category_drop_cases": max_drop,
            "category_drop_ok": category_drop_ok, "pass": category_drop_ok if gate_kind == "quick" else within_two},
        "reported_cost_usd": spent,
    }
    if config.report_exclude_ids:
        excluded = set(config.report_exclude_ids)
        fresh = [row for row in headline if row["case"] not in excluded]
        fresh_baseline = accuracy(fresh, "baseline")
        fresh_semantic = accuracy(fresh, "semantic_context")
        summary["headline_excluding"] = {
            "excluded_case_ids": sorted(excluded), "cases": len(fresh),
            "baseline_accuracy": fresh_baseline, "semantic_accuracy": fresh_semantic,
            "delta_pts": (fresh_semantic - fresh_baseline) * 100
                if fresh_semantic is not None and fresh_baseline is not None else None,
        }
    final_report = {"protocol": protocol, "summary": summary, "rows": rows, "conversations": conv_manifest}
    if config.checkpoint_path is not None:
        config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        config.checkpoint_path.write_text(json.dumps(final_report, indent=2))
    return final_report


def _locomo_prompt_hash(config: SemanticSmokeConfig, loader: ThreadlineLoCoMoLoader) -> str:
    from threadline.semantic_eval import _prompt_hash
    base = _prompt_hash(config.answer_prompt, config.preference_trigger, config.baseline_question_date,
        config.abstain_detector, config.answer_selector_hints, session_cue=config.session_cue,
        cue_expansion=config.cue_expansion, cue_weight=config.cue_weight,
        retrieval_control=config.retrieval_control, catalog_depth=config.catalog_depth,
        version_policy=config.version_policy, answer_inference=config.answer_inference,
        entity_gather=config.entity_gather)
    value = (f"{base}\nlocomo_loader:v1\nlocomo_role_map:{loader.role_map}\nlocomo_image_render:{loader.image_render}"
        f"\nlocomo_question_date:{loader.question_date}\nlocomo_date_format:{loader.date_format}\nlocomo_adversarial_gold:{ADVERSARIAL_GOLD}")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
