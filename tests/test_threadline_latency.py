"""Offline latency, ingestion-schedule, and extraction-cache regressions."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import time
import contextlib
import io
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from threadline.extraction_cache import ThreadlineExtractCache
from threadline.memory import FactDraft, SemanticMemory
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.runtime import Runtime
from threadline.semantic_eval import (
    SemanticSmokeConfig, _build_case_memory, _process_case, _resolved_ingest_schedule,
    _semantic_report, _write_checkpoint, _resume_rows,
)
from threadline.store import ThreadlineFactStore


class LatencyProvider:
    def __init__(self, *, baseline_sleep: float = 0.0, extraction_sleep: float = 0.0):
        self.baseline_sleep = baseline_sleep
        self.extraction_sleep = extraction_sleep
        self.calls = 0
        self.extract_calls = 0
        self.extract_inputs: list[str] = []
        self._lock = threading.Lock()

    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        with self._lock:
            self.calls += 1
        if "Extract durable facts" in system:
            time.sleep(self.extraction_sleep)
            with self._lock:
                self.extract_calls += 1
                self.extract_inputs.append(user)
            session = re.search(r"SESSION\s+(s\d+)", user)
            markers = re.findall(r"FACT:([a-zA-Z0-9_]+)", user)
            sid = session.group(1) if session else "s0"
            value = markers[-1] if markers else f"{sid}_fact"
            return ProviderResult(
                text=json.dumps([["user", value, value, "user", "assert", 0, value, None, None, "user_state"]]),
                usage=Usage(100, 10),
            )
        if "Select the smallest set" in system:
            return ProviderResult(text='{"ids":[1],"premise":"supported","missing":[]}', usage=Usage(20, 2))
        if "JUDGE" in system:
            return ProviderResult(text="PASS", usage=Usage(5, 1))
        if self.baseline_sleep and "semantic-memory evidence" not in system:
            time.sleep(self.baseline_sleep)
            return ProviderResult(text="Baseline answer", usage=Usage(30, 3))
        return ProviderResult(text="Answer from the supported fact", usage=Usage(15, 2))


def _item(session_count: int = 1, *, long_s3: bool = False):
    ids = [f"s{index}" for index in range(1, session_count + 1)]
    sessions = []
    for sid in ids:
        if long_s3 and sid == "s3":
            sessions.append([
                {"role": "user", "content": "FACT:s3_turn0 " + "a" * 2100},
                {"role": "user", "content": "FACT:s3_turn1 " + "b" * 2100},
            ])
        else:
            sessions.append([{"role": "user", "content": f"FACT:{sid}_fact source text"}])
    return {
        "question_id": "latency-q", "question": "What is the saved fact?", "answer": "a saved fact",
        "question_type": "single-session-user", "haystack_session_ids": ids,
        "haystack_dates": [f"2024-01-{index:02d}" for index in range(1, session_count + 1)],
        "haystack_sessions": sessions,
    }


class ThreadlineLatencyTests(unittest.TestCase):
    def _build(self, provider, config, item):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            memory, usages, metadata = _build_case_memory(provider, "fake", item, config, runtime)
            facts = runtime.memory_facts("case", include_superseded=True)
            return [(fact["id"], fact["predicate"], fact["value"]) for fact in facts], usages, metadata

    def test_schedule_resolution_matches_legacy_ingest_workers(self):
        self.assertEqual(_resolved_ingest_schedule(SemanticSmokeConfig(ingest_workers=1)), "threadline-serial-digest-v1")
        self.assertEqual(_resolved_ingest_schedule(SemanticSmokeConfig(ingest_workers=4)), "threadline-parallel-v1")
        protocol = _semantic_report(
            dataset=Path("fixture.json"), model="m", judge_model="j",
            config=SemanticSmokeConfig(ingest_workers=4),
            price_card=PriceCard("m", .1, .5, "today"),
            judge_price_card=PriceCard("j", 1, 2, "today"), rows=[], planned_cases=0, status="complete",
        )["protocol"]
        self.assertEqual(protocol["ingest_schedule"], "threadline-parallel-v1")

    def test_parallel_session_and_chunk_fanout_have_same_ledger_and_usage(self):
        item = _item(3, long_s3=True)
        base = SemanticSmokeConfig(ingest_workers=2, threadline_ingest_schedule="threadline-parallel-v1")
        session_provider = LatencyProvider(extraction_sleep=.04)
        chunk_provider = LatencyProvider(extraction_sleep=.04)
        started = time.perf_counter()
        session_facts, session_usage, _ = self._build(session_provider, base, item)
        session_elapsed = time.perf_counter() - started
        started = time.perf_counter()
        chunk_facts, chunk_usage, _ = self._build(chunk_provider, replace(base, threadline_ingest_fanout="chunk"), item)
        chunk_elapsed = time.perf_counter() - started
        self.assertEqual(session_facts, chunk_facts)
        self.assertEqual(session_usage, chunk_usage)
        self.assertEqual(chunk_provider.extract_calls, 4)
        self.assertLess(chunk_elapsed, session_elapsed)

    def test_wave_digest_has_snapshot_plus_own_prior_drafts_and_main_thread_writes(self):
        item = _item(4, long_s3=True)
        provider = LatencyProvider()
        main_thread = threading.get_ident()
        remember = SemanticMemory.remember
        set_watermark = Runtime.set_watermark

        def checked_remember(memory, *args, **kwargs):
            self.assertEqual(threading.get_ident(), main_thread)
            return remember(memory, *args, **kwargs)

        def checked_watermark(runtime, *args, **kwargs):
            self.assertEqual(threading.get_ident(), main_thread)
            return set_watermark(runtime, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory); runtime.create_session("case")
            memory = SemanticMemory(runtime)
            config = SemanticSmokeConfig(ingest_workers=2, threadline_ingest_schedule="threadline-wave-digest-v1")
            with patch.object(SemanticMemory, "remember", checked_remember), patch.object(Runtime, "set_watermark", checked_watermark):
                ThreadlineFactStore(memory).ingest_sessions(
                    provider, "fake", [(i, sid, item["haystack_dates"][i-1], turns)
                                        for i, (sid, turns) in enumerate(zip(item["haystack_session_ids"], item["haystack_sessions"]), 1)], config,
                )
        s3_prompts = [text for text in provider.extract_inputs if "SESSION s3" in text]
        self.assertEqual(len(s3_prompts), 2)
        self.assertIn("s1_fact", s3_prompts[0]); self.assertIn("s2_fact", s3_prompts[0])
        self.assertNotIn("s4_fact", s3_prompts[0])
        self.assertIn("s3_turn0", s3_prompts[1])
        self.assertNotIn("s4_fact", s3_prompts[1])

    def test_extraction_cache_record_reuse_changed_digest_and_off(self):
        class Extractor:
            def __init__(self): self.calls = 0
            def extract(self, text):
                self.calls += 1
                return [FactDraft("user", "detail", text)], Usage(17, 4)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache"
            recorder = Extractor()
            record = ThreadlineExtractCache(recorder, "fake-model", path, "record")
            drafts1, usage1 = record.extract("same digest")
            self.assertEqual(recorder.calls, 1)
            reuser = ThreadlineExtractCache(recorder, "fake-model", path, "reuse")
            drafts2, usage2 = reuser.extract("same digest")
            self.assertEqual((drafts1, usage1), (drafts2, usage2))
            self.assertEqual(reuser.cache_hits, 1)
            self.assertEqual((reuser.cached_input_tokens, reuser.cached_output_tokens), (17, 4))
            reuser.extract("changed digest")
            self.assertEqual(recorder.calls, 2)
            off_path = Path(directory) / "untouched"
            ThreadlineExtractCache(recorder, "fake-model", off_path, "off").extract("off")
            self.assertFalse(off_path.exists())

    def test_stage_timings_are_reported_and_answer_latency_excludes_ingestion(self):
        provider = LatencyProvider(baseline_sleep=.08)
        item = _item(1)
        config = SemanticSmokeConfig(retrieval="model", abstain_retry=False,
                                    threadline_ingest_schedule="threadline-parallel-v1")

        def ingest_fn(provider, model, item, config):
            time.sleep(.05)
            answer = provider.complete(model=model, system="semantic-memory evidence", user="question")
            return answer, [], [], 1, {"_threadline_latency_ms": {"ingest": 50, "answer": 0}}, [1], "context"

        row, _ = _process_case(
            provider, provider, "fake", "fake", item, config,
            PriceCard("fake", .1, .5, "today"), PriceCard("fake", 1, 2, "today"), 0,
            ingest_fn=ingest_fn,
        )
        expected = {"baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer", "retry"}
        self.assertEqual(set(row["latency_breakdown_ms"]), expected)
        self.assertTrue(all(value >= 0 for value in row["latency_breakdown_ms"].values()))
        self.assertLessEqual(sum(row["latency_breakdown_ms"][key] for key in expected - {"retry"}), row["latency_ms"] + 50)
        self.assertEqual(row["answer_latency_ms"], 0)
        self.assertGreater(row["baseline_call_ms"], 0)

    def test_baseline_overlap_preserves_answers_and_shortens_critical_path(self):
        provider = LatencyProvider(baseline_sleep=.2)
        item = _item(1)
        config = SemanticSmokeConfig(retrieval="model", abstain_retry=False,
                                    threadline_ingest_schedule="threadline-parallel-v1")

        def ingest_fn(provider, model, item, config):
            time.sleep(.2)
            answer = provider.complete(model=model, system="semantic-memory evidence", user="question")
            return answer, [], [], 1, {"_threadline_latency_ms": {"ingest": 200}}, [1], "context"

        args = (provider, provider, "fake", "fake", item, config,
                PriceCard("fake", .1, .5, "today"), PriceCard("fake", 1, 2, "today"), 0)
        overlapped, _ = _process_case(*args, ingest_fn=ingest_fn, overlap_baseline=True)
        serial, _ = _process_case(*args, ingest_fn=ingest_fn, overlap_baseline=False)
        timing = {"latency_ms", "baseline_call_ms", "answer_latency_ms", "latency_breakdown_ms"}
        self.assertEqual({k: v for k, v in overlapped.items() if k not in timing},
                         {k: v for k, v in serial.items() if k not in timing})
        self.assertLess(overlapped["latency_ms"], serial["latency_ms"] - 100)

    def test_resume_rejects_schedule_fanout_and_cache_mode_mismatch(self):
        item = _item(1)
        provider = LatencyProvider()
        config = SemanticSmokeConfig(retrieval="model", abstain_retry=False,
                                    threadline_ingest_schedule="threadline-parallel-v1")
        def ingest_fn(provider, model, item, config):
            answer = provider.complete(model=model, system="semantic-memory evidence", user="question")
            return answer, [], [], 0, {}, [], "ctx"
        row, _ = _process_case(provider, provider, "fake", "fake", item, config,
            PriceCard("fake", .1, .5, "today"), PriceCard("fake", 1, 2, "today"), 0, ingest_fn=ingest_fn)
        report = _semantic_report(dataset=Path("data.json"), model="fake", judge_model="fake-judge", config=config,
            price_card=PriceCard("fake", .1, .5, "today"), judge_price_card=PriceCard("fake-judge", 1, 2, "today"),
            rows=[row], planned_cases=1, status="running")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"; _write_checkpoint(path, report)
            common = dict(path=path, dataset=Path("data.json"), model="fake", judge_model="fake-judge",
                price_card=PriceCard("fake", .1, .5, "today"), judge_price_card=PriceCard("fake-judge", 1, 2, "today"),
                planned_cases=1, operator_provider="unspecified", judge_provider="same-as-operator")
            _resume_rows(config=config, **common)
            with self.assertRaisesRegex(ValueError, "ingest_schedule"):
                _resume_rows(config=replace(config, threadline_ingest_schedule="threadline-serial-digest-v1", ingest_workers=1), **common)
            with self.assertRaisesRegex(ValueError, "ingest_fanout"):
                _resume_rows(config=replace(config, threadline_ingest_schedule="threadline-parallel-v1", ingest_workers=4, threadline_ingest_fanout="chunk"), **common)
            with self.assertRaisesRegex(ValueError, "extract_cache_mode"):
                _resume_rows(config=replace(config, threadline_extract_cache=Path(directory) / "cache", threadline_extract_cache_mode="reuse"), **common)

            legacy = json.loads(path.read_text())
            for key in ("ingest_schedule", "ingest_fanout", "extract_cache_mode"):
                legacy["protocol"].pop(key)
            legacy["protocol"]["ingest_workers"] = 1
            path.write_text(json.dumps(legacy))
            _resume_rows(config=replace(config, threadline_ingest_schedule="threadline-serial-digest-v1"), **common)

    def test_cli_rejects_chunk_fanout_for_digest_schedule_before_provider_setup(self):
        from threadline import cli
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            argv = [
                "threadline", "longmemeval-semantic-holdout", "--dataset", str(Path(directory) / "missing.json"),
                "--model", "model", "--judge-model", "judge", "--answer-input-per-million", ".1",
                "--answer-output-per-million", ".2", "--judge-input-per-million", "1",
                "--judge-output-per-million", "2", "--price-card-date", "today", "--cap-usd", "1",
                "--output", str(output), "--threadline-ingest-schedule", "threadline-wave-digest-v1",
                "--threadline-ingest-fanout", "chunk",
            ]
            stderr = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    cli.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("requires --threadline-ingest-schedule threadline-parallel-v1", stderr.getvalue())

    def test_extract_cache_reuse_through_case_builder_has_zero_extractions(self):
        item = _item(1)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            config = SemanticSmokeConfig(ingest_workers=1, threadline_extract_cache=cache_dir,
                                         threadline_extract_cache_mode="record")
            first_provider = LatencyProvider()
            first_facts, first_usages, _ = self._build(first_provider, config, item)
            second_provider = LatencyProvider()
            second_config = replace(config, threadline_extract_cache_mode="reuse")
            second_facts, second_usages, second_meta = self._build(second_provider, second_config, item)
            self.assertEqual(first_facts, second_facts)
            self.assertEqual(first_usages, second_usages)
            self.assertEqual(first_provider.extract_calls, 1)
            self.assertEqual(second_provider.extract_calls, 0)
            self.assertEqual(second_meta["_extract_cache"]["ingestion_cache_hits"], 1)


if __name__ == "__main__":
    unittest.main()
