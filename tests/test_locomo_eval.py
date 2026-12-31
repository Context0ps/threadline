import json
import hashlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from threadline.locomo_eval import ThreadlineLoCoMoRunConfig, _locomo_prompt_hash, estimate_locomo, memory_cache_key_inputs, read_report_exclude_ids, run_locomo_semantic_holdout
from threadline.longmemeval import SYSTEM
from threadline.locomo import ThreadlineLoCoMoLoader, locomo_dataset_audit
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig
from threadline.cues import THREADLINE_CUE_EXPANSION_SYSTEM


FIXTURE = Path(__file__).parent / "fixtures" / "locomo-mini.json"


class CountingFake:
    def __init__(self):
        self.calls = {"extract": 0, "select": 0, "answer": 0, "baseline": 0, "judge": 0}
        self.lock = threading.Lock()

    def complete(self, *, model, system, user):
        if system == FACT_EXTRACTION_SYSTEM:
            with self.lock: self.calls["extract"] += 1
            return ProviderResult('[{"subject":"ava","predicate":"pet","value":"Pepper","confidence":1,"source_role":"user","operation":"assert","entity":"Pepper"}]', Usage(1000, 500))
        if system == FACT_SELECTOR_SYSTEM:
            with self.lock: self.calls["select"] += 1
            return ProviderResult("[1]", Usage(2000, 50))
        if "strict benchmark grader" in system:
            with self.lock: self.calls["judge"] += 1
            return ProviderResult("PASS", Usage(100, 2))
        if system.startswith(SYSTEM):
            with self.lock: self.calls["baseline"] += 1
        else:
            with self.lock: self.calls["answer"] += 1
        return ProviderResult("Pepper", Usage(800, 10))


class CueCountingFake(CountingFake):
    def complete(self, *, model, system, user):
        if system == THREADLINE_CUE_EXPANSION_SYSTEM:
            with self.lock: self.calls.setdefault("cue", 0); self.calls["cue"] += 1
            return ProviderResult('{"cues":["pet","dog"]}', Usage(120, 30))
        return super().complete(model=model, system=system, user=user)


class FailSixthBaseline(CountingFake):
    def complete(self, *, model, system, user):
        if system.startswith(SYSTEM):
            self.calls["baseline"] += 1
            if self.calls["baseline"] == 6:
                raise RuntimeError("simulated stop")
            return ProviderResult("Pepper", Usage(5000, 10))
        # Avoid incrementing the baseline counter a second time.
        class _NeverBaseline(CountingFake):
            pass
        return super().complete(model=model, system=system, user=user)


class LoCoMoEvalTests(unittest.TestCase):
    def test_report_exclude_ids_reads_saved_rows_or_plain_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quick.json"
            report_path.write_text(json.dumps({"rows": [{"case": "conv-1:q1"}, {"case": "conv-2:q2"}]}))
            self.assertEqual(read_report_exclude_ids(report_path), ("conv-1:q1", "conv-2:q2"))
            report_path.write_text("conv-1:q1\nconv-2:q2\n")
            self.assertEqual(read_report_exclude_ids(report_path), ("conv-1:q1", "conv-2:q2"))

    def test_memory_cache_schedule_key_scope(self):
        from dataclasses import replace
        from threadline.locomo_eval import memory_cache_key
        base = SemanticSmokeConfig(retrieval="model", ingest_policy="eager", ingest_workers=1)
        serial = memory_cache_key_inputs("fake", base)
        parallel = memory_cache_key_inputs("fake", replace(base, ingest_workers=4))
        self.assertNotIn("ingest_schedule", serial)
        self.assertNotIn("ingest_schedule", parallel)
        conv_hash = "conversation-hash"
        parallel_config = replace(base, ingest_workers=4, threadline_ingest_schedule="threadline-parallel-v1")
        chunk_replay_config = replace(parallel_config, threadline_ingest_fanout="chunk",
            threadline_extract_cache=Path("extract-cache"), threadline_extract_cache_mode="reuse")
        self.assertEqual(memory_cache_key(conv_hash, "fake", parallel_config), memory_cache_key(conv_hash, "fake", chunk_replay_config))
        wave_config = replace(base, ingest_workers=4, threadline_ingest_schedule="threadline-wave-digest-v1")
        wave = memory_cache_key_inputs("fake", wave_config)
        self.assertEqual(wave["ingest_schedule"], "threadline-wave-digest-v1")
        self.assertNotEqual(memory_cache_key(conv_hash, "fake", parallel_config), memory_cache_key(conv_hash, "fake", wave_config))

    def test_parallel_chunk_fanout_builds_identical_locomo_cache_db(self):
        from dataclasses import replace
        hashes = []
        for fanout in ("session", "chunk"):
            with tempfile.TemporaryDirectory() as directory:
                config = ThreadlineLoCoMoRunConfig(
                    semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager", ingest_workers=2,
                        threadline_ingest_schedule="threadline-parallel-v1", threadline_ingest_fanout=fanout),
                    cases_per_category=0, workers=1, f1_stemmer="none", memory_cache_dir=Path(directory) / "cache",
                    total_cap_usd=20,
                )
                with patch("threadline.runtime.time.time", return_value=1_800_000_000.0):
                    report = run_locomo_semantic_holdout(CountingFake(), model="fake", judge_model="judge",
                        dataset=FIXTURE, config=config, price_card=PriceCard("fake", .05, .25, "today"),
                        judge_price_card=PriceCard("judge", 5, 25, "today"))
                hashes.append({entry["sample_id"]: entry["memory_db_sha256"] for entry in report["conversations"]})
        self.assertEqual(hashes[0], hashes[1])

    def test_report_exclusion_changes_only_secondary_headline(self):
        items = ThreadlineLoCoMoLoader().load(FIXTURE)
        excluded = next(item["question_id"] for item in items if item["locomo"]["category"] != 5)
        with tempfile.TemporaryDirectory() as directory:
            config = ThreadlineLoCoMoRunConfig(
                semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager"),
                cases_per_category=0, workers=1, f1_stemmer="none",
                memory_cache_dir=Path(directory) / "cache", total_cap_usd=20,
                report_exclude_ids=(excluded,),
            )
            report = run_locomo_semantic_holdout(CountingFake(), model="fake", judge_model="judge",
                dataset=FIXTURE, config=config, price_card=PriceCard("fake", .05, .25, "today"),
                judge_price_card=PriceCard("judge", 5, 25, "today"))
        self.assertEqual(report["summary"]["headline"]["cases"], 7)
        self.assertEqual(report["summary"]["headline_excluding"]["cases"], 6)
        self.assertEqual(report["protocol"]["report_exclude_case_ids"], [excluded])

    @unittest.skipUnless(Path(os.environ.get("THREADLINE_LOCOMO_DATASET", "benchmarks/locomo/locomo10.json")).is_file(),
        "registered LoCoMo source dataset is not available")
    def test_l200_seeded_sample_is_pinned_and_contains_quick40(self):
        from threadline.locomo import locomo_stratified_cases
        dataset = Path(os.environ.get("THREADLINE_LOCOMO_DATASET", "benchmarks/locomo/locomo10.json"))
        items = ThreadlineLoCoMoLoader().load(dataset)
        selected = [item for item in locomo_stratified_cases(items, 50, 20261006) if item["locomo"]["category"] in (1, 2, 3, 4)]
        quick40 = {item["question_id"] for item in locomo_stratified_cases(items, 10, 20261006) if item["locomo"]["category"] in (1, 2, 3, 4)}
        self.assertEqual(len(selected), 200)
        self.assertEqual(hashlib.sha256("\n".join(item["question_id"] for item in selected).encode()).hexdigest(),
            "e777629e30923ec7f2895e642d132952cfb18cfd78f63cd7cc7b817d157c5382")
        self.assertTrue(quick40.issubset({item["question_id"] for item in selected}))
        counts = {category: sum(item["locomo"]["category"] == category for item in selected) for category in (1, 2, 3, 4)}
        self.assertEqual(counts, {1: 50, 2: 50, 3: 50, 4: 50})

    def test_default_prompt_hash_is_pinned(self):
        self.assertEqual(_locomo_prompt_hash(SemanticSmokeConfig(retrieval="model"), ThreadlineLoCoMoLoader()), "b9479d4a383ad069")

    def test_estimate_is_seeded_and_provider_free(self):
        items = ThreadlineLoCoMoLoader().load(FIXTURE)
        first = estimate_locomo(items, cases_per_category=1, seed=20261006, price_card=PriceCard("fake", .1, .5, "today"), judge_price_card=PriceCard("judge", 10, 50, "today"))
        again = estimate_locomo(items, cases_per_category=1, seed=20261006)
        self.assertTrue(first["estimate"])
        self.assertEqual(first["planned_cases"], 5)
        self.assertEqual(first["planned_case_ids_sha256"], again["planned_case_ids_sha256"])
        self.assertEqual(first["prompt_hash"], "b9479d4a383ad069")
        other = estimate_locomo(items, cases_per_category=1, seed=20261007)
        self.assertNotEqual(first["planned_case_ids_sha256"], other["planned_case_ids_sha256"])

    def test_audit_counts_fixture_and_dangling_date(self):
        summary = locomo_dataset_audit(FIXTURE)["summary"]
        self.assertEqual((summary["conversations"], summary["sessions"], summary["turns"], summary["image_turns"], summary["qa"], summary["chunks"]), (2, 5, 13, 1, 9, 5))
        self.assertEqual(summary["dangling_date_keys"], 1)
        self.assertEqual(summary["by_category"], {1: 1, 2: 2, 3: 1, 4: 3, 5: 2})

    def test_memory_built_once_and_reused_with_isolated_question_answers(self):
        card = PriceCard("fake", 0.1, 0.5, "today")
        judge_card = PriceCard("judge", 10, 50, "today")
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            first = CountingFake()
            config = ThreadlineLoCoMoRunConfig(
                semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager", ingest_workers=2),
                cases_per_category=0, workers=3, f1_stemmer="none", memory_cache_dir=cache_dir, total_cap_usd=10,
            )
            report = run_locomo_semantic_holdout(first, model="fake", judge_model="judge", dataset=FIXTURE, config=config, price_card=card, judge_price_card=judge_card)
            self.assertEqual(report["summary"]["completed_cases"], 9)
            self.assertEqual(first.calls["extract"], 5)
            self.assertEqual(first.calls["baseline"], 9)
            self.assertEqual(first.calls["judge"], 18)
            self.assertAlmostEqual(report["summary"]["reported_cost_usd"],
                report["summary"]["cost"]["ingestion_usd_incurred_this_run"] + sum(row["reported_cost_usd"] for row in report["rows"]))
            self.assertTrue(all(isinstance(row["semantic_context"]["initial_passed"], bool) for row in report["rows"]))
            self.assertTrue(all(set(row["latency_breakdown_ms"]) == {"baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer", "retry"} for row in report["rows"]))
            db_hashes = {entry["sample_id"]: entry["memory_db_sha256"] for entry in report["conversations"]}

            second = CountingFake()
            serial_config = ThreadlineLoCoMoRunConfig(**{**config.__dict__, "workers": 1})
            warm = run_locomo_semantic_holdout(second, model="fake", judge_model="judge", dataset=FIXTURE, config=serial_config, price_card=card, judge_price_card=judge_card)
            self.assertEqual(second.calls["extract"], 0)
            self.assertTrue(all(entry["cache_hit"] for entry in warm["conversations"]))
            self.assertEqual(warm["summary"]["cost"]["ingestion_usd_incurred_this_run"], 0)
            self.assertAlmostEqual(warm["summary"]["reported_cost_usd"], sum(row["reported_cost_usd"] for row in warm["rows"]))
            self.assertEqual(db_hashes, {entry["sample_id"]: entry["memory_db_sha256"] for entry in warm["conversations"]})
            self.assertEqual([row["case"] for row in report["rows"]], [row["case"] for row in warm["rows"]])
            strip_latency = lambda rows: [{k: v for k, v in row.items() if k not in ("latency_ms", "latency_breakdown_ms", "baseline_call_ms", "answer_latency_ms")} for row in rows]
            self.assertEqual(strip_latency(report["rows"]), strip_latency(warm["rows"]))
            self.assertEqual(report["summary"]["headline"]["cases"], 7)
            self.assertEqual(report["summary"]["adversarial"]["cases"], 2)

    def test_cache_rejects_corruption_without_silent_rebuild(self):
        card = PriceCard("fake", 0.1, 0.5, "today")
        with tempfile.TemporaryDirectory() as directory:
            config = ThreadlineLoCoMoRunConfig(semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager"), cases_per_category=1, f1_stemmer="none", memory_cache_dir=Path(directory) / "cache", total_cap_usd=10)
            run_locomo_semantic_holdout(CountingFake(), model="fake", judge_model="judge", dataset=FIXTURE, config=config, price_card=card, judge_price_card=card)
            db = next((Path(directory) / "cache").glob("*/threadline.db"))
            db.write_bytes(db.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt or stale"):
                run_locomo_semantic_holdout(CountingFake(), model="fake", judge_model="judge", dataset=FIXTURE, config=config, price_card=card, judge_price_card=card)

    def test_checkpoint_resumes_without_reingestion_or_repeating_completed_cases(self):
        card = PriceCard("fake", 0.1, 0.5, "today")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "checkpoint.json"
            config = ThreadlineLoCoMoRunConfig(semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager"),
                cases_per_category=0, f1_stemmer="none", memory_cache_dir=Path(directory) / "cache", total_cap_usd=10,
                checkpoint_path=output)
            with self.assertRaisesRegex(RuntimeError, "simulated stop"):
                run_locomo_semantic_holdout(FailSixthBaseline(), model="fake", judge_model="judge", dataset=FIXTURE, config=config, price_card=card, judge_price_card=card)
            partial = json.loads(output.read_text())
            self.assertEqual(len(partial["rows"]), 5)
            resumed_provider = CountingFake()
            resumed = run_locomo_semantic_holdout(resumed_provider, model="fake", judge_model="judge", dataset=FIXTURE,
                config=ThreadlineLoCoMoRunConfig(**{**config.__dict__, "resume": True}), price_card=card, judge_price_card=card)
            self.assertEqual(len(resumed["rows"]), 9)
            self.assertEqual(resumed_provider.calls["extract"], 0)
            self.assertEqual(resumed_provider.calls["baseline"], 4)
            self.assertTrue(all(not entry["cache_hit"] for entry in resumed["conversations"]))
            self.assertAlmostEqual(resumed["summary"]["reported_cost_usd"],
                resumed["summary"]["cost"]["ingestion_usd_incurred_this_run"] + sum(row["reported_cost_usd"] for row in resumed["rows"]))

    def test_locomo_mechanism_smokes_reuse_warm_cache(self):
        card = PriceCard("fake", .1, .5, "today")
        judge_card = PriceCard("judge", 10, 50, "today")
        mechanism_cases = (
            ({"session_cue":"threadline-timewindow-v1"}, "daa93d20cd89c097", "plan"),
            ({"cue_expansion":"threadline-cueexpand-v1"}, "15bada7996f54744", "plan"),
            ({"retrieval_control":"threadline-verify-v1"}, "a6403c8fa96e3a17", "verify"),
            ({"catalog_depth":"threadline-adaptive-v1"}, "3e89ebe44a5c7637", "catalog"),
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            for index, (options, expected_hash, row_key) in enumerate(mechanism_cases):
                fake = CueCountingFake()
                config = ThreadlineLoCoMoRunConfig(
                    semantic=SemanticSmokeConfig(retrieval="model", ingest_policy="eager", **options),
                    cases_per_category=0, f1_stemmer="none", memory_cache_dir=cache_dir,
                    total_cap_usd=10,
                )
                report = run_locomo_semantic_holdout(fake, model="fake", judge_model="judge",
                    dataset=FIXTURE, config=config, price_card=card, judge_price_card=judge_card)
                self.assertEqual(report["protocol"]["prompt_hash"], expected_hash)
                self.assertTrue(all(row_key in row for row in report["rows"]))
                self.assertEqual(fake.calls["extract"], 5 if index == 0 else 0)
                self.assertTrue(all(isinstance(category["verify_round2_fired"], int) and isinstance(category["catalog_escalated"], int)
                                    for category in report["summary"]["by_category"].values()))
                if row_key == "verify":
                    self.assertTrue(all(row["verify"]["round2_sessions"] == [] for row in report["rows"]))


if __name__ == "__main__":
    unittest.main()
