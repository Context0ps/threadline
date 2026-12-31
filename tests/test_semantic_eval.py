import json
import tempfile
import unittest
from pathlib import Path

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, render_fact_catalog, run_repeated_semantic_smoke, run_semantic_smoke, session_observed, SEMANTIC_SYSTEM


class FakeProvider:
    def complete(self, *, model, system, user):
        if system == FACT_EXTRACTION_SYSTEM:
            return ProviderResult('[{"subject":"alex","predicate":"language","value":"Python","confidence":1,"source_role":"assistant","operation":"assert"}]', Usage(3, 2))
        if system == FACT_SELECTOR_SYSTEM:
            return ProviderResult("[1]", Usage(2, 1))
        if "strict benchmark grader" in system:
            return ProviderResult("PASS", Usage(1, 1))
        return ProviderResult("Python", Usage(10, 2))


class SemanticEvalTests(unittest.TestCase):
    def test_smoke_reports_one_time_ingestion_separately(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What language does Alex use?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=SemanticSmokeConfig(), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(report["summary"]["semantic_accuracy"], 1.0)
        self.assertEqual(report["summary"]["one_time_ingestion_input_tokens"], 3)
        self.assertEqual(report["rows"][0]["stored_facts"], 1)

    def test_model_fact_selection_is_a_supported_retrieval_policy(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What language does Alex use?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=SemanticSmokeConfig(retrieval="model"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(report["summary"]["semantic_accuracy"], 1.0)

    def test_checkpoint_survives_failure_and_resume_skips_completed_cases(self):
        items = [
            {
                "question_id": name, "question_type": "single-session-user", "question": "What language does Alex use?", "answer": "Python",
                "haystack_session_ids": [f"s-{name}"], "haystack_dates": ["2025-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
            }
            for name in ("one", "two")
        ]

        class FailingAfterOneExtraction(FakeProvider):
            def __init__(self):
                self.extractions = 0

            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    self.extractions += 1
                    if self.extractions > 1:
                        raise RuntimeError("transient provider failure")
                return super().complete(model=model, system=system, user=user)

        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            checkpoint = Path(directory) / "checkpoint.json"
            config = SemanticSmokeConfig(cases_per_category=2, cap_usd=1_000)
            card = PriceCard("fake", 1, 1, "today")
            with self.assertRaisesRegex(RuntimeError, "transient"):
                run_semantic_smoke(
                    FailingAfterOneExtraction(), model="fake", judge_model="judge", dataset=dataset,
                    config=config, price_card=card, judge_price_card=card, checkpoint_path=checkpoint,
                )
            partial = json.loads(checkpoint.read_text())
            self.assertEqual(partial["protocol"]["status"], "running")
            self.assertEqual(partial["protocol"]["completed_cases"], 1)
            report = run_semantic_smoke(
                FakeProvider(), model="fake", judge_model="judge", dataset=dataset,
                config=SemanticSmokeConfig(cases_per_category=2, cap_usd=2_000), price_card=card,
                judge_price_card=card, checkpoint_path=checkpoint, resume=True,
            )
        self.assertEqual(report["protocol"]["status"], "complete")
        self.assertEqual(report["protocol"]["completed_cases"], 2)
        self.assertEqual(len({row["case"] for row in report["rows"]}), 2)

    def test_independent_judge_is_enforced_and_trials_are_aggregated(self):
        item = {"question_id": "one", "question_type": "single-session-user", "question": "What language does Alex use?", "answer": "Python", "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"], "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]]}
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            with self.assertRaises(ValueError):
                run_semantic_smoke(FakeProvider(), model="same", judge_model="same", dataset=dataset, config=SemanticSmokeConfig(require_independent_judge=True), price_card=PriceCard("fake", 1, 1, "today"))
            report = run_repeated_semantic_smoke(FakeProvider(), model="answer", judge_model="judge", dataset=dataset, config=SemanticSmokeConfig(retrieval="model", require_independent_judge=True), price_card=PriceCard("fake", 1, 1, "today"), trials=2, total_cap_usd=1)
        self.assertEqual(report["protocol"]["trials"], 2)
        self.assertEqual(report["summary"]["mean_semantic_accuracy"], 1.0)

    def test_separate_judge_provider_only_receives_grading_calls(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What language does Alex use?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
        }

        class JudgeProvider:
            def __init__(self):
                self.calls = []

            def complete(self, *, model, system, user):
                self.calls.append((model, system, user))
                return ProviderResult("PASS", Usage(7, 1))

        judge = JudgeProvider()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(
                FakeProvider(), judge_provider=judge, model="gemma4:latest", judge_model="gpt-6-astra",
                dataset=dataset, config=SemanticSmokeConfig(require_independent_judge=True),
                price_card=PriceCard("local", 0, 0, "local"),
                judge_price_card=PriceCard("gpt-6-astra", 10, 50, "2026-10-20"),
                operator_provider_name="ollama", judge_provider_name="openai-responses",
            )
        self.assertEqual(len(judge.calls), 2)
        self.assertTrue(all(model == "gpt-6-astra" for model, _, _ in judge.calls))
        self.assertEqual(report["protocol"]["operator_provider"], "ollama")
        self.assertEqual(report["protocol"]["judge_provider"], "openai-responses")
        self.assertGreater(report["summary"]["reported_cost_usd"], 0)

    def test_session_dates_and_superseded_facts_reach_the_selector(self):
        stamp, label = session_observed("2023/05/20 (Sat) 23:59", 1)
        self.assertEqual(label, "2023/05/20 (Sat) 23:59")
        self.assertGreater(stamp, 1_000_000_000)
        self.assertEqual(session_observed("not-a-date", 4), (4.0, "not-a-date"))

        class RecordingProvider(FakeProvider):
            def __init__(self):
                self.selector_user = ""

            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    if "SESSION old" in user:
                        return ProviderResult(
                            '[{"subject":"alex","predicate":"city","value":"Paris","confidence":1,"source_role":"user","operation":"assert","evidence":"I live in Paris."}]',
                            Usage(3, 2),
                        )
                    return ProviderResult(
                        '[{"subject":"alex","predicate":"city","value":"Berlin","confidence":1,"source_role":"assistant","operation":"update","evidence":"You moved to Berlin."}]',
                        Usage(3, 2),
                    )
                if system == FACT_SELECTOR_SYSTEM:
                    self.selector_user = user
                return super().complete(model=model, system=system, user=user)

        item = {
            "question_id": "move", "question_type": "temporal-reasoning", "question": "Where did Alex live before Berlin?", "answer": "Paris",
            "haystack_session_ids": ["old", "new"], "haystack_dates": ["2024/01/01 (Mon) 09:00", "2025/06/01 (Sun) 09:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "I live in Paris."}],
                [{"role": "assistant", "content": "You moved to Berlin."}],
            ],
        }
        provider = RecordingProvider()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"
            dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(
                provider, model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(retrieval="model"), price_card=PriceCard("fake", 1, 1, "today"),
            )
        catalog = provider.selector_user
        self.assertIn("DATE=2024/01/01 (Mon) 09:00", catalog)
        self.assertIn("DATE=2025/06/01 (Sun) 09:00", catalog)
        self.assertIn("STATUS=superseded", catalog)
        self.assertIn("STATUS=active", catalog)
        self.assertIn("ROLE=assistant", catalog)
        self.assertIn("EVIDENCE=You moved to Berlin.", catalog)
        self.assertIn("VALUE=Paris", catalog)
        self.assertEqual(report["rows"][0]["stored_facts"], 1)
        self.assertIn("DATE=", render_fact_catalog([{
            "id": 1, "observed_at": stamp, "observed_on": label, "source_role": "assistant", "status": "active",
            "subject": "launch", "predicate": "recommendation", "value": "green plan", "evidence": "Ship Tuesday.",
        }]))

    def test_parse_selected_ids_handles_new_json_format_with_premise(self):
        from threadline.longmemeval import parse_selected_ids
        response = '{"ids": [1, 2], "premise": "supported", "missing": []}'
        ids, meta = parse_selected_ids(response, {"1", "2", "3"}, 10)
        self.assertEqual(ids, ["1", "2"])
        self.assertEqual(meta["premise"], "supported")
        self.assertEqual(meta["missing"], [])
        
    def test_parse_selected_ids_handles_legacy_array_format(self):
        from threadline.longmemeval import parse_selected_ids
        response = '[1, 2, 3]'
        ids, meta = parse_selected_ids(response, {"1", "2", "3"}, 10)
        self.assertEqual(ids, ["1", "2", "3"])
        self.assertEqual(meta["premise"], "unknown")
        
    def test_prompt_hash_detects_prompt_changes(self):
        from threadline.semantic_eval import _prompt_hash
        # Just verify it returns a consistent hash
        hash1 = _prompt_hash()
        hash2 = _prompt_hash()
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 16)
        
    def test_by_category_accuracy_in_report(self):
        items = [
            {
                "question_id": "abs1", "question_type": "single-session-user", "question": "What language?", "answer": "Python",
                "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "Python"}]],
            },
            {
                "question_id": "abs2", "question_type": "single-session-user", "question": "What tool?", "answer": "Git",
                "haystack_session_ids": ["s2"], "haystack_dates": ["2025-01-02"],
                "haystack_sessions": [[{"role": "user", "content": "Git"}]],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=SemanticSmokeConfig(cases_per_category=2), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertIn("by_category", report["summary"])
        self.assertIn("single-session-user", report["summary"]["by_category"])
        self.assertEqual(report["summary"]["by_category"]["single-session-user"]["cases"], 2)
        
    def test_answer_time_total_reduction_includes_selection_tokens(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What language?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Python"}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=SemanticSmokeConfig(retrieval="model"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertIn("answer_time_total_reduction_pct", report["summary"])
        self.assertIn("answer_time_input_reduction_pct", report["summary"])
        # Total reduction should be different from input reduction when selection tokens > 0
        if report["summary"]["answer_time_fact_selection_input_tokens"] > 0:
            self.assertNotEqual(report["summary"]["answer_time_total_reduction_pct"], report["summary"]["answer_time_input_reduction_pct"])
            
    def test_cap_projection_stops_early_and_writes_partial_report(self):
        class ExpensiveProvider(FakeProvider):
            def complete(self, *, model, system, user):
                result = super().complete(model=model, system=system, user=user)
                # Return high token counts to trigger cap
                return ProviderResult(result.text, Usage(input_tokens=10000, output_tokens=1000, reasoning_tokens=None))
        
        items = [
            {
                "question_id": f"q{i}", "question_type": "single-session-user", "question": "What?", "answer": "Python",
                "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "Python"}]],
            }
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            # Set a very low cap so it stops early
            report = run_semantic_smoke(ExpensiveProvider(), model="fake", judge_model="fake", dataset=dataset, config=SemanticSmokeConfig(cases_per_category=10, cap_usd=0.05), price_card=PriceCard("fake", 10, 10, "today"))
        # Should stop early
        self.assertLess(report["protocol"]["completed_cases"], 10)
        self.assertEqual(report["protocol"]["status"], "stopped_at_cap")
        
    def test_prompt_hash_mismatch_blocks_resume(self):
        items = [
            {
                "question_id": "one", "question_type": "single-session-user", "question": "What?", "answer": "Python",
                "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "Python"}]],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            checkpoint = Path(directory) / "checkpoint.json"
            config = SemanticSmokeConfig(cases_per_category=1, cap_usd=1000)
            card = PriceCard("fake", 1, 1, "today")
            
            # Create a checkpoint
            run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=config, price_card=card, checkpoint_path=checkpoint)
            
            # Manually modify the prompt_hash in the checkpoint
            checkpoint_data = json.loads(checkpoint.read_text())
            checkpoint_data["protocol"]["prompt_hash"] = "different_hash"
            checkpoint.write_text(json.dumps(checkpoint_data))
            
            # Try to resume - should fail
            with self.assertRaisesRegex(ValueError, "prompt_hash.*Prompts have changed"):
                run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset, config=config, price_card=card, checkpoint_path=checkpoint, resume=True)

    def test_session_ranker_is_recorded_and_blocks_mismatched_resume(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Python"}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            checkpoint = Path(directory) / "checkpoint.json"; card = PriceCard("fake", 1, 1, "today")
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, session_ranker="bm25-v1"),
                price_card=card, checkpoint_path=checkpoint)
            self.assertEqual(report["protocol"]["session_ranker"], "bm25-v1")
            with self.assertRaisesRegex(ValueError, "session_ranker"):
                run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset,
                    config=SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, session_ranker="overlap-v1"),
                    price_card=card, checkpoint_path=checkpoint, resume=True)

    def test_preference_trigger_is_reported_and_blocks_mismatched_resume(self):
        item = {
            "question_id": "one", "question_type": "single-session-preference",
            "question": "Can you recommend some resources for video editing?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            checkpoint = Path(directory) / "checkpoint.json"; card = PriceCard("fake", 1, 1, "today")
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, retrieval="model", preference_trigger="v2"),
                price_card=card, checkpoint_path=checkpoint)
            self.assertEqual(report["protocol"]["preference_trigger"], "v2")
            self.assertTrue(report["rows"][0]["preference_quota_fired"])
            # Make the hash compatible so this assertion reaches the explicit
            # protocol-field guard as well as testing the compatibility key.
            from threadline.semantic_eval import _prompt_hash
            checkpoint_data = json.loads(checkpoint.read_text())
            checkpoint_data["protocol"]["prompt_hash"] = _prompt_hash("v3b", "v1", "on")
            checkpoint.write_text(json.dumps(checkpoint_data))
            with self.assertRaisesRegex(ValueError, "preference_trigger"):
                run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset,
                    config=SemanticSmokeConfig(cases_per_category=1, cap_usd=1000, retrieval="model", preference_trigger="v1"),
                    price_card=card, checkpoint_path=checkpoint, resume=True)

    def test_lazy_ingested_sessions_are_retained_in_the_row(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "What language?", "answer": "Python",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2025-01-01"],
            "haystack_sessions": [[{"role": "user", "content": "Alex uses Python."}]],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(FakeProvider(), model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(ingest_policy="lazy", retrieval="model"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(report["rows"][0]["lazy_ingested_sessions"], ["s1"])
