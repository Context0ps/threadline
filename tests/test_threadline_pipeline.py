import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from threadline.models import ProviderResult, Usage
from threadline.pipeline import STAGES, ThreadlineStage, ThreadlinePipeline, ThreadlineRetrievalState, ThreadlineStageContext, pipeline_from_config
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, _prompt_hash, _validate_mechanism_config
from threadline.semantic_eval import run_semantic_smoke
from threadline.store import ThreadlineEpisodeStore, ThreadlineFactStore, ThreadlineHub, ThreadlineMemory
from threadline.memory import SemanticMemory
from threadline.runtime import Runtime


class _Provider:
    def complete(self, *, model, system, user):
        if "strict benchmark grader" in system:
            return ProviderResult("PASS", Usage(1, 1))
        return ProviderResult("Python", Usage(1, 1))


class _CueProvider(_Provider):
    def __init__(self):
        self.cue_calls = 0

    def complete(self, *, model, system, user):
        if "generate search cues" in system:
            self.cue_calls += 1
            return ProviderResult('{"cues":["python"]}', Usage(2, 1))
        return super().complete(model=model, system=system, user=user)


class ThreadlinePipelineTests(unittest.TestCase):
    def test_episode_store_unknown_session_is_keyerror(self):
        store = ThreadlineEpisodeStore({"haystack_session_ids": ["s1"], "haystack_dates": ["2024/01/01"], "haystack_sessions": [[]]})
        with self.assertRaises(KeyError):
            store.session_date("missing")

    def test_fact_store_parses_colonful_session_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = SemanticMemory(Runtime(directory))
            store = ThreadlineFactStore(memory)
            self.assertEqual(store.source_session_id("session:conv-26:S1:chunk:0;role=user"), "conv-26:S1")
            self.assertEqual(store.source_session_id("manual"), None)

    def test_hub_builds_deterministic_entity_and_subject_index(self):
        hub = ThreadlineHub.build([
            {"id": 1, "subject": "user", "entity": "New York", "source": "session:s1:chunk:0"},
            {"id": 2, "subject": "Pepper", "entity": None, "source": "session:s2:chunk:0"},
        ])
        self.assertEqual(hub.keys(), ["new york", "pepper"])
        self.assertEqual(hub.match("I moved to New York with Pepper"), ["new york", "pepper"])
        self.assertEqual(hub.sessions_for("new york"), ["s1"])

    def test_default_pipeline_protocol(self):
        self.assertEqual(pipeline_from_config(SemanticSmokeConfig(retrieval="model")).as_protocol(), {
            "plan": [], "candidates": "threadline-candidates-legacy-v1",
            "rank": "threadline-rank-fixed200-v1", "select": "threadline-select-llm-v1",
            "verify": "threadline-oneshot-v1", "answer": "threadline-answer-middleware-v1",
        })
        self.assertEqual(pipeline_from_config(SemanticSmokeConfig(retrieval="lexical")).select, "threadline-select-recall-v1")

    def test_registry_is_stage_scoped(self):
        self.assertEqual(set(STAGES), {"plan", "candidates", "rank", "select", "verify", "answer"})
        self.assertIn("threadline-select-llm-v1", ThreadlineStage.names("select"))
        with self.assertRaisesRegex(KeyError, "missing"):
            ThreadlineStage.get("select", "missing")
        with self.assertRaisesRegex(ValueError, "stage"):
            ThreadlineStage.get("bogus-stage", "x")

    def test_pipeline_executes_every_configured_stage(self):
        calls = []
        handlers = {}
        pipeline = ThreadlinePipeline(plan=("threadline-timewindow-v1",))
        for name in ("threadline-timewindow-v1", pipeline.candidates, pipeline.rank, pipeline.select, pipeline.verify, pipeline.answer):
            def handler(state, _store, _ctx, selected=name):
                calls.append(selected)
                state.selector_meta[selected] = True
                return state
            handlers[name] = handler
        state = ThreadlineRetrievalState("question")
        result = pipeline.run(state, object(), ThreadlineStageContext(object(), "fake", object(), {}, object(), handlers))
        self.assertEqual(len(calls), 6)
        self.assertEqual(result.executed_stages, ["plan", "candidates", "rank", "select", "verify", "answer"])
        self.assertEqual(len(result.selector_meta), 6)
        self.assertEqual(set(result.stage_latency_ms), set(STAGES))

    def test_report_records_pipeline(self):
        item = {"question_id": "q", "question_type": "single-session-user", "question": "What?", "answer": "Python", "haystack_session_ids": ["s"], "haystack_dates": ["2025-01-01"], "haystack_sessions": [[{"role": "user", "content": "Python"}]]}
        executed = []
        original_run = ThreadlinePipeline.run
        def record_run(pipeline, state, store, context):
            result = original_run(pipeline, state, store, context)
            executed.append(result.executed_stages)
            return result
        with tempfile.TemporaryDirectory() as directory, patch.object(ThreadlinePipeline, "run", record_run):
            path = Path(directory) / "data.json"; path.write_text(json.dumps([item]))
            report = run_semantic_smoke(_Provider(), model="fake", judge_model="fake", dataset=path, config=SemanticSmokeConfig(retrieval="lexical"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(report["protocol"]["pipeline"]["select"], "threadline-select-recall-v1")
        self.assertEqual(executed, [["candidates", "rank", "select", "verify", "answer"]])

    def test_v4_hashes_and_default_protocol_are_pinned(self):
        self.assertEqual(_prompt_hash("v3b", "v2", "on", "v1", "show"), "29a1ad89382ec1f8")
        self.assertEqual(_prompt_hash("v3b", "v2", "on", "v1", "show", session_cue="threadline-timewindow-v1"), "803fd38e5fc11db8")
        self.assertEqual(_prompt_hash("v3b", "v2", "on", "v1", "show", cue_expansion="threadline-cueexpand-v1"), "ee990481a075a2c9")
        self.assertEqual(_prompt_hash("v3b", "v2", "on", "v1", "show", retrieval_control="threadline-verify-v1"), "cf30c2d244ca8865")
        self.assertEqual(_prompt_hash("v3b", "v2", "on", "v1", "show", catalog_depth="threadline-adaptive-v1"), "74d0d7287175d537")

    def test_v4_validation_happens_before_provider_calls(self):
        with self.assertRaisesRegex(ValueError, "require retrieval='model'"):
            _validate_mechanism_config(SemanticSmokeConfig(session_cue="threadline-timewindow-v1"))
        with self.assertRaisesRegex(ValueError, "session_ranker"):
            _validate_mechanism_config(SemanticSmokeConfig(retrieval="model", cue_expansion="threadline-cueexpand-v1", session_ranker="overlap-v1"))
        with self.assertRaisesRegex(ValueError, "cue_weight"):
            _validate_mechanism_config(SemanticSmokeConfig(retrieval="model", cue_weight=0.3))

    def test_pipeline_config_validates_every_mechanism_choice(self):
        invalid = (
            (SemanticSmokeConfig(retrieval="lexical", session_cue="threadline-timewindow-v1"), "session_cue"),
            (SemanticSmokeConfig(retrieval="model", cue_expansion="threadline-cueexpand-v1", session_ranker="overlap-v1"), "session_ranker"),
            (SemanticSmokeConfig(retrieval="model", cue_weight=0.3), "cue_weight"),
            (SemanticSmokeConfig(retrieval="model", cue_expansion="threadline-cueexpand-v1", cue_weight=0), "cue_weight"),
            (SemanticSmokeConfig(retrieval="model", cue_expansion="threadline-cueexpand-v1", cue_weight=1.5), "cue_weight"),
            (SemanticSmokeConfig(retrieval="model", session_cue="bogus"), "session_cue"),
            (SemanticSmokeConfig(retrieval="model", retrieval_control="bogus"), "retrieval_control"),
            (SemanticSmokeConfig(retrieval="model", catalog_depth="bogus"), "catalog_depth"),
        )
        for config, field in invalid:
            with self.subTest(field=field, config=config):
                with self.assertRaisesRegex(ValueError, field):
                    pipeline_from_config(config)

    def test_time_window_plan_is_emitted_only_when_enabled(self):
        item = {"question_id": "q", "question_type": "single-session-user", "question": "What did I do a week ago?", "question_date": "2024/01/15", "answer": "Python", "haystack_session_ids": ["s"], "haystack_dates": ["2024/01/08"], "haystack_sessions": [[{"role": "user", "content": "Python"}]]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"; path.write_text(json.dumps([item]))
            report = run_semantic_smoke(_Provider(), model="fake", judge_model="fake", dataset=path, config=SemanticSmokeConfig(retrieval="model", session_cue="threadline-timewindow-v1"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(report["rows"][0]["plan"]["time_window"], ["2024-01-06", "2024-01-10", "a week ago"])

    def test_cue_expansion_executes_and_is_reported(self):
        item = {"question_id": "q", "question_type": "single-session-user", "question": "Where is Python?", "answer": "Python", "haystack_session_ids": ["s"], "haystack_dates": ["2024/01/08"], "haystack_sessions": [[{"role": "user", "content": "Python"}]]}
        provider = _CueProvider()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"; path.write_text(json.dumps([item]))
            report = run_semantic_smoke(provider, model="fake", judge_model="fake", dataset=path, config=SemanticSmokeConfig(retrieval="model", cue_expansion="threadline-cueexpand-v1"), price_card=PriceCard("fake", 1, 1, "today"))
        self.assertEqual(provider.cue_calls, 1)
        self.assertEqual(report["rows"][0]["plan"]["cues"], ["python"])
