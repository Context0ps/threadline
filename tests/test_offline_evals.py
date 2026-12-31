import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from threadline.offline_evals import run_local_memory_regression, run_longmemeval_retrieval_audit, session_recall


class OfflineEvalTests(unittest.TestCase):
    def test_local_memory_regression_has_no_provider_calls_and_passes(self):
        report = run_local_memory_regression()
        self.assertEqual(report["protocol"]["provider_calls"], 0)
        self.assertEqual(report["summary"]["failed"], 0)

    def test_retrieval_audit_scores_labels_without_provider_calls(self):
        item = {
            "question_id": "one",
            "question_type": "single-session-user",
            "question": "Which color did Ada choose?",
            "answer_session_ids": ["s1"],
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2025-01-01", "2025-01-02"],
            "haystack_sessions": [
                [{"role": "user", "content": "Ada chose the blue color."}],
                [{"role": "user", "content": "The weather is warm."}],
            ],
        }
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"
            dataset.write_text(json.dumps([item]))
            report = run_longmemeval_retrieval_audit(dataset, session_limits=(1,))
        summary = report["policies"]["lexical_top_1"]["summary"]
        self.assertEqual(report["protocol"]["provider_calls"], 0)
        self.assertEqual(summary["mean_session_recall_pct"], 100.0)
        self.assertEqual(summary["answer_session_coverage_pct"], 100.0)

    def test_retrieval_audit_rejects_empty_limits(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"
            dataset.write_text("[]")
            with self.assertRaises(ValueError):
                run_longmemeval_retrieval_audit(dataset, session_limits=())

    def test_session_recall_uses_named_ranker_without_provider_calls(self):
        item = {
            "question_id": "one", "question_type": "single-session-user", "question": "Which color did Ada choose?",
            "answer_session_ids": ["s1"], "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2025-01-01", "2025-01-02"],
            "haystack_sessions": [[{"role": "user", "content": "Ada chose blue."}], [{"role": "user", "content": "Warm weather."}]],
        }
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"; dataset.write_text(json.dumps([item]))
            report = session_recall(dataset, ranker="bm25-v1", ks=(1,))
        self.assertEqual(report["protocol"]["provider_calls"], 0)
        self.assertEqual(report["summary"]["1"]["all_pct"], 100.0)
