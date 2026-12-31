import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from threadline.cli import main


class CliEstimateTests(unittest.TestCase):
    def test_estimate_only_honors_seed_without_constructing_provider(self):
        categories = ("single-session-user", "multi-session", "temporal-reasoning")
        items = []
        for category in categories:
            for index in range(5):
                items.append({
                    "question_id": f"{category}-{index}", "question_type": category,
                    "question": f"What is noted {category} {index}?", "answer": "note",
                    "question_date": "2023/05/06 (Sat) 09:18",
                    "haystack_session_ids": [f"{category}-{index}-s1"],
                    "haystack_dates": ["2023/05/01 (Mon) 09:00"],
                    "haystack_sessions": [[{"role":"user","content":f"note {category} {index}"}]],
                })
        expected = {
            20261006: ["multi-session-4", "single-session-user-3", "temporal-reasoning-1"],
            20261007: ["multi-session-3", "single-session-user-2", "temporal-reasoning-2"],
        }
        expected_hash_prefix = {20261006: "04f37b0b6c5a3987", 20261007: "03a32cc07b510bf3"}
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"
            dataset.write_text(json.dumps(items))
            for seed in (20261006, 20261007):
                output = Path(directory) / f"estimate-{seed}.json"
                argv = ["threadline", "longmemeval-semantic-holdout", "--dataset", str(dataset),
                    "--output", str(output), "--model", "a", "--judge-model", "b",
                    "--cases-per-category", "1", "--estimate-only", "--seed", str(seed),
                    "--answer-input-per-million", "0.1", "--answer-output-per-million", "0.5",
                    "--judge-input-per-million", "10", "--judge-output-per-million", "50",
                    "--price-card-date", "today", "--cap-usd", "5"]
                stdout = io.StringIO()
                with patch("sys.argv", argv), patch("threadline.cli.OpenAIResponsesProvider", side_effect=AssertionError("provider constructed")), contextlib.redirect_stdout(stdout):
                    main()
                estimate = json.loads(stdout.getvalue())
                from threadline.longmemeval import SmokeConfig, stratified_cases
                sampled = stratified_cases(items, SmokeConfig(cases_per_category=1, seed=seed))
                planned = [item["question_id"] for item in sampled]
                self.assertEqual(planned, expected[seed])
                self.assertTrue(estimate["planned_case_ids_sha256"].startswith(expected_hash_prefix[seed]))
                self.assertEqual(estimate["sampling_seed"], seed)
                self.assertIn("estimate_note", estimate)


if __name__ == "__main__":
    unittest.main()
