"""Tests for concurrent semantic evaluation."""

import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from threadline.models import ProviderResult, Usage
from threadline.providers import Provider
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, run_semantic_smoke


class FakeProviderWithRandomDelay:
    """Fake provider that adds random delays to test determinism."""
    def __init__(self, max_delay: float = 0.01):
        self.max_delay = max_delay
        self.call_count = 0
    
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        time.sleep(random.uniform(0, self.max_delay))
        self.call_count += 1
        
        # Simple deterministic responses based on system prompt
        if "Extract durable facts" in system:
            # Extraction response
            return ProviderResult(
                text='[["user", "preference", "email", "user", "assert", 0, "likes email", null, null, "preference"]]',
                usage=Usage(100, 50, 0)
            )
        elif "Select the smallest set" in system:
            # Selector response
            return ProviderResult(
                text='{"ids": [1], "premise": "supported", "missing": []}',
                usage=Usage(500, 20, 0)
            )
        elif "You answer questions" in system:
            # Semantic answer
            return ProviderResult(
                text="The answer is email.",
                usage=Usage(200, 30, 0)
            )
        elif "JUDGE" in system:
            # Judge response
            return ProviderResult(
                text="PASS",
                usage=Usage(50, 5, 0)
            )
        else:
            # Baseline answer
            return ProviderResult(
                text="The answer is email based on the full history.",
                usage=Usage(1000, 100, 0)
            )


class ExpensiveProviderForCapTest:
    """Provider that returns high costs to test cap projection."""
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        # Return high token counts to trigger cap quickly
        return ProviderResult(
            text="expensive response",
            usage=Usage(100_000, 50_000, 0)
        )


class ConcurrencyTests(unittest.TestCase):
    def test_parallel_scheduler_collects_cases_beyond_initial_batch(self):
        """Newly submitted futures must be collected after the initial 2x batch."""
        items = [
            {
                "question_id": f"q{i}", "question_type": "single-session-user",
                "question": f"What is answer {i}?", "answer": "email",
                "haystack_session_ids": [f"s{i}"], "haystack_dates": ["2025-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "I prefer email."}]],
            }
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            report = run_semantic_smoke(
                FakeProviderWithRandomDelay(), model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(cases_per_category=5, cap_usd=100, retrieval="model", workers=2),
                price_card=PriceCard("fake", 1, 1, "today"),
            )
        self.assertEqual(report["protocol"]["status"], "complete")
        self.assertEqual({row["case"] for row in report["rows"]}, {f"q{i}" for i in range(5)})

    def test_deterministic_ordering_with_workers(self):
        """Test that workers=4 produces identical row order as workers=1."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            # Create a small test dataset with 7 cases (one per category)
            test_data = [
                {
                    "question_id": f"q{i}",
                    "question": f"What is the answer for question {i}?",
                    "answer": f"Answer {i}",
                    "question_type": cat,
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": f"I like item {i}"}]
                    ]
                }
                for i, cat in enumerate(["preferences", "plans", "temporal", "multisession", "conflicting", "abstractive", "extractive"])
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FakeProviderWithRandomDelay(max_delay=0.02)
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=50.0, retrieval="model",
                require_independent_judge=False, workers=1
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            # Run with workers=1 (serial)
            report1 = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Run with workers=4 (parallel)
            provider2 = FakeProviderWithRandomDelay(max_delay=0.02)
            config2 = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=50.0, retrieval="model",
                require_independent_judge=False, workers=4
            )
            report2 = run_semantic_smoke(
                provider2, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config2, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Check that rows are in identical order
            self.assertEqual(len(report1["rows"]), len(report2["rows"]))
            for row1, row2 in zip(report1["rows"], report2["rows"]):
                self.assertEqual(row1["case"], row2["case"])
                self.assertEqual(row1["category"], row2["category"])
            
            # Check that wall time is tracked
            self.assertIn("wall_time_seconds", report1)
            self.assertIn("wall_time_seconds", report2)
            
            # Parallel should be faster (or at least not slower by much)
            # We can't guarantee this in all test environments, so just check it exists
            self.assertGreater(report2["wall_time_seconds"], 0)
    
    def test_checkpoint_resume_with_workers(self):
        """Test that resuming with different worker count produces same final rows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            checkpoint_path = Path(tmpdir) / "checkpoint.json"
            
            # Create test dataset with 7 cases
            test_data = [
                {
                    "question_id": f"q{i}",
                    "question": f"What is the answer for question {i}?",
                    "answer": f"Answer {i}",
                    "question_type": cat,
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": f"I like item {i}"}]
                    ]
                }
                for i, cat in enumerate(["preferences", "plans", "temporal", "multisession", "conflicting", "abstractive", "extractive"])
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider1 = FakeProviderWithRandomDelay()
            config1 = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=50.0, retrieval="model",
                require_independent_judge=False, workers=1
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            # Run first 3 cases with workers=1
            first_report = run_semantic_smoke(
                provider1, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config1, price_card=price_card,
                checkpoint_path=checkpoint_path, operator_provider_name="fake"
            )
            
            # Verify checkpoint was written
            self.assertTrue(checkpoint_path.exists())
            checkpoint_data = json.loads(checkpoint_path.read_text())
            initial_row_count = len(checkpoint_data["rows"])
            self.assertGreater(initial_row_count, 0)
            
            # Now "interrupt" by creating a partial checkpoint (simulate stopping early)
            # Read checkpoint and keep only first 3 cases
            checkpoint_data["rows"] = checkpoint_data["rows"][:3]
            checkpoint_data["status"] = "running"
            checkpoint_path.write_text(json.dumps(checkpoint_data, indent=2))
            
            # Resume with workers=4
            provider2 = FakeProviderWithRandomDelay()
            config2 = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=50.0, retrieval="model",
                require_independent_judge=False, workers=4
            )
            resumed_report = run_semantic_smoke(
                provider2, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config2, price_card=price_card,
                checkpoint_path=checkpoint_path, resume=True, operator_provider_name="fake"
            )
            
            # Check that all 7 cases are present
            self.assertEqual(len(resumed_report["rows"]), 7)
            
            # Check that first 3 rows match checkpoint
            for i in range(3):
                self.assertEqual(resumed_report["rows"][i]["case"], checkpoint_data["rows"][i]["case"])
    
    def test_cost_cap_with_workers(self):
        """Test that cost cap projection works with concurrent workers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            # Create test dataset with 14 cases (2 per category)
            test_data = [
                {
                    "question_id": f"q{i}",
                    "question": f"What is the answer for question {i}?",
                    "answer": f"Answer {i}",
                    "question_type": ["preferences", "plans", "temporal", "multisession", "conflicting", "abstractive", "extractive"][i % 7],
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": f"I like item {i}"}]
                    ]
                }
                for i in range(14)  # 2 per category
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = ExpensiveProviderForCapTest()
            config = SemanticSmokeConfig(
                cases_per_category=2, cap_usd=0.50,  # Very low cap
                retrieval="model", require_independent_judge=False, workers=4
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="expensive"
            )
            
            # Should have stopped early due to cap
            self.assertLess(len(report["rows"]), 14)
            self.assertEqual(report["protocol"]["status"], "stopped_at_cap")
            
            # Total cost should be under cap (allowing for in-flight cases)
            total_cost = sum(row["reported_cost_usd"] for row in report["rows"])
            # Allow some overage for in-flight cases that were already running
            # With workers=4, up to 4 cases can be in-flight when cap is reached
            self.assertLess(total_cost, config.cap_usd * 5)  # Allow generous headroom for in-flight


if __name__ == "__main__":
    unittest.main()
