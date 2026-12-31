"""Tests for parallel ingestion with deterministic ordering and global inflight limit."""

import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from random import Random

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, run_semantic_smoke


class DeterministicProvider:
    """Provider with random delays to test ordering."""
    def __init__(self, seed=42):
        self.rng = Random(seed)
        self.call_log = []
        self.selector_manifests = []
        self._lock = threading.Lock()
    
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        # Random delay to simulate network variance
        delay = self.rng.uniform(0.001, 0.01)
        time.sleep(delay)
        
        with self._lock:
            self.call_log.append(("complete", system[:30]))
        
        if "Extract durable facts" in system:
            # Extract unique session facts; shuffled completion must not affect
            # the IDs that the serial persistence phase assigns.
            match = re.search(r"SESSION\s+(s\d+)", user)
            session_marker = match.group(1) if match else "default"
            return ProviderResult(
                text=f'[["session", "detail", "{session_marker}", "user", "assert", 0, "{session_marker}", null, null, "event"]]',
                usage=Usage(100, 50, 0)
            )
        elif "Select the smallest set" in system:
            with self._lock:
                self.selector_manifests.append(user)
            return ProviderResult(
                text='{"ids": [1, 2, 3, 4], "premise": "supported", "missing": []}',
                usage=Usage(500, 20, 0)
            )
        elif "semantic-memory evidence" in system:
            return ProviderResult(
                text="The answer is based on the facts.",
                usage=Usage(200, 30, 0)
            )
        elif "JUDGE" in system:
            return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
        else:
            return ProviderResult(text="Baseline answer.", usage=Usage(1000, 100, 0))


class InflightTrackingProvider:
    """Provider that tracks max concurrent calls."""
    def __init__(self):
        self.current_inflight = 0
        self.max_inflight_seen = 0
        self._lock = threading.Lock()
    
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        with self._lock:
            self.current_inflight += 1
            if self.current_inflight > self.max_inflight_seen:
                self.max_inflight_seen = self.current_inflight
        
        try:
            # Small delay to increase chance of concurrent calls
            time.sleep(0.01)
            
            if "Extract durable facts" in system:
                return ProviderResult(
                    text='[["user", "p", "v", "user", "assert", 0, "e", null, null, "user_state"]]',
                    usage=Usage(100, 50, 0)
                )
            elif "Select the smallest set" in system:
                return ProviderResult(
                    text='{"ids": [1], "premise": "supported", "missing": []}',
                    usage=Usage(500, 20, 0)
                )
            elif "semantic-memory evidence" in system:
                return ProviderResult(text="Answer.", usage=Usage(200, 30, 0))
            elif "JUDGE" in system:
                return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
            else:
                return ProviderResult(text="Baseline.", usage=Usage(1000, 100, 0))
        finally:
            with self._lock:
                self.current_inflight -= 1


class ParallelIngestionTests(unittest.TestCase):
    def test_deterministic_facts_with_random_delays(self):
        """Test that parallel ingestion produces identical facts regardless of random delays."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test.json"
            
            # Create dataset with 4 sessions
            test_data = [{
                "question_id": "q1",
                "question": "What is the value?",
                "answer": "The value",
                "question_type": "preferences",
                "haystack_session_ids": ["s1", "s2", "s3", "s4"],
                "haystack_dates": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
                "haystack_sessions": [
                    [{"role": "user", "content": "Session 1 content"}],
                    [{"role": "user", "content": "Session 2 content"}],
                    [{"role": "user", "content": "Session 3 content"}],
                    [{"role": "user", "content": "Session 4 content"}],
                ]
            }]
            dataset_path.write_text(json.dumps(test_data))
            
            # Run with ingest_workers=1 (serial)
            provider_serial = DeterministicProvider(seed=42)
            config_serial = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, ingest_workers=1,
                max_inflight=16, abstain_retry=False
            )
            price_card = PriceCard("test", 0.10, 0.50, "2026-10-20")
            
            report_serial = run_semantic_smoke(
                provider_serial, model="test", judge_model="test",
                dataset=dataset_path, config=config_serial, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Run with ingest_workers=4 (parallel)
            provider_parallel = DeterministicProvider(seed=42)
            config_parallel = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, ingest_workers=4,
                max_inflight=16, abstain_retry=False
            )
            
            report_parallel = run_semantic_smoke(
                provider_parallel, model="test", judge_model="test",
                dataset=dataset_path, config=config_parallel, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Both should produce same unique facts with the same stable fact
            # IDs, even though model extraction returns in different orders.
            self.assertEqual(
                report_serial["rows"][0]["stored_facts"],
                report_parallel["rows"][0]["stored_facts"]
            )
            
            # Both should have same answer (deterministic despite random delays)
            self.assertEqual(
                report_serial["rows"][0]["semantic_context"]["answer"],
                report_parallel["rows"][0]["semantic_context"]["answer"]
            )
            self.assertEqual(report_serial["rows"][0]["selected_fact_ids"], [1, 2, 3, 4])
            self.assertEqual(report_parallel["rows"][0]["selected_fact_ids"], [1, 2, 3, 4])
            for provider in (provider_serial, provider_parallel):
                manifest = provider.selector_manifests[-1]
                self.assertLess(manifest.index("ID=1"), manifest.index("ID=2"))
                self.assertLess(manifest.index("ID=2"), manifest.index("ID=3"))
                self.assertLess(manifest.index("ID=3"), manifest.index("ID=4"))
                self.assertLess(manifest.index("VALUE=s1"), manifest.index("VALUE=s2"))
                self.assertLess(manifest.index("VALUE=s2"), manifest.index("VALUE=s3"))
                self.assertLess(manifest.index("VALUE=s3"), manifest.index("VALUE=s4"))
    
    def test_global_inflight_limiter(self):
        """Test that global inflight limiter never exceeds max_inflight."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test.json"
            
            # Create dataset with 3 cases, each with 2 sessions
            test_data = [
                {
                    "question_id": f"q{i}",
                    "question": f"Question {i}?",
                    "answer": f"Answer {i}",
                    "question_type": "preferences",
                    "haystack_session_ids": [f"s{i}a", f"s{i}b"],
                    "haystack_dates": ["2024-01-01", "2024-01-02"],
                    "haystack_sessions": [
                        [{"role": "user", "content": f"Session {i}a"}],
                        [{"role": "user", "content": f"Session {i}b"}],
                    ]
                }
                for i in range(3)
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = InflightTrackingProvider()
            
            # Run with workers=3, ingest_workers=2, max_inflight=4
            # This creates potential for: 3 cases * 2 ingest workers * multiple calls = many concurrent
            # But limiter should cap at 4
            # Note: cases_per_category=10 to ensure we process all 3 cases
            config = SemanticSmokeConfig(
                cases_per_category=10, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=3, ingest_workers=2,
                max_inflight=4, abstain_retry=False
            )
            price_card = PriceCard("test", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test", judge_model="test",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Check that max inflight never exceeded limit
            self.assertLessEqual(provider.max_inflight_seen, 4,
                f"Max inflight {provider.max_inflight_seen} exceeded limit 4")
            
            # Should have completed all 3 cases
            self.assertEqual(len(report["rows"]), 3)
    
    def test_serial_vs_parallel_ingestion_modes(self):
        """Test that ingest_workers=1 behaves identically to serial ingestion."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test.json"
            
            test_data = [{
                "question_id": "q1",
                "question": "Test?",
                "answer": "Answer",
                "question_type": "preferences",
                "haystack_session_ids": ["s1", "s2"],
                "haystack_dates": ["2024-01-01", "2024-01-02"],
                "haystack_sessions": [
                    [{"role": "user", "content": "Content 1"}],
                    [{"role": "user", "content": "Content 2"}],
                ]
            }]
            dataset_path.write_text(json.dumps(test_data))
            
            # ingest_workers=1 (should use serial path)
            provider1 = DeterministicProvider(seed=123)
            config1 = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, ingest_workers=1,
                max_inflight=16, abstain_retry=False
            )
            price_card = PriceCard("test", 0.10, 0.50, "2026-10-20")
            
            report1 = run_semantic_smoke(
                provider1, model="test", judge_model="test",
                dataset=dataset_path, config=config1, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # ingest_workers=2 (should use parallel path)
            provider2 = DeterministicProvider(seed=123)
            config2 = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, ingest_workers=2,
                max_inflight=16, abstain_retry=False
            )
            
            report2 = run_semantic_smoke(
                provider2, model="test", judge_model="test",
                dataset=dataset_path, config=config2, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Both should produce identical results
            self.assertEqual(report1["rows"][0]["stored_facts"], report2["rows"][0]["stored_facts"])
            self.assertEqual(report1["rows"][0]["semantic_context"]["answer"],
                           report2["rows"][0]["semantic_context"]["answer"])


if __name__ == "__main__":
    unittest.main()
