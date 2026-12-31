"""Tests for semantic evaluation instrumentation."""

import json
import tempfile
import unittest
from pathlib import Path

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, run_semantic_smoke, _answer_abstained


class FakeInstrumentationProvider:
    """Fake provider for testing instrumentation."""
    def __init__(self):
        self.call_count = 0
    
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        self.call_count += 1
        
        # Return different responses based on system prompt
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
            # Semantic answer - abstains
            return ProviderResult(
                text="The history does not mention whether the user prefers SMS or email.",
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
                text="The user prefers email based on the full history.",
                usage=Usage(1000, 100, 0)
            )


class InstrumentationTests(unittest.TestCase):
    def test_answer_abstained_detection(self):
        """Test that _answer_abstained correctly detects abstention phrases."""
        # Should detect abstention
        self.assertTrue(_answer_abstained("The history does not mention whether..."))
        self.assertTrue(_answer_abstained("There is no information about..."))
        self.assertTrue(_answer_abstained("cannot find any evidence"))
        self.assertTrue(_answer_abstained("The facts do not mention this."))
        
        # Should not detect abstention
        self.assertFalse(_answer_abstained("The user prefers email."))
        self.assertFalse(_answer_abstained("According to the history, the answer is 5."))
        self.assertFalse(_answer_abstained("The team size is mentioned as 4 engineers."))
    
    def test_semantic_context_not_answer(self):
        """Test that semantic_context_rendered stores the context, not the answer."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            # Create test dataset with 1 case
            test_data = [
                {
                    "question_id": "q1",
                    "question": "What is the user's communication preference?",
                    "answer": "Email",
                    "question_type": "preferences",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "I prefer email for notifications"}]
                    ]
                }
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FakeInstrumentationProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, store_context=True,
                abstain_retry=False  # Disable retry to test instrumentation only
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            # Check that we have one row
            self.assertEqual(len(report["rows"]), 1)
            row = report["rows"][0]
            self.assertEqual(set(row["latency_breakdown_ms"]), {"baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer", "retry"})
            self.assertIsInstance(report["summary"]["semantic_abstained_v2"], int)
            self.assertIsInstance(report["summary"]["baseline_abstained_v2"], int)
            self.assertIsInstance(report["summary"]["fallback_retry_fired"], int)
            
            # The answer should be in semantic_context["answer"]
            answer = row["semantic_context"]["answer"]
            self.assertIn("does not mention", answer)  # This is the abstaining answer
            
            # The context should be in semantic_context_rendered (if stored) or just have hash/chars
            # Either way, it should NOT be the same as the answer
            if row["semantic_context_rendered"]:
                # If we stored the full context, verify it's not the answer
                self.assertNotEqual(row["semantic_context_rendered"], answer)
                self.assertIn("MEMORY_EVIDENCE", row["semantic_context_rendered"])
                self.assertIn("NEW_INPUT", row["semantic_context_rendered"])
            else:
                # If we didn't store it, at least verify we have hash/chars
                self.assertIsNotNone(row["semantic_context_hash"])
                self.assertIsNotNone(row["semantic_context_chars"])
            
            # Check that answer_abstained is correctly set
            self.assertTrue(row["answer_abstained"])
            
            # Check that fallback_retry_fired exists (even if False for now)
            self.assertIn("fallback_retry_fired", row)
            self.assertFalse(row["fallback_retry_fired"])
    
    def test_context_hash_from_context_not_answer(self):
        """Test that semantic_context_hash is computed from context, not answer."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            test_data = [
                {
                    "question_id": "q1",
                    "question": "What is the preference?",
                    "answer": "Email",
                    "question_type": "preferences",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "I prefer email"}]
                    ]
                }
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FakeInstrumentationProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, store_context=False,
                abstain_retry=False  # Disable retry to test instrumentation only
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            row = report["rows"][0]
            answer = row["semantic_context"]["answer"]
            
            # If there's a hash, it should be for the context (which is longer than answer)
            # The answer is short, but the context includes MEMORY_EVIDENCE and state
            if row["semantic_context_hash"]:
                # Hash exists, so context was >1000 chars
                # The answer "does not mention..." is ~60 chars, so hash is definitely from context
                self.assertGreater(row["semantic_context_chars"], len(answer))


if __name__ == "__main__":
    unittest.main()
