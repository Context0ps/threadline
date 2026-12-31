"""Tests for abstention-consistency retry."""

import json
import tempfile
import unittest
from pathlib import Path

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, run_semantic_smoke


class FakeAbstentionProvider:
    """Fake provider that abstains on first semantic answer, then provides answer on retry."""
    def __init__(self):
        self.call_count = 0
        self.semantic_call_count = 0
    
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        self.call_count += 1
        
        if "Extract durable facts" in system:
            # Extraction response
            return ProviderResult(
                text='[["user", "location", "japan", "user", "assert", 0, "going to japan", null, null, "user_state"]]',
                usage=Usage(100, 50, 0)
            )
        elif "Select the smallest set" in system:
            # Selector response - supported premise with 1 fact
            return ProviderResult(
                text='{"ids": [1], "premise": "supported", "missing": []}',
                usage=Usage(500, 20, 0)
            )
        elif "semantic-memory evidence" in system:
            # Semantic answer (uses SEMANTIC_SYSTEM) - abstains first time, answers second time
            self.semantic_call_count += 1
            if self.semantic_call_count == 1:
                # First call: abstain
                return ProviderResult(
                    text="The history does not mention Japan.",
                    usage=Usage(200, 30, 0)
                )
            else:
                # Retry call: provide answer (snippet fallback has the info)
                return ProviderResult(
                    text="The user is going to Japan for two weeks.",
                    usage=Usage(300, 40, 0)
                )
        elif "JUDGE" in system:
            # Judge response - fail abstention, pass real answer
            if "does not mention" in user:
                return ProviderResult(text="FAIL", usage=Usage(50, 5, 0))
            else:
                return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
        else:
            # Baseline answer (uses SYSTEM from longmemeval)
            return ProviderResult(
                text="The user is going to Japan for two weeks according to the history.",
                usage=Usage(1000, 100, 0)
            )


class AbstentionRetryTests(unittest.TestCase):
    def test_abstention_retry_fires_on_supported_premise(self):
        """Test that retry fires when answer abstains with supported premise and >=1 fact."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            # Create test dataset matching the observed failure pattern
            test_data = [
                {
                    "question_id": "19b5f2b3",
                    "question": "How long is the user going to Japan?",
                    "answer": "Two weeks",
                    "question_type": "preferences",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "I'm planning to go to Japan for two weeks"}]
                    ]
                }
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FakeAbstentionProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, abstain_retry=True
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
            
            # Check that abstention was detected
            self.assertTrue(row["answer_abstained"])
            
            # Check that retry fired
            self.assertTrue(row["fallback_retry_fired"])
            
            # Check that premise was supported
            self.assertEqual(row["selector_premise"], "supported")
            
            # Check that we had at least 1 selected fact
            self.assertGreaterEqual(len(row["selected_fact_ids"]), 1)
            
            # Check that initial answer was stored
            self.assertIsNotNone(row["semantic_context"]["initial_answer"])
            self.assertIn("does not mention", row["semantic_context"]["initial_answer"])
            
            # Check that retry answer was stored and is now the final answer
            self.assertIsNotNone(row["semantic_context"]["retry_answer"])
            self.assertEqual(row["semantic_context"]["answer"], row["semantic_context"]["retry_answer"])
            self.assertIn("Japan", row["semantic_context"]["answer"])
            
            # Check that retry tokens are recorded
            self.assertIsNotNone(row["semantic_context"]["retry_input_tokens"])
            self.assertIsNotNone(row["semantic_context"]["retry_output_tokens"])
            
            # Check that the retry answer is different from the initial answer
            # (The judge pass/fail is tested separately; here we just verify retry happened correctly)
            self.assertNotEqual(row["semantic_context"]["answer"], row["semantic_context"]["initial_answer"])
            
            # Check that provider was called twice for semantic answer
            self.assertEqual(provider.semantic_call_count, 2)
    
    def test_no_retry_when_disabled(self):
        """Test that retry does not fire when abstain_retry=False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            test_data = [
                {
                    "question_id": "test1",
                    "question": "Where is the user going?",
                    "answer": "Japan",
                    "question_type": "preferences",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "Going to Japan"}]
                    ]
                }
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FakeAbstentionProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, abstain_retry=False  # Disabled
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            row = report["rows"][0]
            
            # Check that abstention was detected
            self.assertTrue(row["answer_abstained"])
            
            # Check that retry did NOT fire
            self.assertFalse(row["fallback_retry_fired"])
            
            # Check that answer is the original abstaining answer
            self.assertIn("does not mention", row["semantic_context"]["answer"])
            
            # Check that initial_answer and retry_answer are None
            self.assertIsNone(row["semantic_context"]["initial_answer"])
            self.assertIsNone(row["semantic_context"]["retry_answer"])
            
            # Provider should only be called once for semantic answer
            self.assertEqual(provider.semantic_call_count, 1)
    
    def test_no_retry_when_premise_unsupported(self):
        """Test that retry does not fire when premise is unsupported."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test_dataset.json"
            
            test_data = [
                {
                    "question_id": "test2",
                    "question": "Does the user like tennis?",
                    "answer": "No",
                    "question_type": "preferences",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2024-01-01"],
                    "haystack_sessions": [
                        [{"role": "user", "content": "I like basketball"}]
                    ]
                }
            ]
            dataset_path.write_text(json.dumps(test_data))
            
            # Modified provider that returns unsupported premise
            class UnsupportedProvider:
                def __init__(self):
                    self.semantic_call_count = 0
                
                def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
                    if "Extract durable facts" in system:
                        return ProviderResult(
                            text='[["user", "preference", "basketball", "user", "assert", 0, "likes basketball", null, null, "preference"]]',
                            usage=Usage(100, 50, 0)
                        )
                    elif "Select the smallest set" in system:
                        # Unsupported premise
                        return ProviderResult(
                            text='{"ids": [], "premise": "unsupported", "missing": ["tennis"]}',
                            usage=Usage(500, 20, 0)
                        )
                    elif "semantic-memory evidence" in system:
                        self.semantic_call_count += 1
                        return ProviderResult(
                            text="The history does not mention tennis.",
                            usage=Usage(200, 30, 0)
                        )
                    elif "JUDGE" in system:
                        return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
                    else:
                        return ProviderResult(
                            text="The user likes basketball.",
                            usage=Usage(1000, 100, 0)
                        )
            
            provider = UnsupportedProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, abstain_retry=True
            )
            price_card = PriceCard("test-model", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test-model", judge_model="test-model",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            row = report["rows"][0]
            
            # Abstention detected
            self.assertTrue(row["answer_abstained"])
            
            # But premise is unsupported, so no retry
            self.assertEqual(row["selector_premise"], "unsupported")
            self.assertFalse(row["fallback_retry_fired"])
            
            # Provider only called once
            self.assertEqual(provider.semantic_call_count, 1)


if __name__ == "__main__":
    unittest.main()
