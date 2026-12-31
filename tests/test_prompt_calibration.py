"""Tests for answer prompt calibration (v3a vs v3b)."""

import json
import tempfile
import unittest
from pathlib import Path

from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import SemanticSmokeConfig, run_semantic_smoke, _get_semantic_prompt


class PromptCalibrationTests(unittest.TestCase):
    def test_v3a_vs_v3b_prompt_text(self):
        """Test that v3a and v3b prompts are different."""
        v3a = _get_semantic_prompt("v3a")
        v3b = _get_semantic_prompt("v3b")
        
        self.assertNotEqual(v3a, v3b)
        self.assertIn("check that every entity", v3a)
        self.assertIn("even if the exact wording or attribute differs", v3b)
    
    def test_paraphrased_answer_with_v3b(self):
        """Test that v3b can answer from paraphrased facts."""
        
        class ParaphrasedProvider:
            def complete(self, *, model: str, system: str, user: str):
                if "Extract durable facts" in system:
                    # Extract fact about "seeing Dr. Smith weekly"
                    return ProviderResult(
                        text='[["user", "schedule", "dr_smith_weekly", "user", "assert", 0, "I see Dr. Smith every week", null, null, "user_state"]]',
                        usage=Usage(100, 50, 0)
                    )
                elif "Select the smallest set" in system:
                    # Selector finds the fact relevant (supported premise)
                    return ProviderResult(
                        text='{"ids": [1], "premise": "supported", "missing": []}',
                        usage=Usage(500, 20, 0)
                    )
                elif "semantic-memory evidence" in system:
                    # With v3b, should answer even though question asks "is Dr. Smith your therapist"
                    # but fact says "see Dr. Smith every week" (paraphrased/different wording)
                    if "exact wording or attribute differs" in system:
                        # v3b prompt - should answer
                        return ProviderResult(
                            text="Yes, I see Dr. Smith every week.",
                            usage=Usage(200, 30, 0)
                        )
                    else:
                        # v3a prompt - might abstain
                        return ProviderResult(
                            text="The history does not mention whether Dr. Smith is your therapist.",
                            usage=Usage(200, 30, 0)
                        )
                elif "JUDGE" in system:
                    # Accept both as potentially correct
                    return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
                else:
                    return ProviderResult(text="Baseline answer.", usage=Usage(1000, 100, 0))
        
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test.json"
            test_data = [{
                "question_id": "paraphrased-q",
                "question": "Is Dr. Smith your therapist?",
                "answer": "Yes, sees Dr. Smith every week",
                "question_type": "preferences",
                "haystack_session_ids": ["s1"],
                "haystack_dates": ["2024-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "I see Dr. Smith every week"}]]
            }]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = ParaphrasedProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, abstain_retry=False,
                answer_prompt="v3b"
            )
            price_card = PriceCard("test", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test", judge_model="test",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            row = report["rows"][0]
            # With v3b, should NOT abstain (answer contains "Dr. Smith")
            self.assertIn("Dr. Smith", row["semantic_context"]["answer"])
            self.assertNotIn("does not mention", row["semantic_context"]["answer"])
    
    def test_false_premise_still_abstains_with_v3b(self):
        """Test that v3b still abstains on false-premise questions."""
        
        class FalsePremiseProvider:
            def complete(self, *, model: str, system: str, user: str):
                if "Extract durable facts" in system:
                    # Extract fact about "tennis" (not "table tennis")
                    return ProviderResult(
                        text='[["user", "preference", "tennis", "user", "assert", 0, "I like tennis", null, null, "preference"]]',
                        usage=Usage(100, 50, 0)
                    )
                elif "Select the smallest set" in system:
                    # Selector marks as unsupported or partial (different entity)
                    return ProviderResult(
                        text='{"ids": [], "premise": "unsupported", "missing": ["table tennis"]}',
                        usage=Usage(500, 20, 0)
                    )
                elif "semantic-memory evidence" in system:
                    # Both v3a and v3b should abstain on false premise
                    return ProviderResult(
                        text="The history does not mention table tennis.",
                        usage=Usage(200, 30, 0)
                    )
                elif "JUDGE" in system:
                    # Abstention is correct for false premise
                    return ProviderResult(text="PASS", usage=Usage(50, 5, 0))
                else:
                    return ProviderResult(text="Baseline answer.", usage=Usage(1000, 100, 0))
        
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "test.json"
            test_data = [{
                "question_id": "false-premise-q",
                "question": "Do you like table tennis?",
                "answer": "No information about table tennis",
                "question_type": "preferences",
                "haystack_session_ids": ["s1"],
                "haystack_dates": ["2024-01-01"],
                "haystack_sessions": [[{"role": "user", "content": "I like tennis"}]]
            }]
            dataset_path.write_text(json.dumps(test_data))
            
            provider = FalsePremiseProvider()
            config = SemanticSmokeConfig(
                cases_per_category=1, cap_usd=10.0, retrieval="model",
                require_independent_judge=False, workers=1, abstain_retry=False,
                answer_prompt="v3b"
            )
            price_card = PriceCard("test", 0.10, 0.50, "2026-10-20")
            
            report = run_semantic_smoke(
                provider, model="test", judge_model="test",
                dataset=dataset_path, config=config, price_card=price_card,
                operator_provider_name="fake"
            )
            
            row = report["rows"][0]
            # With v3b, should still abstain on false premise
            self.assertIn("does not mention", row["semantic_context"]["answer"])


if __name__ == "__main__":
    unittest.main()
