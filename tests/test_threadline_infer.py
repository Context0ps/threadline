import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from threadline.locomo import ThreadlineLoCoMoLoader
from threadline.locomo_eval import _locomo_prompt_hash
from threadline.longmemeval import SYSTEM
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import (
    FACT_SELECTOR_SYSTEM, THREADLINE_INFER_V1, SemanticSmokeConfig, _answer_system,
    _prompt_hash, _validate_mechanism_config, run_semantic_smoke,
)


class ThreadlineInferenceTests(unittest.TestCase):
    def test_policy_text_is_pinned_and_excludes_fixture_specific_terms(self):
        self.assertEqual(hashlib.sha256(THREADLINE_INFER_V1.encode()).hexdigest(),
            "7f5db8ae822ae23b1b083c7b6e68e745caec150dab7c984324fbd342a95744cd")
        for value in ("football", "baseball", "Shinjuku", "Harajuku", "Fort Wayne", "Indiana", "Talkeetna", "Alaska", "Sapiens", "iPad"):
            self.assertNotIn(value.casefold(), THREADLINE_INFER_V1.casefold())

    def test_default_prompt_and_inference_prompt_assembly(self):
        config = SemanticSmokeConfig(retrieval="model", answer_prompt="v3b")
        self.assertEqual(_answer_system(config), """You answer questions using only the supplied semantic-memory evidence.
Each fact has a date, role, status, value, and evidence quote. Facts may form dated chains showing value history (e.g., v1 (2023-05-02) -> v2 (2023-08-10)).

When the evidence supports answering the question's subject (even if the exact wording or attribute differs), provide the answer from the evidence.
Only abstain if no selected fact or snippet bears on the question's subject.

Preserve false-premise abstention: if the question asks about a distinctly different entity than what the evidence describes (e.g., question asks about 30-gallon tank but evidence only mentions 20-gallon tank, or question asks about table tennis but evidence only mentions tennis), say the history does not mention it and stop.

If the evidence has conflicting values for the time asked about, state both with their dates.
When the question asks about a time not established in the evidence, say so.
Answer from the chain entry that matches the asked time; if the question does not specify a time, use the latest active fact.

Be concise and do not explain your reasoning.""")
        inferred = SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", answer_inference="threadline-infer-v1")
        self.assertEqual(_answer_system(inferred), _answer_system(config) + "\n\n" + THREADLINE_INFER_V1)

    def test_all_registered_prompt_hashes(self):
        defaults = ("v3b", "v2", "on", "v1", "show")
        all_on = dict(session_cue="threadline-timewindow-v1", cue_expansion="threadline-cueexpand-v1",
            retrieval_control="threadline-verify-v1", catalog_depth="threadline-adaptive-v1", version_policy="threadline-versions-v1")
        self.assertEqual(_prompt_hash(*defaults, **all_on), "942c08bf48359360")
        self.assertEqual(_prompt_hash(*defaults, **all_on, answer_inference="threadline-infer-v1"), "82c16367e2a7f58b")
        self.assertEqual(_prompt_hash(*defaults, **all_on, answer_inference="threadline-infer-v1", entity_gather="threadline-hub-gather-v1"), "117a516cea0311ed")
        self.assertEqual(_prompt_hash(*defaults, **all_on, entity_gather="threadline-hub-gather-v1"), "37d63e6ecbb7ba7c")
        self.assertEqual(_prompt_hash(*defaults, answer_inference="threadline-infer-v1"), "7809a70d7c539b10")
        config = SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", **all_on)
        self.assertEqual(_locomo_prompt_hash(config, ThreadlineLoCoMoLoader()), "8c77ca8fc48a8103")
        self.assertEqual(_locomo_prompt_hash(SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", **all_on,
            answer_inference="threadline-infer-v1"), ThreadlineLoCoMoLoader()), "8ea4d1540d208f9e")
        self.assertEqual(_locomo_prompt_hash(SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", **all_on,
            answer_inference="threadline-infer-v1", entity_gather="threadline-hub-gather-v1"), ThreadlineLoCoMoLoader()), "0406147df70bd6b5")
        self.assertEqual(_locomo_prompt_hash(SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", **all_on,
            entity_gather="threadline-hub-gather-v1"), ThreadlineLoCoMoLoader()), "1d0b99d8b4c77bf6")

    def test_inference_combination_is_restricted(self):
        for config in (
            SemanticSmokeConfig(retrieval="model", answer_prompt="v3a", answer_inference="threadline-infer-v1"),
            SemanticSmokeConfig(retrieval="lexical", answer_prompt="v3b", answer_inference="threadline-infer-v1"),
        ):
            with self.assertRaises(ValueError):
                _validate_mechanism_config(config)

    def test_inference_policy_reaches_primary_and_retry_answer_prompts(self):
        class Fake:
            answer_systems = []
            answer_users = []
            extractions = 0
            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    self.extractions += 1
                    value = "hiked near Tacoma" if self.extractions == 1 else "camped at Lake Quinault"
                    return ProviderResult(json.dumps([{"subject":"user", "predicate":"activity", "value":value,
                        "confidence":1, "source_role":"user", "operation":"assert", "entity":"user", "evidence":value}]), Usage(20, 5))
                if system == FACT_SELECTOR_SYSTEM:
                    return ProviderResult('{"ids":[1],"premise":"supported","missing":[]}', Usage(50, 3))
                if "strict benchmark grader" in system:
                    return ProviderResult("PASS", Usage(10, 1))
                if system.startswith(SYSTEM):
                    return ProviderResult("unknown", Usage(100, 3))
                self.answer_systems.append(system)
                self.answer_users.append(user)
                return ProviderResult("The history does not mention the state.", Usage(40, 4))

        item = {"question_id":"infer-retry", "question_type":"single-session-user", "question":"What state did I hike in?",
            "answer":"Washington", "question_date":"2024/03/12", "haystack_session_ids":["s1", "s2"],
            "haystack_dates":["2024/03/01", "2024/03/02"], "haystack_sessions":[
                [{"role":"user", "content":"I hiked near Tacoma"}], [{"role":"user", "content":"I camped at Lake Quinault"}]]}
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "items.json"; dataset.write_text(json.dumps([item]))
            fake = Fake()
            run_semantic_smoke(fake, model="fake", judge_model="judge", dataset=dataset,
                config=SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", answer_inference="threadline-infer-v1"),
                price_card=PriceCard("fake", .05, .25, "test"), judge_price_card=PriceCard("judge", 5, 25, "test"))
        self.assertEqual(len(fake.answer_systems), 2)
        for system in fake.answer_systems:
            self.assertTrue(system.startswith(_answer_system(SemanticSmokeConfig(retrieval="model", answer_prompt="v3b", answer_inference="threadline-infer-v1"))))
            self.assertTrue(system.endswith("QUESTION_DATE: 2024/03/12"))
        self.assertIn("hiked near Tacoma", fake.answer_users[0])


if __name__ == "__main__":
    unittest.main()
