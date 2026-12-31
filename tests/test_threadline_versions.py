import json
import tempfile
import unittest
from pathlib import Path

from threadline.longmemeval import SYSTEM
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, _prompt_hash, run_semantic_smoke
from threadline.versions import ThreadlineVersions


FIXTURE = Path(__file__).parent / "fixtures" / "threadline-versions-ku.json"


class ThreadlineVersionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(FIXTURE.read_text())

    def apply_group(self, facts, policy="threadline-versions-v1"):
        context = {"facts": [dict(fact) for fact in facts]}
        return ThreadlineVersions(policy).apply(context, facts)

    def test_assert_link_marks_older_fact_and_adds_neighbor(self):
        ledger = [{"id": 1, "subject": "user", "predicate": "city", "value": "Porto", "source": "session:s1:chunk:0", "source_role": "user", "observed_at": 1, "superseded_by": 2}, {"id": 2, "subject": "user", "predicate": "city", "value": "Lisbon", "source": "session:s2:chunk:0", "source_role": "user", "observed_at": 2, "supersedes": 1}]
        context, row = ThreadlineVersions("threadline-versions-links-v1").apply({"facts": [dict(ledger[1])]}, ledger)
        old = next(fact for fact in context["facts"] if fact["id"] == 1)
        self.assertEqual(old["status"], "superseded")
        self.assertEqual(old["superseded_by"], 2)
        self.assertEqual(row["added_fact_ids"], [1])

    def test_dad_and_affe_slots_group_but_negatives_do_not(self):
        for name, expected_old in (("dad", 1), ("affe", 11)):
            _, row = self.apply_group(self.data[name])
            self.assertTrue(any(expected_old in group for group in row["slot_groups"]))
            self.assertIn(expected_old, row["status_flipped_ids"])
        _, row = self.apply_group(self.data["negative"])
        self.assertEqual(row["slot_groups"], [])

    def test_selected_old_slot_pulls_new_value_from_ledger_with_cap(self):
        facts = self.data["dad"]
        context, row = ThreadlineVersions("threadline-versions-v1").apply({"facts": [dict(facts[0])]}, facts)
        self.assertEqual(row["added_fact_ids"], [2])
        rendered = {fact["id"]: fact for fact in context["facts"]}
        self.assertEqual(rendered[1]["status"], "superseded")
        self.assertEqual(rendered[1]["superseded_by"], 2)
        self.assertEqual(rendered[2]["value"], "likes to wake up at 7:30 am on Saturdays")

        limited_context, limited_row = ThreadlineVersions("threadline-versions-v1").apply({"facts": [dict(facts[0])]}, facts, max_added=0)
        self.assertEqual(limited_row["added_fact_ids"], [])
        self.assertEqual(len(limited_context["facts"]), 1)

    def test_links_policy_never_slot_groups(self):
        _, row = self.apply_group(self.data["dad"], "threadline-versions-links-v1")
        self.assertEqual(row["slot_groups"], [])

    def test_default_context_is_identical(self):
        context = {"facts": [{"id": 1, "value": "x"}]}
        actual, row = ThreadlineVersions().apply(context, self.data["dad"])
        self.assertIs(actual, context)
        self.assertEqual(row, {})

    def test_version_hashes_are_pinned(self):
        defaults = ("v3b", "v2", "on", "v1", "show")
        all_on = dict(session_cue="threadline-timewindow-v1", cue_expansion="threadline-cueexpand-v1", retrieval_control="threadline-verify-v1", catalog_depth="threadline-adaptive-v1")
        self.assertEqual(_prompt_hash(*defaults, **all_on), "49cea6c36440d80b")
        self.assertEqual(_prompt_hash(*defaults, **all_on, version_policy="threadline-versions-v1"), "942c08bf48359360")
        self.assertEqual(_prompt_hash(*defaults, version_policy="threadline-versions-links-v1"), "9acffc9543eee3cb")

    def test_fake_provider_prompt_receives_newer_slot_version(self):
        class Provider:
            semantic_user = ""
            extractions = 0
            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    self.extractions += 1
                    value, predicate = ("around 8:30 am on Saturdays", "wake_up_time") if self.extractions == 1 else ("likes to wake up at 7:30 am on Saturdays", "preference")
                    result = json.dumps([{"subject": "user", "predicate": predicate, "value": value, "confidence": 1,
                        "source_role": "user", "operation": "assert"}])
                elif system == FACT_SELECTOR_SYSTEM:
                    result = '{"ids":[1],"premise":"supported","missing":[]}'
                elif "strict benchmark grader" in system:
                    result = "PASS"
                elif system.startswith(SYSTEM):
                    result = "unknown"
                else:
                    self.semantic_user = user
                    result = "8:30"
                return ProviderResult(result, Usage(10, 2))

        item = {"question_id": "ku", "question_type": "knowledge-update", "question": "What time do I prefer to wake up on Saturdays?",
            "answer": "7:30", "question_date": "2024/01/03", "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2024/01/01", "2024/01/02"],
            "haystack_sessions": [[{"role": "user", "content": "I wake up around 8:30 am on Saturdays"}], [{"role": "user", "content": "I like to wake up at 7:30 am on Saturdays"}]]}
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "items.json"; dataset.write_text(json.dumps([item]))
            provider = Provider()
            report = run_semantic_smoke(provider, model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(retrieval="model", version_policy="threadline-versions-v1", abstain_retry=False),
                price_card=PriceCard("fake", 0.1, 0.5, "today"))
        self.assertIn("around 8:30 am on Saturdays", provider.semantic_user)
        self.assertIn("likes to wake up at 7:30 am on Saturdays", provider.semantic_user)
        self.assertIn('"status":"superseded"', provider.semantic_user)
        self.assertEqual(report["rows"][0]["versions"]["added_fact_ids"], [2])
