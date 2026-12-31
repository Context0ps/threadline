import json
import re
import tempfile
import unittest
from pathlib import Path

from threadline.gather import ThreadlineGather
from threadline.longmemeval import SYSTEM
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, run_semantic_smoke
from threadline.store import ThreadlineHub


def fact(fid, subject, predicate, value, status="active", observed_at=0):
    return {"id": fid, "subject": subject, "predicate": predicate, "value": value,
        "entity": subject, "evidence": value, "status": status, "observed_at": observed_at,
        "source": f"session:s{fid}:chunk:0"}


class ThreadlineGatherTests(unittest.TestCase):
    def setUp(self):
        self.gatherer = ThreadlineGather()

    def test_shape_detection_and_nonmatches(self):
        cases = {
            "How many pottery classes did Rhea attend?": "count",
            "How often did Rhea hike?": "count",
            "What pottery-related events has Rhea attended?": "list",
            "List all sports Rhea played": "list",
            "What has Rhea and Tomas tried?": "actions",
            "Rhea and Tomas": "multi_entity",
            "How was Rhea's trip?": "opinion",
            "When did Rhea move?": None,
            "What state did Rhea visit in 2021?": None,
            "How many days ago did I start?": None,
        }
        for question, shape in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self.gatherer.detect(question), shape)

    def test_gathers_topic_facts_caps_multi_entity_and_deterministic_order(self):
        facts = [
            fact(1, "Rhea", "attended", "pottery class", observed_at=2),
            fact(2, "Rhea", "attended", "pottery sale", observed_at=3),
            fact(3, "Rhea", "did", "hike near the lake", observed_at=1),
        ]
        hub = ThreadlineHub.build(facts)
        gathered = self.gatherer.gather("What pottery-related events has Rhea attended?", facts, hub)
        self.assertEqual(gathered["shape"], "list")
        self.assertEqual(gathered["candidate_ids"], [1, 2])
        self.assertEqual([row["id"] for row in gathered["facts"]], [1, 2])
        shuffle = self.gatherer.gather("What pottery-related events has Rhea attended?", list(reversed(facts)), hub)
        self.assertEqual(gathered["candidate_ids"], shuffle["candidate_ids"])

        many = [fact(i, who, "injury", f"{who} had a {kind} injury", observed_at=i)
            for i, (who, kind) in enumerate([(name, f"injury{i}") for name in ("Rhea", "Tomas") for i in range(5)], 1)]
        multi = self.gatherer.gather("What injuries did Rhea and Tomas have?", many, ThreadlineHub.build(many))
        self.assertLessEqual(len(multi["facts"]), 6)
        per_person = {name: 0 for name in ("rhea", "tomas")}
        for row in multi["facts"]:
            per_person[row["subject"].casefold()] += 1
        self.assertTrue(all(value <= 3 for value in per_person.values()))

    def test_first_person_only_gathers_user_and_excludes_superseded(self):
        facts = [fact(1, "user", "plants", "bought three plants"),
            fact(2, "Mira", "plants", "bought five plants"),
            fact(3, "user", "plants", "bought one plant", status="superseded")]
        gathered = self.gatherer.gather("How many plants did I buy?", facts, ThreadlineHub.build(facts))
        self.assertEqual(gathered["keys"], ["user"])
        self.assertEqual([row["id"] for row in gathered["facts"]], [1])

    def test_false_premise_has_no_gather_candidates(self):
        facts = [fact(1, "user", "bought", "two tennis rackets")]
        gathered = self.gatherer.gather("How many golf clubs did I buy?", facts, ThreadlineHub.build(facts))
        self.assertEqual(gathered["facts"], [])
        self.assertEqual(gathered["candidate_ids"], [])

    def test_opt_in_row_and_injected_context_use_fake_provider_only(self):
        evidence = "Rhea attended a pottery class and later attended a pottery sale."
        class Fake:
            answer_system = ""
            answer_user = ""
            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    return ProviderResult(json.dumps([
                        {"subject":"Rhea", "predicate":"attended", "value":"pottery class and pottery sale", "confidence":1, "source_role":"user", "operation":"assert", "entity":"Rhea", "evidence":evidence},
                        {"subject":"Rhea", "predicate":"activity", "value":"hiked near the lake", "confidence":1, "source_role":"user", "operation":"assert", "entity":"Rhea", "evidence":"Rhea hiked near the lake."},
                    ]), Usage(20, 10))
                if system == FACT_SELECTOR_SYSTEM:
                    return ProviderResult('{"ids":[2],"premise":"partial","missing":[]}', Usage(20, 3))
                if "strict benchmark grader" in system:
                    return ProviderResult("PASS", Usage(10, 1))
                if system.startswith(SYSTEM):
                    return ProviderResult("The history does not mention it.", Usage(100, 3))
                self.answer_system, self.answer_user = system, user
                return ProviderResult("Two pottery events: a class and a sale.", Usage(50, 4))

        item = {"question_id":"gather-live-wire", "question_type":"single-session-user",
            "question":"What pottery-related events has Rhea attended?", "answer":"a pottery class and a pottery sale",
            "question_date":"2024/01/02", "haystack_session_ids":["s1"], "haystack_dates":["2024/01/01"],
            "haystack_sessions":[[{"role":"user", "content":evidence}]]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.json"; path.write_text(json.dumps([item]))
            fake = Fake()
            report = run_semantic_smoke(fake, model="fake", judge_model="judge", dataset=path,
                config=SemanticSmokeConfig(retrieval="model", entity_gather="threadline-hub-gather-v1", abstain_retry=False),
                price_card=PriceCard("fake", .05, .25, "test"), judge_price_card=PriceCard("judge", 5, 25, "test"))
        row = report["rows"][0]
        self.assertIn("gather", row)
        self.assertEqual(row["gather"]["shape"], "list")
        self.assertTrue(row["gather"]["injected_ids"])
        self.assertEqual(row["gather"]["added_ids"], [1])
        self.assertIn("pottery", fake.answer_user.lower())


if __name__ == "__main__":
    unittest.main()
