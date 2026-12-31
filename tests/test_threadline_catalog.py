import unittest
import json
import re
import tempfile
from pathlib import Path

from threadline.catalog import THREADLINE_CATALOG_TIER1, ThreadlineCatalog
from threadline.longmemeval import SYSTEM
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, run_semantic_smoke


class ThreadlineCatalogTests(unittest.TestCase):
    def test_tier_constant_and_escalation_rule(self):
        self.assertEqual(THREADLINE_CATALOG_TIER1, 60)
        self.assertFalse(ThreadlineCatalog.should_escalate({"premise": "supported", "missing": []}, [1]))
        self.assertTrue(ThreadlineCatalog.should_escalate({"premise": "partial", "missing": []}, [1]))
        self.assertTrue(ThreadlineCatalog.should_escalate({"premise": "supported", "missing": ["detail"]}, [1]))

    def _run_adaptive(self, tier1_premise="supported"):
        class Fake:
            def __init__(self):
                self.select_users = []
            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    session = re.search(r"content (\d+)", user)
                    session_index = session.group(1) if session else "0"
                    facts = [{"subject":"user","predicate":f"note-{session_index}-{i}","value":"tierfact" if session_index == "0" and i == 0 else f"contextnote{i}-{session_index}","confidence":1,"source_role":"user","operation":"assert"} for i in range(15)]
                    return ProviderResult(json.dumps(facts), Usage(10, 2))
                if system == FACT_SELECTOR_SYSTEM:
                    self.select_users.append(user)
                    first = re.search(r"ID=(\d+)", user)
                    number = len(re.findall(r"ID=\d+", user))
                    premise = tier1_premise if number <= 60 else "supported"
                    return ProviderResult(json.dumps({"ids":[int(first.group(1))] if first else [],"premise":premise,"missing":[]}), Usage(2000, 50))
                if "strict benchmark grader" in system:
                    return ProviderResult("PASS", Usage(1, 1))
                if system.startswith(SYSTEM):
                    return ProviderResult("unknown", Usage(10, 1))
                return ProviderResult("tierfact0", Usage(10, 1))
        item = {"question_id":"tier", "question_type":"single-session-user", "question":"TIERME tierfact", "answer":"tierfact0",
            "question_date":"2024/01/01", "haystack_session_ids":[f"s{i}" for i in range(6)],
            "haystack_dates":[f"2024/01/0{i+1}" for i in range(6)],
            "haystack_sessions":[[{"role":"user","content":f"TIERME tierfact content {i}"}] for i in range(6)]}
        fake = Fake()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "items.json"; dataset.write_text(json.dumps([item]))
            report = run_semantic_smoke(fake, model="fake", judge_model="fake", dataset=dataset,
                config=SemanticSmokeConfig(retrieval="model", catalog_depth="threadline-adaptive-v1", abstain_retry=False),
                price_card=PriceCard("fake", .1, .5, "today"))
        return report, fake

    def test_adaptive_tier1_and_escalation_execute(self):
        report, fake = self._run_adaptive()
        self.assertEqual(report["rows"][0]["catalog"], {"strategy":"threadline-rank-adaptive-v1","tier":"tier1","tier1_size":60,"tier2_size":90})
        self.assertEqual(len(fake.select_users), 1)
        self.assertEqual(len(re.findall(r"ID=\d+", fake.select_users[0])), 60)

        report, fake = self._run_adaptive(tier1_premise="partial")
        self.assertEqual(report["rows"][0]["catalog"]["tier"], "escalated")
        self.assertEqual([len(re.findall(r"ID=\d+", user)) for user in fake.select_users], [60, 90])
        self.assertEqual(report["rows"][0]["fact_selection"]["input_tokens"], 4000)
