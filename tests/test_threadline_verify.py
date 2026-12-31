import unittest
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

from threadline.longmemeval import SYSTEM
from threadline.memory import FACT_EXTRACTION_SYSTEM
from threadline.models import ProviderResult, Usage
from threadline.reporting import PriceCard
from threadline.semantic_eval import FACT_SELECTOR_SYSTEM, SemanticSmokeConfig, run_semantic_smoke
from threadline.verify import THREADLINE_VERIFY_EXTRA_SESSIONS, THREADLINE_VERIFY_SELECTOR_BUDGET, ThreadlineVerify


class ThreadlineVerifyTests(unittest.TestCase):
    def test_bounds_and_trigger(self):
        self.assertEqual(THREADLINE_VERIFY_EXTRA_SESSIONS, 2)
        self.assertEqual(THREADLINE_VERIFY_SELECTOR_BUDGET, 40_000)
        self.assertEqual(ThreadlineVerify.should_run({"premise": "partial", "missing": ["where"]}, 100), (True, "completed"))
        self.assertEqual(ThreadlineVerify.should_run({"premise": "supported", "missing": ["where"]}, 100), (False, "premise_supported"))
        self.assertEqual(ThreadlineVerify.should_run({"premise": "partial", "missing": ["where"]}, 20_001), (False, "budget"))

    def test_accept_rule(self):
        self.assertTrue(ThreadlineVerify.accept({"premise": "partial"}, {"premise": "supported"}, [1], [1]))
        self.assertTrue(ThreadlineVerify.accept({"premise": "partial"}, {"premise": "partial"}, [1], [2]))
        self.assertFalse(ThreadlineVerify.accept({"premise": "supported"}, {"premise": "partial"}, [1], [2]))

    def _run(self, item, *, retrieval="lazy", round2_premise="supported", budget=None):
        class Fake:
            def __init__(self):
                self.calls = {"extract": 0, "select": 0, "baseline": 0, "answer": 0, "judge": 0}
            def complete(self, *, model, system, user):
                if system == FACT_EXTRACTION_SYSTEM:
                    self.calls["extract"] += 1
                    marker = re.search(r"ROUNDTWOFACT", user)
                    value = "ROUNDTWOFACT vehicle" if marker else "buy note"
                    text = json.dumps([{"subject":"user","predicate":"note","value":value,"confidence":1,"source_role":"user","operation":"assert"}])
                    return ProviderResult(text, Usage(1000, 500))
                if system == FACT_SELECTOR_SYSTEM:
                    self.calls["select"] += 1
                    first = re.search(r"ID=(\d+)", user)
                    if "VERIFYME" in user and "ROUNDTWOFACT" in user:
                        premise, missing = round2_premise, []
                    elif "VERIFYME" in user:
                        premise, missing = "partial", ["vehicle"]
                    else:
                        premise, missing = "supported", []
                    return ProviderResult(json.dumps({"ids":[int(first.group(1))] if first else [],"premise":premise,"missing":missing}), Usage(2000, 50))
                if "strict benchmark grader" in system:
                    self.calls["judge"] += 1
                    match = re.search(r"REFERENCE:\\n(.*?)\\n\\nCANDIDATE:\\n(.*?)\\n", user, re.S)
                    return ProviderResult("PASS" if match and match.group(1).split()[0].casefold() in match.group(2).casefold() else "FAIL", Usage(100, 2))
                if system.startswith(SYSTEM):
                    self.calls["baseline"] += 1
                    return ProviderResult("unknown", Usage(5000, 10))
                self.calls["answer"] += 1
                return ProviderResult("vehicle", Usage(800, 10))
        provider = Fake()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "items.json"
            dataset.write_text(json.dumps([item]))
            config = SemanticSmokeConfig(retrieval="model", ingest_policy=retrieval,
                retrieval_control="threadline-verify-v1", abstain_retry=False)
            budget_patch = patch("threadline.verify.THREADLINE_VERIFY_SELECTOR_BUDGET", budget) if budget is not None else patch("threadline.verify.THREADLINE_VERIFY_SELECTOR_BUDGET", THREADLINE_VERIFY_SELECTOR_BUDGET)
            with budget_patch:
                report = run_semantic_smoke(provider, model="fake", judge_model="fake", dataset=dataset,
                    config=config, price_card=PriceCard("fake", .1, .5, "today"),
                    judge_price_card=PriceCard("fake", 10, 50, "today"))
        return report, provider

    def _verify_item(self, *, marker=True, question_type="multi-session"):
        contents = [f"I buy item {index}." for index in range(1, 9)] + ["The weather was mild."]
        if marker:
            contents.append("I got a shiny ROUNDTWOFACT vehicle.")
        else:
            contents.append("A quiet afternoon outside.")
        return {"question_id":"verify-1", "question_type":question_type,
            "question":"VERIFYME what did I buy?", "answer":"vehicle", "question_date":"2024/01/11",
            "haystack_session_ids":[f"s{i}" for i in range(1, 11)],
            "haystack_dates":[f"2024/01/{i:02d}" for i in range(1, 11)],
            "haystack_sessions":[[{"role":"user","content":content}] for content in contents]}

    def test_verify_fires_and_accepts_newly_retrieved_session(self):
        from threadline.longmemeval import lexical_session_ids
        item = self._verify_item()
        self.assertNotIn("s10", lexical_session_ids(item, 8, ranker="bm25-v1"))
        self.assertEqual(lexical_session_ids({**item,"question":item["question"]+" vehicle"},10,ranker="bm25-v1")[0],"s10")
        report, fake = self._run(item)
        row = report["rows"][0]
        self.assertTrue(row["verify"]["round2_fired"])
        self.assertEqual(row["verify"]["stop_reason"], "completed")
        self.assertIn("vehicle", row["verify"]["round2_query_terms"])
        self.assertEqual(row["verify"]["round2_sessions"], ["s10"])
        self.assertEqual(row["verify"]["round2_premise"], "supported")
        self.assertTrue(row["verify"]["round2_accepted"])
        self.assertEqual(row["selector_premise"], "supported")
        self.assertIn("s10", row["lazy_ingested_sessions"])
        self.assertEqual(fake.calls["select"], 2)

    def test_verify_rejects_worse_second_pass_and_obeys_budget(self):
        report, fake = self._run(self._verify_item(), round2_premise="unsupported")
        row = report["rows"][0]
        self.assertFalse(row["verify"]["round2_accepted"])
        self.assertEqual(row["selector_premise"], "partial")
        self.assertEqual(fake.calls["select"], 2)
        report, fake = self._run(self._verify_item(), budget=3999)
        self.assertEqual(report["rows"][0]["verify"]["stop_reason"], "budget")
        self.assertEqual(fake.calls["select"], 1)

    def test_verify_eager_reselects_without_ingesting_sessions(self):
        report, fake = self._run(self._verify_item(marker=False), retrieval="eager")
        row = report["rows"][0]
        self.assertTrue(row["verify"]["round2_fired"])
        self.assertEqual(row["verify"]["round2_sessions"], [])
        self.assertEqual(fake.calls["select"], 2)
