import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from threadline.gather_audit import run_gather_audit
from threadline.locomo_eval import ThreadlineConversationCache
from threadline.memory import FactDraft, SemanticMemory
from threadline.runtime import Runtime


FIXTURE = Path(__file__).parent / "fixtures" / "locomo-mini.json"


class RaisingProvider:
    def __init__(self):
        self.calls = 0

    def complete(self, **_kwargs):
        self.calls += 1
        raise AssertionError("offline gather audit must not contact a provider")


class GatherAuditTests(unittest.TestCase):
    def test_cached_audit_is_offline_and_reports_session_recall(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime_dir = Path(temp) / "runtime"
            runtime = Runtime(runtime_dir)
            runtime.create_session("case", {"memory_policy": "typed-fact-hybrid-v2"})
            SemanticMemory(runtime).remember("case", [FactDraft("Ava", "visited", "Hawaii", evidence="Ava visited Hawaii", entity="Ava")],
                source="session:conv-mini-1:S1:chunk:0", observed_at=1, observed_on="2023-03-03")
            db_path = runtime.db_path
            provider = RaisingProvider()
            with patch.object(ThreadlineConversationCache, "open_existing", return_value=SimpleNamespace(db_path=db_path)):
                report = run_gather_audit(dataset=FIXTURE, memory_cache_dir=Path(temp) / "cache",
                    model="fake", cases_per_category=1, categories=(1,), seed=20261006,
                    provider=provider)
            self.assertEqual(report["protocol"]["provider_calls"], 0)
            self.assertGreater(report["summary"]["gather_fired_cases"], 0)
            self.assertTrue(all(len(row["gathered_fact_ids"]) <= 6 for row in report["rows"]))
            self.assertEqual(provider.calls, 0)


if __name__ == "__main__":
    unittest.main()
