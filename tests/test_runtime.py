import tempfile
import unittest

from threadline.runtime import Runtime, SessionConflictError


class RuntimeTests(unittest.TestCase):
    def test_versioned_commit_rejects_stale_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            self.assertEqual(runtime.create_session("a", {"n": 1}), 1)
            state, version = runtime.read("a")
            self.assertEqual(runtime.commit("a", {"n": 2}, version), 2)
            with self.assertRaises(SessionConflictError):
                runtime.commit("a", state, version)
            self.assertEqual(runtime.read("a")[0], {"n": 2})

    def test_session_creation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a", {"n": 1})
            self.assertEqual(runtime.create_session("a", {"n": 999}), 1)
            self.assertEqual(runtime.read("a")[0], {"n": 1})

    def test_update_creates_supersedes_chain_without_deleting_history(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("test")
            fact1 = runtime.upsert_memory_fact("test", subject="alex", predicate="city", value="Paris", source="session:1", operation="assert")
            fact2 = runtime.upsert_memory_fact("test", subject="alex", predicate="city", value="Berlin", source="session:2", operation="update")
            fact3 = runtime.upsert_memory_fact("test", subject="alex", predicate="city", value="London", source="session:3", operation="update")
            
            # fact1 should be superseded by fact2
            self.assertEqual(fact1["status"], "active")
            facts = runtime.memory_facts("test", include_superseded=True)
            fact1_refreshed = next(f for f in facts if f["id"] == fact1["id"])
            self.assertEqual(fact1_refreshed["status"], "superseded")
            self.assertEqual(fact1_refreshed["superseded_by"], fact2["id"])
            
            # fact2 should be superseded by fact3
            fact2_refreshed = next(f for f in facts if f["id"] == fact2["id"])
            self.assertEqual(fact2_refreshed["status"], "superseded")
            self.assertEqual(fact2_refreshed["superseded_by"], fact3["id"])
            
            # fact3 should be active
            self.assertEqual(fact3["status"], "active")
            
            # Check supersedes links
            self.assertIsNone(fact1.get("supersedes"))
            self.assertEqual(fact2["supersedes"], fact1["id"])
            self.assertEqual(fact3["supersedes"], fact2["id"])
            
            # All three facts should still exist
            self.assertEqual(len(facts), 3)
            
    def test_assert_with_different_value_creates_separate_active_fact(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("test")
            # Preferences are multi-valued, so asserts should NOT link
            fact1 = runtime.upsert_memory_fact("test", subject="alex", predicate="preference", value="email", source="session:1", operation="assert", value_kind="preference")
            fact2 = runtime.upsert_memory_fact("test", subject="alex", predicate="preference", value="slack", source="session:2", operation="assert", value_kind="preference")
            
            # Both should be active and independent (multi-valued slot)
            facts = runtime.memory_facts("test")
            self.assertEqual(len(facts), 2)
            self.assertTrue(all(f["status"] == "active" for f in facts))
            
            # Preferences should NOT be linked (distinct preferences coexist)
            self.assertIsNone(fact1.get("supersedes"))
            self.assertIsNone(fact2.get("supersedes"))
            
    def test_entity_field_allows_distinct_entities_with_same_subject_predicate(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("test")
            fact1 = runtime.upsert_memory_fact("test", subject="tank", predicate="capacity", value="20 gallons", source="session:1", entity="20-gallon tank", operation="assert")
            fact2 = runtime.upsert_memory_fact("test", subject="tank", predicate="capacity", value="30 gallons", source="session:2", entity="30-gallon tank", operation="assert")
            
            # Both should be active because they have different entities
            facts = runtime.memory_facts("test")
            self.assertEqual(len(facts), 2)
            self.assertTrue(all(f["status"] == "active" for f in facts))
            self.assertEqual(fact1["entity"], "20-gallon tank")
            self.assertEqual(fact2["entity"], "30-gallon tank")
