import tempfile
import unittest

from threadline.memory import FACT_EXTRACTION_SYSTEM, FactDraft, OpenAIFactExtractor, SemanticMemory
from threadline.middleware import ContextMiddleware
from threadline.models import ProviderResult, Usage
from threadline.runtime import Runtime


class MemoryTests(unittest.TestCase):
    def test_fact_update_supersedes_active_value_and_preserves_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime)
            memory.remember("a", [FactDraft("Project Atlas", "Status", "planning")], source="turn-1", observed_at=1)
            replacement = memory.remember(
                "a", [FactDraft("project atlas", "status", "shipping", operation="update")], source="turn-2", observed_at=2,
            )
            self.assertEqual(replacement[0]["status"], "active")
            active = runtime.memory_facts("a")
            self.assertEqual([(fact["value"], fact["status"]) for fact in active], [("shipping", "active")])
            history = runtime.memory_facts("a", include_superseded=True)
            self.assertEqual({fact["status"] for fact in history}, {"active", "superseded"})
            self.assertEqual([event["kind"] for event in runtime.events("a")][-2:], ["memory_fact_recorded", "memory_fact_recorded"])

    def test_recall_prefers_active_matching_fact_and_expands_when_low_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime, initial_limit=1, expanded_limit=4)
            memory.remember("a", [
                FactDraft("alex", "favorite_language", "Python"),
                FactDraft("alex", "project", "Threadline"),
            ], source="turn-1")
            recalled = memory.recall("a", "What is Alex's favorite language?")
            self.assertEqual(recalled.facts[0]["value"], "Python")
            self.assertFalse(recalled.expanded)
            self.assertTrue(memory.recall("a", "unrelated question").expanded)

    def test_middleware_injects_only_retrieved_semantic_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a", {"task": {"name": "demo"}})
            memory = SemanticMemory(runtime)
            memory.remember("a", [FactDraft("alex", "favorite_language", "Python")], source="turn-1")
            frame = ContextMiddleware(runtime, memory=memory).frame("a", "sys", "What language does Alex prefer?")
            self.assertIn('"semantic_memory"', frame.user)
            self.assertIn("Python", frame.user)
            self.assertEqual(runtime.read("a")[0], {"task": {"name": "demo"}})

    def test_fact_source_retains_origin_and_update_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            fact = SemanticMemory(runtime).remember(
                "a", [FactDraft("project", "status", "shipping", source_role="assistant", operation="update")], source="turn-2"
            )[0]
            self.assertIn("role=assistant", fact["source"])
            self.assertIn("operation=update", fact["source"])

    def test_asserted_preferences_and_sessions_stay_coactive(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime)
            memory.remember("a", [FactDraft("alex", "preference", "email updates")], source="session-1", observed_at=10, observed_on="2025-01-01")
            memory.remember("a", [FactDraft("alex", "preference", "sms alerts")], source="session-2", observed_at=20, observed_on="2025-02-01")
            active = runtime.memory_facts("a")
            self.assertEqual({fact["value"] for fact in active}, {"email updates", "sms alerts"})
            self.assertTrue(all(fact["status"] == "active" for fact in active))

    def test_update_replaces_coactive_values_and_keeps_history(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime)
            memory.remember("a", [
                FactDraft("alex", "city", "Paris", observed_on="2024-01-01"),
                FactDraft("alex", "city", "Lyon"),
            ], source="session-1", observed_at=10, observed_on="2024-01-01")
            memory.remember("a", [FactDraft("alex", "city", "Berlin", operation="update")], source="session-2", observed_at=20, observed_on="2025-06-01")
            self.assertEqual([fact["value"] for fact in runtime.memory_facts("a")], ["Berlin"])
            history = {fact["value"]: fact["status"] for fact in runtime.memory_facts("a", include_superseded=True)}
            self.assertEqual(history, {"Paris": "superseded", "Lyon": "superseded", "Berlin": "active"})

    def test_current_query_hides_history_and_temporal_query_returns_it(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime)
            memory.remember("a", [FactDraft("alex", "city", "Paris")], source="session-1", observed_at=1_704_067_200, observed_on="2024-01-01")
            memory.remember("a", [FactDraft("alex", "city", "Berlin", operation="update")], source="session-2", observed_at=1_749_225_600, observed_on="2025-06-01")
            current = memory.recall("a", "Where does Alex live?")
            self.assertEqual([fact["value"] for fact in current.facts], ["Berlin"])
            self.assertEqual(current.strategy, "typed-fact-hybrid-v2")
            previous = memory.recall("a", "Where did Alex live before?")
            self.assertEqual({fact["value"] for fact in previous.facts}, {"Paris", "Berlin"})
            self.assertEqual(previous.strategy, "typed-fact-hybrid-v2-history")

    def test_assistant_evidence_reaches_the_answer_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a", {"task": {}})
            memory = SemanticMemory(runtime)
            memory.remember("a", [FactDraft(
                "launch", "recommendation", "green plan on Tuesday",
                source_role="assistant", evidence="Ship the green launch plan on Tuesday.",
            )], source="session-9", observed_on="2023/05/20 (Sat) 23:59")
            frame = ContextMiddleware(runtime, memory=memory).frame("a", "sys", "What launch plan did you recommend?")
            self.assertIn("green plan on Tuesday", frame.user)
            self.assertIn("Ship the green launch plan on Tuesday.", frame.user)
            self.assertIn("assistant", frame.user)
            self.assertIn("2023/05/20 (Sat) 23:59", frame.user)

    def test_extractor_keeps_assistant_evidence_and_drops_invalid_operations(self):
        class Provider:
            def complete(self, *, model, system, user):
                self.system = system
                return ProviderResult(
                    '[{"subject":"alex","predicate":"recommendation","value":"green plan","confidence":1,'
                    '"source_role":"assistant","operation":"assert","evidence":"Ship the green launch plan on Tuesday."},'
                    '{"subject":"alex","predicate":"note","value":"maybe","operation":"guess"}]',
                    Usage(1, 1),
                )

        provider = Provider()
        drafts, _usage = OpenAIFactExtractor(provider, "fake").extract("ASSISTANT: Ship the green launch plan on Tuesday.")
        self.assertIn("evidence", provider.system)
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].source_role, "assistant")
        self.assertEqual(drafts[0].evidence, "Ship the green launch plan on Tuesday.")
        self.assertIn("'update'", FACT_EXTRACTION_SYSTEM)

    def test_entity_fields_round_trip(self):
        class Provider:
            def complete(self, *, model, system, user):
                return ProviderResult(
                    '[{"subject":"sport","predicate":"played","value":"yes","confidence":1,'
                    '"source_role":"user","operation":"assert","evidence":"I play table tennis.",'
                    '"entity":"table tennis","qualifier":"recreational","value_kind":"user_state"}]',
                    Usage(1, 1),
                )

        drafts, _ = OpenAIFactExtractor(Provider(), "fake").extract("USER: I play table tennis.")
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].entity, "table tennis")
        self.assertEqual(drafts[0].qualifier, "recreational")
        self.assertEqual(drafts[0].value_kind, "user_state")
        
        # Store and retrieve
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("a")
            memory = SemanticMemory(runtime)
            stored = memory.remember("a", drafts, source="session-1")
            self.assertEqual(stored[0]["entity"], "table tennis")
            self.assertEqual(stored[0]["qualifier"], "recreational")
            self.assertEqual(stored[0]["value_kind"], "user_state")
            
    def test_entity_qualifier_parsing_handles_list_format(self):
        class Provider:
            def complete(self, *, model, system, user):
                return ProviderResult(
                    '[{"subject":"tank","predicate":"capacity","value":"30 gallons","confidence":1,'
                    '"source_role":"user","operation":"assert","evidence":"My 30-gallon tank.",'
                    '"entity":"30-gallon tank","qualifier":["home", "aquarium"],"value_kind":"user_state"}]',
                    Usage(1, 1),
                )

        drafts, _ = OpenAIFactExtractor(Provider(), "fake").extract("USER: My 30-gallon tank.")
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].entity, "30-gallon tank")
        self.assertEqual(drafts[0].qualifier, "home, aquarium")
        
    def test_extraction_prompt_instructs_entity_preservation(self):
        self.assertIn("never shorten", FACT_EXTRACTION_SYSTEM)
        self.assertIn("table tennis", FACT_EXTRACTION_SYSTEM)
        self.assertIn("30-gallon tank", FACT_EXTRACTION_SYSTEM)
