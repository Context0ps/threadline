import unittest

from threadline.policy import ContextBudgetExceeded, ContextPolicy


class PolicyTests(unittest.TestCase):
    def test_redacts_sensitive_values_and_compacts_json(self):
        output = ContextPolicy().render_state({"password": "nope", "nested": {"token": "nope"}})
        self.assertNotIn("nope", output)
        self.assertNotIn(" ", output)

    def test_enforces_state_budget(self):
        with self.assertRaises(ContextBudgetExceeded):
            ContextPolicy(max_state_chars=10).render_state({"big": "x" * 30})
