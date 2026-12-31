import tempfile
import unittest

from threadline.evals import EvalCase, run_baseline_case, run_harness_case
from threadline.middleware import ContextMiddleware
from threadline.models import ProviderResult, Usage
from threadline.reporting import summary
from threadline.runtime import Runtime


class CountingProvider:
    def complete(self, *, model, system, user):
        return ProviderResult("ok", Usage(input_tokens=len(system + user), output_tokens=1))


class EvalTests(unittest.TestCase):
    def test_same_cases_can_compare_baseline_and_harness(self):
        case = EvalCase(
            "case",
            "sys",
            tuple(f"event-{index}-" + "x" * 200 for index in range(3)),
            {"fact": "x"},
            lambda text: text == "ok",
        )
        provider = CountingProvider()
        baseline = run_baseline_case(provider, "fake", case)
        with tempfile.TemporaryDirectory() as directory:
            harness = run_harness_case(ContextMiddleware(Runtime(directory)), provider, "fake", case)
        self.assertEqual(summary(baseline)["success_rate"], 1.0)
        self.assertEqual(summary(harness)["success_rate"], 1.0)
        self.assertGreater(summary(baseline)["input_tokens"], summary(harness)["input_tokens"])
