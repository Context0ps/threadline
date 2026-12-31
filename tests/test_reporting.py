import unittest

from threadline.reporting import semantic_cost_projection


class ReportingTests(unittest.TestCase):
    def test_semantic_cost_projection_separates_setup_and_recurring_cost(self):
        report = {
            "protocol": {"price_card": {"model": "test", "input_per_million_usd": 1.0, "output_per_million_usd": 0.0, "effective_date": "today"}},
            "rows": [{
                "baseline": {"input_tokens": 100, "output_tokens": 0},
                "ingestion": {"input_tokens": 300, "output_tokens": 0},
                "fact_selection": {"input_tokens": 10, "output_tokens": 0},
                "semantic_context": {"input_tokens": 10, "output_tokens": 0},
            }],
        }
        projection = semantic_cost_projection(report, volumes=(1, 4))
        self.assertAlmostEqual(projection["baseline_per_answer_usd"], 0.0001)
        self.assertAlmostEqual(projection["one_time_ingestion_usd"], 0.0003)
        self.assertAlmostEqual(projection["break_even_answers"], 3.75)
        self.assertGreater(projection["projections"][1]["savings_usd"], 0)
