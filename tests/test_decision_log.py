"""Decision-log anchors are durable protocol documentation."""

from pathlib import Path
import unittest


class DecisionLogTests(unittest.TestCase):
    def test_required_spec_headings_are_present_once_and_ordered(self):
        doc = (Path(__file__).parents[1] / "docs" / "evaluation-protocol.md").read_text()
        headings = (
            "### Threadline v4: pipeline and store refactor (2026-10-23)",
            "### LoCoMo second benchmark (2026-10-23)",
            "### M1 session time-window cue (2026-10-23)",
            "### M2 cue expansion (2026-10-23)",
            "### M3 bounded verify loop (2026-10-23)",
            "### M4 adaptive catalog depth (2026-10-23)",
            "### --estimate-only honours --seed (2026-10-23)",
        )
        for heading in headings:
            self.assertEqual(doc.count(heading), 1, heading)
        self.assertLess(doc.index("## LoCoMo study"), doc.index("## Decision log"))
        self.assertGreater(doc.index("### Recommended 7-case rerun command"), doc.index(headings[-1]))


if __name__ == "__main__":
    unittest.main()
