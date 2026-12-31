"""Keep the pre-v4 fake-provider behavior guarded in the normal test suite."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_golden_rows import generate


def _assert_legacy_equal(test: unittest.TestCase, expected, actual, path: str = "$") -> None:
    """Compare pinned rows exactly, allowing only 1-ulp float noise across CPython versions.

    The fixture was written on Python 3.12. JSON float formatting and the last
    bit of IEEE addition can differ on 3.10 and 3.11 without changing tokens,
    answers, or prompt hashes.
    """
    if isinstance(expected, dict):
        test.assertIsInstance(actual, dict, path)
        test.assertEqual(set(expected), set(actual), path)
        for key in expected:
            _assert_legacy_equal(test, expected[key], actual[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        test.assertIsInstance(actual, list, path)
        test.assertEqual(len(expected), len(actual), path)
        for index, (left, right) in enumerate(zip(expected, actual)):
            _assert_legacy_equal(test, left, right, f"{path}[{index}]")
        return
    if isinstance(expected, float) or isinstance(actual, float):
        test.assertIsInstance(expected, (int, float), path)
        test.assertIsInstance(actual, (int, float), path)
        test.assertAlmostEqual(float(expected), float(actual), places=15, msg=path)
        return
    test.assertEqual(expected, actual, path)


class GoldenRowsTests(unittest.TestCase):
    def test_legacy_rows_match_pinned_fixture(self):
        fixture = Path(__file__).parent / "fixtures" / "golden-rows-ea42db8.json"
        pinned = json.loads(fixture.read_text())
        _assert_legacy_equal(self, pinned, generate())


if __name__ == "__main__":
    unittest.main()
