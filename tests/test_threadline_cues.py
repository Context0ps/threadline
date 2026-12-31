import hashlib
import unittest
from datetime import date

from threadline.cues import (
    THREADLINE_CUE_EXPANSION_SYSTEM,
    ThreadlineCue,
    ThreadlineTimeWindow,
    rank_sessions_with_cues,
    weighted_bm25_session_ids,
)
from threadline.longmemeval import bm25_session_ids


def item():
    return {
        "question": "Where did I park my vehicle a week ago?",
        "haystack_session_ids": ["s1", "s2", "s3"],
        "haystack_dates": ["2024/01/01", "2024/01/08", "2024/01/12"],
        "haystack_sessions": [
            [{"content": "The car is in the red garage."}],
            [{"content": "I parked the truck at home."}],
            [{"content": "Unrelated conversation."}],
        ],
    }


class ThreadlineCueTests(unittest.TestCase):
    def test_prompt_is_pinned(self):
        self.assertEqual(hashlib.sha256(THREADLINE_CUE_EXPANSION_SYSTEM.encode()).hexdigest(), "9c787c3f952937a42049e8c5b8aa1f0bd16046af1c11549780e98de80beb0d7f")

    def test_time_window_precedence_and_dates(self):
        window = ThreadlineCue.parse_time_window("What happened a week ago yesterday?", "2024/01/15")
        self.assertEqual(window, ThreadlineTimeWindow(date(2024, 1, 6), date(2024, 1, 10), "a week ago"))
        self.assertIsNone(ThreadlineCue.parse_time_window("the last week of August", "2024/01/15"))

    def test_no_cues_matches_existing_bm25(self):
        self.assertEqual(weighted_bm25_session_ids(item(), 3), bm25_session_ids(item(), 3))

    def test_window_reserves_ranked_session_slots(self):
        window = ThreadlineTimeWindow(date(2024, 1, 7), date(2024, 1, 9), "a week ago")
        ids = rank_sessions_with_cues(item(), 2, ranker="bm25-v1", window=window)
        self.assertEqual(ids[0], "s2")

    def test_cue_terms_drop_question_words(self):
        self.assertEqual(ThreadlineCue.cue_terms(["vehicle car", "truck"], "Where is my vehicle?"), ["car", "truck"])
        self.assertIn("car", ThreadlineCue.prefilter_cue_terms(["car park"], "Where is my vehicle?"))
