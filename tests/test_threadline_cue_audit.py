import json
import tempfile
import unittest
from pathlib import Path

from threadline.cues import threadline_cue_audit


class CueAuditTests(unittest.TestCase):
    def test_offline_audit_uses_gold_only_for_diagnostics_and_manual_cues(self):
        items = [
            {"question_id": "t1", "question_type": "time", "question": "What did I do a week ago?", "question_date": "2024/01/15", "answer_session_ids": ["s5"],
             "haystack_session_ids": [f"s{i}" for i in range(1, 7)], "haystack_dates": ["2024/01/14", "2024/01/13", "2024/01/12", "2024/01/11", "2024/01/08", "2024/01/01"],
             "haystack_sessions": [[{"role": "user", "content": f"ordinary session {i}"}] for i in range(1, 7)]},
            {"question_id": "c1", "question_type": "topic", "question": "Tell me about transport", "question_date": None, "answer_session_ids": ["c2"],
             "haystack_session_ids": [f"c{i}" for i in range(1, 7)], "haystack_dates": ["2024/01/01"] * 6,
             "haystack_sessions": [[{"role": "user", "content": text}] for text in ("quiet", "vehicle", "plain", "calm", "none", "other")]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "cases.json"; dataset.write_text(json.dumps(items))
            cue_file = Path(directory) / "cues.json"; cue_file.write_text(json.dumps({"c1": ["car"]}))
            report = threadline_cue_audit(dataset, benchmark="longmemeval", cases_per_category=10, seed=20261006, limit=2, session_cue="threadline-timewindow-v1")
            self.assertEqual(report["protocol"]["provider_calls"], 0)
            self.assertEqual(report["summary"]["cases"], 2)
            manual = threadline_cue_audit(dataset, benchmark="longmemeval", cases_per_category=10, seed=20261006, limit=2, session_cue="none", cues_file=cue_file)
            self.assertEqual(manual["protocol"]["provider_calls"], 0)
            self.assertEqual(manual["summary"]["fired"], 1)


if __name__ == "__main__":
    unittest.main()
