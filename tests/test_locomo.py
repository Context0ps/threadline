import json
import unittest
from pathlib import Path

from threadline.locomo import ThreadlineLoCoMoLoader, locomo_stratified_cases
from threadline.locomo_scoring import ThreadlineLoCoMoScorer, locomo_qa_score


FIXTURE = Path(__file__).parent / "fixtures" / "locomo-mini.json"


class LoCoMoTests(unittest.TestCase):
    def test_loader_renders_sessions_roles_images_and_gold_kinds(self):
        items = ThreadlineLoCoMoLoader().load(FIXTURE)
        self.assertEqual(len(items), 9)
        self.assertEqual(items[0]["question_id"], "conv-mini-1:q0000")
        self.assertEqual(items[0]["question_date"], "2023/07/02 (Sun) 19:40")
        self.assertEqual(len(items[0]["haystack_session_ids"]), 3)
        self.assertEqual(items[0]["haystack_sessions"][0][2]["content"], "Ava: Here's Pepper at the park. [shared image: a photo of a small beagle sitting on grass]")
        self.assertEqual(items[5]["locomo"]["gold_kind"], "abstain")
        self.assertEqual(items[6]["locomo"]["gold_kind"], "explicit")
        self.assertEqual(items[6]["answer"], "No")
        self.assertEqual(items[6]["locomo"]["evidence_session_ids"], ["conv-mini-1:S2", "conv-mini-1:S3"])

    def test_loader_ablation_changes_conversation_hash(self):
        default = ThreadlineLoCoMoLoader().load(FIXTURE)[0]["locomo"]["conversation_hash"]
        mapped = ThreadlineLoCoMoLoader(role_map="a-user-b-assistant").load(FIXTURE)[0]["locomo"]["conversation_hash"]
        no_image = ThreadlineLoCoMoLoader(image_render="none").load(FIXTURE)[0]["locomo"]["conversation_hash"]
        self.assertEqual(default, "d0202de60b219f11fc1eb85dfc5141ebc0e39c0ac12594b845078f3b61d32091")
        self.assertNotEqual(default, mapped)
        self.assertNotEqual(default, no_image)

    def test_sampler_is_deterministic_and_zero_means_all(self):
        items = ThreadlineLoCoMoLoader().load(FIXTURE)
        self.assertEqual(locomo_stratified_cases(items, 0, 20261006), items)
        self.assertEqual(locomo_stratified_cases(items, 1, 20261006), locomo_stratified_cases(items, 1, 20261006))
        self.assertEqual(len(locomo_stratified_cases(items, 1, 20261006)), 5)

    def test_scorer_official_shapes_and_stemmer(self):
        identity = lambda word: word
        self.assertEqual(locomo_qa_score(5, "I have not mentioned that", "", identity), 1.0)
        self.assertEqual(locomo_qa_score(5, "No information in history", "", identity), 0.0)
        self.assertEqual(locomo_qa_score(3, "yes", "yes; details", identity), 1.0)
        self.assertEqual(locomo_qa_score(1, "park visits", "park visits, agility classes", identity), 0.5)
        self.assertEqual(ThreadlineLoCoMoScorer("none").protocol_name, "none")

