import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadline.longmemeval import SmokeConfig, expand_session_ids, lexical_packet, lexical_session_ids, parse_selected_ids, selected_session_packet, stratified_cases


def test_stratified_cases_selects_each_category():
    rows = [
        {"question_id": "a", "question_type": "single-session-user"},
        {"question_id": "b_abs", "question_type": "single-session-user"},
        {"question_id": "c", "question_type": "knowledge-update"},
        {"question_id": "d", "question_type": "knowledge-update"},
    ]
    selected = stratified_cases(rows, SmokeConfig(cases_per_category=1, seed=1))
    assert {row["question_id"] for row in selected} == {"a", "b_abs", "c"} or {row["question_id"] for row in selected} == {"a", "b_abs", "d"}


def test_lexical_selector_is_question_driven_and_label_free():
    item = {"question": "Where is the green project launch plan?", "haystack_session_ids": ["old", "match"], "haystack_sessions": [[{"content": "I bought coffee."}], [{"content": "The green project launch plan is in the shared folder."}]]}
    assert lexical_session_ids(item, 1) == ["match"]


def test_lexical_packet_respects_character_budget():
    item = {"question": "Where is the green project launch plan?", "haystack_session_ids": ["old", "match"], "haystack_dates": ["2025-01-01", "2025-01-02"], "haystack_sessions": [[{"role": "user", "content": "x" * 1000}], [{"role": "assistant", "content": "green project launch plan " + "x" * 1000}]]}
    _, packet = lexical_packet(item, 2, 300)
    assert len(packet) <= 300
    assert "green project" in packet


def test_model_selected_ids_cannot_escape_candidate_set():
    ids, meta = parse_selected_ids('["keep", "unknown", "keep"]', {"keep", "also"}, 8)
    assert ids == ["keep"]
    assert meta["premise"] == "unknown"  # Legacy array format doesn't provide premise


def test_selected_session_packet_keeps_complete_sessions_in_chronological_order():
    item = {
        "haystack_session_ids": ["old", "new"],
        "haystack_dates": ["2025-01-01", "2025-02-01"],
        "haystack_sessions": [
            [{"role": "user", "content": "old fact"}],
            [{"role": "assistant", "content": "new fact"}],
        ],
    }
    packet = selected_session_packet(item, ["new", "old"], 1_000)
    assert packet.index("old fact") < packet.index("new fact")


def test_selected_session_packet_never_splits_or_exceeds_budget():
    item = {
        "haystack_session_ids": ["large", "small"],
        "haystack_dates": ["2025-01-01", "2025-02-01"],
        "haystack_sessions": [
            [{"role": "user", "content": "x" * 500}],
            [{"role": "assistant", "content": "kept"}],
        ],
    }
    packet = selected_session_packet(item, ["large", "small"], 100)
    assert len(packet) <= 100
    assert "kept" in packet and "x" not in packet


def test_expansion_preserves_model_choice_then_adds_lexical_candidates():
    item = {
        "question": "Where is the plan?",
        "haystack_session_ids": ["unrelated", "lexical-match", "model-pick"],
        "haystack_sessions": [
            [{"content": "Coffee."}],
            [{"content": "The plan is in the shared folder."}],
            [{"content": "A separate clue."}],
        ],
    }
    expanded = expand_session_ids(item, ["model-pick"], minimum=2, maximum=3)
    assert expanded == ["model-pick", "lexical-match"]


def test_bm25_ranker_stems_painting_and_ignores_generic_chat_words():
    item = {
        "question": "I've been feeling stuck with my paintings. How can I find new inspiration?",
        "haystack_session_ids": ["generic-1", "generic-2", "generic-3", "generic-4", "painting"],
        "haystack_dates": ["2025-01-01"] * 5,
        "haystack_sessions": [
            [{"role": "user", "content": "Any new ideas? How can you help me?"}],
            [{"role": "user", "content": "I've been looking for any new ideas."}],
            [{"role": "user", "content": "Can you give me ideas for something new?"}],
            [{"role": "user", "content": "How can I find any ideas lately?"}],
            [{"role": "user", "content": "Painting flowers after online art tutorials gives me inspiration."}],
        ],
    }
    assert "painting" not in lexical_session_ids(item, 4, ranker="overlap-v1")
    assert lexical_session_ids(item, 1, ranker="bm25-v1") == ["painting"]
    assert lexical_session_ids(item, 5, ranker="bm25-v1") == lexical_session_ids(item, 5, ranker="bm25-v1")
    _, packet = lexical_packet(item, 1, 2_000, ranker="bm25-v1")
    assert "Painting flowers" in packet


def test_bm25_ranker_breaks_ties_by_recency():
    item = {
        "question": "Where is the launch plan?",
        "haystack_session_ids": ["older", "newer"],
        "haystack_sessions": [
            [{"content": "The launch plan is in the folder."}],
            [{"content": "The launch plan is in the folder."}],
        ],
    }
    assert lexical_session_ids(item, 2, ranker="bm25-v1") == ["newer", "older"]
