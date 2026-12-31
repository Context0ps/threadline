"""Deterministic and model-assisted retrieval cues for Threadline.

The deterministic pieces in this module deliberately share LongMemEval's
transparent tokenizer and session representation.  That keeps the cue layer
auditable and makes a disabled cue configuration exactly equivalent to the
existing ranker.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Iterable

from threadline.longmemeval import _rank_tokens, bm25_session_ids, lexical_session_ids
from threadline.models import Usage


THREADLINE_CUE_EXPANSION_SYSTEM = """You generate search cues for finding where a topic came up in a person's past conversations. You never answer the question.
Return JSON only, in this shape: {"cues": ["...", "..."]}
Rules:
- At most 12 cues, each 1 to 3 words.
- Include synonyms, more specific terms, more general terms, and the everyday words a person would likely have used when the information first came up (for example, for "vehicle": "car", "truck", "drove").
- Do not include names, numbers, or dates unless they appear in the question.
- Do not guess or state the answer."""
THREADLINE_CUE_MAX = 12


@dataclass(frozen=True)
class ThreadlineTimeWindow:
    start: date
    end: date
    phrase: str

    def as_row(self) -> list[str]:
        return [self.start.isoformat(), self.end.isoformat(), self.phrase]


_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "a couple of": 2, "a few": 3}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30}
_AGO = re.compile(r"\b(\d+|a couple of|a few|an?|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|week|month)s?\s+ago\b")
_LAST = re.compile(r"\blast (week|month)\b(?! of)")
_YESTERDAY = re.compile(r"\byesterday\b")
_DATE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")


def parse_date(text: str | None) -> date | None:
    """Parse the ISO-like date formats emitted by both supported benchmarks."""
    match = _DATE.search(str(text or ""))
    if match is None:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


class ThreadlineCue:
    @staticmethod
    def parse_time_window(question: str, question_date: str | None) -> ThreadlineTimeWindow | None:
        question_day = parse_date(question_date)
        if question_day is None:
            return None
        text = question.lower()
        match = _AGO.search(text)
        if match:
            count = int(match.group(1)) if match.group(1).isdigit() else _NUM[match.group(1)]
            delta = count * _UNIT_DAYS[match.group(2)]
            sigma = max(2, delta // 4)
            return ThreadlineTimeWindow(question_day - timedelta(days=delta + sigma), question_day - timedelta(days=max(0, delta - sigma)), match.group(0))
        match = _YESTERDAY.search(text)
        if match:
            return ThreadlineTimeWindow(question_day - timedelta(days=2), question_day, match.group(0))
        match = _LAST.search(text)
        if match:
            return ThreadlineTimeWindow(question_day - timedelta(days=2 * _UNIT_DAYS[match.group(1)]), question_day, match.group(0))
        return None

    @staticmethod
    def expand(provider: Any, model: str, question: str, question_date: str | None) -> tuple[list[str], Usage, bool]:
        """Produce bounded lexical cues, treating malformed output as no cues."""
        user = f"QUESTION:\n{question}\n" + (f"QUESTION_DATE: {question_date}\n" if question_date else "") + "\nRESPONSE:"
        result = provider.complete(model=model, system=THREADLINE_CUE_EXPANSION_SYSTEM, user=user)
        try:
            text = str(result.text)
            parsed = json.loads(text[text.find("{"):text.rfind("}") + 1])
            raw = parsed["cues"]
            if not isinstance(raw, list):
                raise ValueError("cues is not a list")
            cues: list[str] = []
            seen: set[str] = set()
            for value in raw:
                if not isinstance(value, str):
                    continue
                cue = " ".join(value.split())
                key = cue.casefold()
                if not cue or len(cue) > 40 or key in seen:
                    continue
                seen.add(key)
                cues.append(cue)
                if len(cues) == THREADLINE_CUE_MAX:
                    break
            return cues, result.usage, False
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return [], result.usage, True

    @staticmethod
    def cue_terms(cues: list[str], question: str) -> list[str]:
        question_terms = set(_rank_tokens(question))
        return [term for term in dict.fromkeys(_rank_tokens(" ".join(cues))) if term not in question_terms]

    @staticmethod
    def prefilter_cue_terms(cues: list[str], question: str) -> list[str]:
        """Return bigram-aware expansion terms absent from the original query."""
        from threadline.memory import _tokenize_with_bigrams
        question_terms = set(_tokenize_with_bigrams(question))
        return [term for term in dict.fromkeys(_tokenize_with_bigrams(" ".join(cues))) if term not in question_terms]


def weighted_bm25_session_ids(item: dict[str, Any], limit: int, cue_terms: Iterable[str] = (), cue_weight: float = 0.5, *, k1: float = 1.2, b: float = 0.75) -> list[str]:
    """Rank sessions using question terms plus lower-weight model-generated cues."""
    if limit < 1:
        return []
    cue_terms = tuple(cue_terms)
    if not cue_terms:
        return bm25_session_ids(item, limit, k1=k1, b=b)
    query_terms = set(_rank_tokens(str(item["question"])))
    weights = {term: 1.0 for term in query_terms}
    weights.update({term: cue_weight for term in dict.fromkeys(cue_terms) if term not in query_terms})
    sessions = list(zip(item["haystack_session_ids"], item["haystack_sessions"]))
    documents = [_rank_tokens(" ".join(str(turn["content"]) for turn in session)) for _, session in sessions]
    count = len(documents)
    if not count:
        return []
    frequencies = Counter(term for document in documents for term in set(document))
    average_length = sum(len(document) for document in documents) / count
    scored: list[tuple[float, int, str]] = []
    for index, ((session_id, _), document) in enumerate(zip(sessions, documents)):
        document_counts = Counter(document)
        score = 0.0
        for term, weight in weights.items():
            frequency = document_counts[term]
            if not frequency:
                continue
            inverse_frequency = math.log(1 + (count - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
            score += weight * inverse_frequency * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * len(document) / average_length))
        scored.append((score, index, str(session_id)))
    return [session_id for _, _, session_id in sorted(scored, key=lambda row: (row[0], row[1]), reverse=True)[:limit]]


def rank_sessions_with_cues(item: dict[str, Any], limit: int, *, ranker: str, cue_terms: Iterable[str] = (), cue_weight: float = 0.5, window: ThreadlineTimeWindow | None = None, exclude: Iterable[str] = ()) -> list[str]:
    """Reserve half of retrieval slots for sessions in a deterministic time window."""
    cue_terms = tuple(cue_terms)
    if cue_terms:
        if ranker != "bm25-v1":
            raise ValueError("cue expansion requires session_ranker bm25-v1")
        ranked = weighted_bm25_session_ids(item, len(item["haystack_session_ids"]), cue_terms, cue_weight)
    else:
        ranked = lexical_session_ids(item, len(item["haystack_session_ids"]), ranker=ranker)
    excluded = set(exclude)
    ranked = [session_id for session_id in ranked if session_id not in excluded]
    if window is None:
        return ranked[:limit]
    dates = {str(session_id): parse_date(session_date) for session_id, session_date in zip(item["haystack_session_ids"], item["haystack_dates"])}
    in_window = [session_id for session_id in ranked if dates[session_id] is not None and window.start <= dates[session_id] <= window.end]
    reserved = in_window[:limit // 2]
    return (reserved + [session_id for session_id in ranked if session_id not in reserved])[:limit]


def threadline_cue_audit(dataset: Any, *, benchmark: str, cases_per_category: int = 10, seed: int = 20261006,
                         session_cue: str = "threadline-timewindow-v1", limit: int = 8, ranker: str = "bm25-v1",
                         cues_file: Any = None, cue_weight: float = 0.5, loader: Any = None) -> dict[str, Any]:
    """Compare evidence-session reach before/after deterministic cues, with zero provider calls."""
    from pathlib import Path
    from threadline.longmemeval import SmokeConfig, _category, stratified_cases
    if session_cue not in ("none", "threadline-timewindow-v1"):
        raise ValueError(f"Unknown session_cue: {session_cue}")
    if limit < 1 or not 0 < cue_weight <= 1:
        raise ValueError("limit must be positive and cue_weight must be in (0, 1].")
    path = Path(dataset)
    raw = json.loads(path.read_text())
    if benchmark == "longmemeval":
        cases = [item for item in stratified_cases(raw, SmokeConfig(cases_per_category=cases_per_category, seed=seed)) if _category(item) != "abstention"]
        gold_for = lambda item: list(item.get("answer_session_ids", []))
    elif benchmark == "locomo":
        from threadline.locomo import ThreadlineLoCoMoLoader, locomo_stratified_cases
        loader = loader or ThreadlineLoCoMoLoader()
        cases = [item for item in locomo_stratified_cases(loader.load(path), cases_per_category, seed) if item["locomo"]["evidence_session_ids"]]
        gold_for = lambda item: list(item["locomo"]["evidence_session_ids"])
    else:
        raise ValueError("benchmark must be longmemeval or locomo")
    manual_cues = json.loads(Path(cues_file).read_text()) if cues_file else {}
    rows = []
    for item in cases:
        cue_values = manual_cues.get(str(item["question_id"]), [])
        cue_terms = tuple(ThreadlineCue.cue_terms(cue_values, item["question"])) if cue_values else ()
        window = ThreadlineCue.parse_time_window(item["question"], item.get("question_date")) if session_cue == "threadline-timewindow-v1" else None
        before_rank = rank_sessions_with_cues(item, len(item["haystack_session_ids"]), ranker=ranker)
        after_rank = rank_sessions_with_cues(item, len(item["haystack_session_ids"]), ranker=ranker, cue_terms=cue_terms, cue_weight=cue_weight, window=window)
        gold = gold_for(item)
        before_ranks = [before_rank.index(sid) + 1 for sid in gold if sid in before_rank]
        after_ranks = [after_rank.index(sid) + 1 for sid in gold if sid in after_rank]
        in_before = bool(before_ranks and min(before_ranks) <= limit)
        in_after = bool(after_ranks and min(after_ranks) <= limit)
        rows.append({"case": item["question_id"], "category": item.get("question_type", ""), "time_window": window.as_row() if window else None,
            "gold_sessions": gold, "gold_rank_before": min(before_ranks) if before_ranks else None,
            "gold_rank_after": min(after_ranks) if after_ranks else None, "in_before": in_before, "in_after": in_after})
    gained = [row["case"] for row in rows if row["in_after"] and not row["in_before"]]
    lost = [row["case"] for row in rows if row["in_before"] and not row["in_after"]]
    return {"protocol": {"benchmark": benchmark, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cases_per_category": cases_per_category, "seed": seed, "session_cue": session_cue,
        "cues_file": str(cues_file) if cues_file else None, "cue_weight": cue_weight, "limit": limit,
        "ranker": ranker, "provider_calls": 0, "disclosure": "Zero provider calls; gold session labels are used for diagnosis only."},
        "summary": {"cases": len(rows), "fired": sum(row["time_window"] is not None or bool(manual_cues.get(row["case"])) for row in rows),
            "gold_in_topk_before": sum(row["in_before"] for row in rows), "gold_in_topk_after": sum(row["in_after"] for row in rows), "gained": gained, "lost": lost}, "rows": rows}
