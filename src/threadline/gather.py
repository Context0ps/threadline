"""Deterministic, question-shape-guided fact gathering from an entity hub."""

from __future__ import annotations

import re
from typing import Any

from threadline.longmemeval import _rank_tokens
from threadline.store import normalize_entity


GATHER_MAX = 6
GATHER_STOP = set("""what which how many times often kind kinds type types thing things think thinks done experience experienced has have did does
buy bought get got make made go went take took use used see saw try tried start started""".split())

_TIME_ARITHMETIC = re.compile(r"\bhow many (?:days|weeks|months|years|hours|minutes)\b(?=.*\b(?:ago|between|before|after|since|passed|until|take|took|when)\b)", re.I)
_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("count", re.compile(r"\bhow many\b|\bhow often\b|\bnumber of\b", re.I)),
    ("list", re.compile(r"\bwhat (?:\w+[- ]){0,3}?(?:things|kinds?|types?|activities|events|hobbies|items|ways|places|books|games|foods|dishes|sports|instruments|pets|countries|cities|states|gifts|projects|courses|classes|languages|movies|shows|songs|artists|bands|recipes|health scares|steps|changes)\b|\b(?:list|name all)\b", re.I)),
    ("actions", re.compile(r"\bwhat (?:has|have|did|does|do) (?:[A-Z][a-z]+|I|you|they|we)(?: and [A-Z][a-z]+)?\s+(?:\w+\s+){0,3}?(?:do|done|make|made|host|hosted|recommend|recommended|reccomended|try|tried|visit|visited|buy|bought|paint|painted|learn|learned|play|played|read|cook|cooked|plan|planned|experience|experienced|create|created|attend|attended)\b", re.I)),
    ("multi_entity", re.compile(r"\b[A-Z][a-z]+ and [A-Z][a-z]+\b")),
    ("opinion", re.compile(r"\bhow was\b|\bwhat (?:does|did) [A-Z][a-z]+ think\b|\bwhat [A-Z][a-z]+ thinks\b|\bhow (?:does|did) [A-Z][a-z]+ feel\b", re.I)),
)


class ThreadlineGather:
    """Pure deterministic gatherer. It consumes no labels and makes no calls."""

    def detect(self, question: str) -> str | None:
        if _TIME_ARITHMETIC.search(question):
            return None
        if re.search(r"\bwhat state\b.*\bvisit(?:ed)?\b", question, re.I):
            return None
        return next((name for name, pattern in _SHAPES if pattern.search(question)), None)

    def gather(self, question: str, facts: list[dict[str, Any]], hub: Any) -> dict[str, Any]:
        shape = self.detect(question)
        if shape is None:
            return {"strategy": "threadline-hub-gather-v1", "shape": None, "keys": [],
                "topic_terms": [], "candidate_ids": [], "facts": []}
        keys = hub.match(question)
        if re.search(r"\b(?:I|my|me|mine)\b", question):
            keys = sorted(set(keys) | {"user"})
        key_set = {normalize_entity(key) for key in keys}
        pool = [fact for fact in facts if fact.get("status") == "active" and
                ({normalize_entity(fact.get("subject")), normalize_entity(fact.get("entity"))} & key_set)]
        key_tokens = {token for key in key_set for token in _rank_tokens(key)}
        topic_terms = sorted(set(_rank_tokens(question)) - key_tokens - GATHER_STOP)
        scored: list[tuple[int, float, int, dict[str, Any]]] = []
        for fact in pool:
            body = " ".join(str(fact.get(field, "")) for field in ("predicate", "value", "evidence", "entity"))
            score = len(set(topic_terms) & set(_rank_tokens(body)))
            if score:
                try:
                    observed = float(fact.get("observed_at", 0) or 0)
                except (TypeError, ValueError):
                    observed = 0.0
                scored.append((-score, observed, int(fact.get("id", 0)), fact))
        scored.sort(key=lambda row: row[:3])
        selected: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for _, _, _, fact in scored:
            if shape == "multi_entity":
                subject = normalize_entity(fact.get("subject"))
                entity = normalize_entity(fact.get("entity"))
                key = next((candidate for candidate in keys if normalize_entity(candidate) in (subject, entity)), "")
                if counts.get(key, 0) >= 3:
                    continue
                counts[key] = counts.get(key, 0) + 1
            selected.append(dict(fact))
            if len(selected) >= GATHER_MAX:
                break
        return {
            "strategy": "threadline-hub-gather-v1", "shape": shape,
            "keys": list(keys), "topic_terms": topic_terms,
            "candidate_ids": [int(fact["id"]) for _, _, _, fact in scored],
            "facts": selected,
        }
