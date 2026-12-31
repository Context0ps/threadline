"""Deterministic, opt-in resolution of linked and restated fact versions."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


VERSION_POLICIES = ("threadline-flat-v1", "threadline-versions-links-v1", "threadline-versions-v1")
_SCALAR_PATTERNS = (
    ("time", re.compile(r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm))\b", re.I)),
    ("money", re.compile(r"(?:\$|\b\d+(?:\.\d+)?\s*(?:dollars?|usd|euros?|gbp)\b)", re.I)),
    ("date", re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})\b", re.I)),
    ("count", re.compile(r"\b\d+(?:\.\d+)?\b")),
)
_STOP = set("the and that with what when which from have about this were your any been can you how new bit did does doing done for are was not but all its into out our has had her his him she they them their there then than too very just also some such only own same over under again further once here why where who whom whose would could should will shall may might must lately recently ever really much many more most other others like get got getting make made know think want need let one two way ways thing things help give tell remind recall something anything mention mentioned earlier previous last time user assistant".split())


def _source_session(source: object) -> str | None:
    head = str(source).split(";", 1)[0]
    if not head.startswith("session:") or ":chunk:" not in head:
        return None
    return head[len("session:"):].rsplit(":chunk:", 1)[0]


def _signature(fact: dict[str, Any]) -> set[str]:
    value = " ".join(str(fact.get(key, "")) for key in ("predicate", "value", "entity"))
    for _, pattern in _SCALAR_PATTERNS:
        value = pattern.sub(" ", value)
    tokens = set()
    for token in re.findall(r"[a-z]+", value.lower()):
        if len(token) <= 2 or token in _STOP:
            continue
        for suffix in ("ing", "es", "s", "ed", "er", "ly"):
            if len(token) > len(suffix) + 3 and token.endswith(suffix):
                token = token[:-len(suffix)]
                break
        tokens.add(token)
    return tokens


def _scalar_kind(text: object) -> str | None:
    value = str(text)
    for kind, pattern in _SCALAR_PATTERNS:
        if pattern.search(value):
            return kind
    return None


def _slot_compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("source_role") != "user" or right.get("source_role") != "user":
        return False
    if left.get("subject") != right.get("subject") or _source_session(left.get("source")) == _source_session(right.get("source")):
        return False
    for fact in (left, right):
        predicate = str(fact.get("predicate", "")).lower()
        if any(term in predicate for term in ("event", "duration", "recommendation")) or fact.get("value_kind") == "plan" or str(fact.get("value_kind", "")).startswith("assistant_"):
            return False
    for field in ("entity", "qualifier"):
        if left.get(field) and right.get(field) and left[field] != right[field]:
            return False
    if _scalar_kind(left.get("value")) is None or _scalar_kind(left.get("value")) != _scalar_kind(right.get("value")):
        return False
    a, b = _signature(left), _signature(right)
    return len(a & b) >= 2 and len(a & b) / min(len(a), len(b)) >= 0.6 if a and b else False


class ThreadlineVersions:
    def __init__(self, policy: str = "threadline-flat-v1") -> None:
        if policy not in VERSION_POLICIES:
            raise ValueError(f"Unknown version_policy: {policy}")
        self.policy = policy

    def apply(self, context: dict[str, Any], ledger: list[dict[str, Any]], max_added: int = 4) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.policy == "threadline-flat-v1":
            return context, {}
        output = {**context, "facts": [dict(fact) for fact in context.get("facts", [])]}
        selected = {int(fact["id"]): fact for fact in output["facts"] if "id" in fact}
        by_id = {int(fact["id"]): fact for fact in ledger if "id" in fact}
        graph: dict[int, set[int]] = defaultdict(set)
        for fact_id, fact in by_id.items():
            predecessor = fact.get("supersedes")
            successor = fact.get("superseded_by")
            if predecessor is not None and int(predecessor) in by_id:
                graph[fact_id].add(int(predecessor)); graph[int(predecessor)].add(fact_id)
            if successor is not None and int(successor) in by_id:
                graph[fact_id].add(int(successor)); graph[int(successor)].add(fact_id)
        added: set[int] = set()
        for fact_id in sorted(tuple(selected)):
            for neighbor in sorted(graph.get(fact_id, ())):
                if neighbor not in selected and neighbor in by_id and len(added) < max_added:
                    selected[neighbor] = dict(by_id[neighbor]); added.add(neighbor)
        slot_groups: list[list[int]] = []
        if self.policy == "threadline-versions-v1":
            # Discover slot relationships against the ledger, not just the
            # selector's chosen subset. Add only groups anchored by a selected
            # fact, with the same per-question neighbour cap as link expansion.
            facts = [dict(fact) for _, fact in sorted(by_id.items())]
            groups: list[list[dict[str, Any]]] = []
            for fact in facts:
                for group in groups:
                    if all(_slot_compatible(fact, member) for member in group):
                        group.append(fact); break
                else:
                    groups.append([fact])
            for group in groups:
                group.sort(key=lambda fact: (float(fact.get("observed_at", 0)), int(fact.get("id", 0))))
                ids = [int(fact["id"]) for fact in group]
                if len(ids) < 2 or not set(ids).intersection(selected):
                    continue
                slot_groups.append(ids)
                for fact_id in ids:
                    if fact_id not in selected and len(added) < max_added:
                        selected[fact_id] = dict(by_id[fact_id]); added.add(fact_id)
                for older, newer in zip(group, group[1:]):
                    older_id, newer_id = int(older["id"]), int(newer["id"])
                    if older_id in selected and newer_id in selected:
                        selected[older_id]["status"] = "superseded"
                        selected[older_id]["superseded_by"] = newer_id
                        selected[older_id]["version_link"] = "threadline-slot-v1"
        status_flipped: list[int] = []
        for fact_id, rendered in selected.items():
            source = by_id.get(fact_id, rendered)
            for key in ("supersedes", "entity", "qualifier", "value_kind", "superseded_by", "status", "source_role", "observed_on", "evidence"):
                if key in source and source[key] not in (None, ""):
                    rendered[key] = source[key]
            successor = rendered.get("superseded_by")
            if successor is not None:
                successor = int(successor)
                rendered["status"] = "superseded"
                rendered["superseded_by"] = successor
                status_flipped.append(fact_id)
        output["facts"] = sorted(selected.values(), key=lambda fact: (float(fact.get("observed_at", 0)), int(fact.get("id", 0))))
        return output, {"policy": self.policy, "chains": [sorted(component) for component in _components(graph)], "slot_groups": slot_groups, "status_flipped_ids": sorted(set(status_flipped)), "added_fact_ids": sorted(added)}


def _components(graph: dict[int, set[int]]) -> list[list[int]]:
    found: set[int] = set(); result = []
    for node in sorted(graph):
        if node in found: continue
        stack, component = [node], []
        while stack:
            current = stack.pop()
            if current in found: continue
            found.add(current); component.append(current); stack.extend(graph[current] - found)
        result.append(sorted(component))
    return result
