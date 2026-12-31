"""Branded, additive views over Threadline's existing episode and fact stores."""

from __future__ import annotations

import re
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from threadline.longmemeval import lexical_packet, lexical_session_ids
from threadline.memory import SemanticMemory
from threadline.runtime import Runtime


@dataclass(frozen=True)
class ThreadlineTurn:
    session_id: str
    turn_index: int
    role: str
    content: str
    date: str


class ThreadlineEpisodeStore:
    def __init__(self, item: dict[str, Any]) -> None:
        self.item = item

    def session_ids(self) -> list[str]:
        return [str(value) for value in self.item["haystack_session_ids"]]

    def _index(self, session_id: str) -> int:
        try:
            return self.session_ids().index(str(session_id))
        except ValueError as exc:
            raise KeyError(str(session_id)) from exc

    def session_date(self, session_id: str) -> str:
        return str(self.item["haystack_dates"][self._index(session_id)])

    def session_index(self, session_id: str) -> int:
        return self._index(session_id) + 1

    def turns(self, session_id: str) -> list[ThreadlineTurn]:
        index = self._index(session_id); date = self.session_date(session_id)
        return [ThreadlineTurn(str(session_id), turn_index, str(turn["role"]), str(turn["content"]), date) for turn_index, turn in enumerate(self.item["haystack_sessions"][index])]

    def rank_sessions(self, limit: int, *, ranker: str) -> list[str]:
        return lexical_session_ids(self.item, limit, ranker=ranker)

    def packet(self, limit_sessions: int, max_chars: int, *, ranker: str, session_ids: list[str] | None = None) -> tuple[list[str], str]:
        return lexical_packet(self.item, limit_sessions, max_chars, ranker=ranker, session_ids=session_ids)


class ThreadlineFactStore:
    def __init__(self, memory: SemanticMemory, session: str = "case") -> None:
        self.memory, self.session = memory, session
        self._extract_cache_hits = 0
        self._cached_input_tokens = 0
        self._cached_output_tokens = 0

    @property
    def runtime(self) -> Runtime:
        return self.memory.runtime

    def facts(self, *, include_superseded: bool = True) -> list[dict[str, Any]]:
        return self.runtime.memory_facts(self.session, include_superseded=include_superseded)

    def recall(self, query: str):
        return self.memory.recall(self.session, query)

    @staticmethod
    def source_session_id(source: object) -> str | None:
        head = str(source).split(";", 1)[0]
        if not head.startswith("session:") or ":chunk:" not in head:
            return None
        return head[len("session:"):].rsplit(":chunk:", 1)[0]

    def ingested_sessions(self) -> list[str]:
        return sorted({value for fact in self.facts() if (value := self.source_session_id(fact.get("source"))) is not None})

    def ingest_sessions(self, provider: Any, model: str, sessions: list[tuple[int, str, str, list[dict[str, Any]]]], config: Any):
        """Ingest selected sessions in deterministic source order.

        Provider extraction may run concurrently; writes and linking remain
        serial so fact IDs are independent of worker completion order.
        """
        from concurrent.futures import ThreadPoolExecutor
        from threadline.memory import IngestConfig, OpenAIFactExtractor
        from threadline.extraction_cache import ThreadlineExtractCache
        from threadline.semantic_eval import (
            _extract_prepared_chunk, _extract_prepared_session,
            _extract_prepared_session_with_digest, _persist_prepared_session,
            _prepare_session_extraction, _resolved_ingest_schedule, session_observed,
        )

        base_extractor = OpenAIFactExtractor(provider, model)
        extractor = ThreadlineExtractCache(
            base_extractor, model, getattr(config, "threadline_extract_cache", None),
            getattr(config, "threadline_extract_cache_mode", "off"),
        )
        ingest_config = IngestConfig(policy=config.ingest_policy)
        schedule = _resolved_ingest_schedule(config)
        workers = max(1, int(config.ingest_workers))
        usages: list[Usage] = []

        if schedule == "threadline-serial-digest-v1":
            for index, session_id, date, turns in sessions:
                observed_at, observed_on = session_observed(date, index)
                _, chunk_usages, _ = self.memory.ingest_chunked(
                    self.session, str(session_id), date, turns, extractor,
                    observed_at=observed_at, observed_on=observed_on, config=ingest_config,
                )
                usages.extend(chunk_usages)
        elif schedule == "threadline-parallel-v1":
            prepared = [_prepare_session_extraction(self.memory, str(sid), date, turns, index, ingest_config)
                        for index, sid, date, turns in sessions]
            results: dict[int, list[tuple[int, str, list[Any], Usage]]] = {}
            if getattr(config, "threadline_ingest_fanout", "session") == "chunk":
                chunk_jobs = [(item, chunk) for item in prepared for chunk in item.chunks]
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(_extract_prepared_chunk, extractor, item, chunk)
                               for item, chunk in chunk_jobs]
                    for future in futures:
                        item_index, extracted = future.result()
                        results.setdefault(item_index, []).append(extracted)
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(_extract_prepared_session, extractor, item) for item in prepared]
                    for future in futures:
                        index, extracted = future.result()
                        results[index] = extracted
            for item in prepared:
                usages.extend(_persist_prepared_session(
                    self.memory, item, sorted(results.get(item.index, []), key=lambda row: row[0]),
                ))
            self.memory._post_pass_linking(self.session)
        elif schedule == "threadline-wave-digest-v1":
            for offset in range(0, len(sessions), workers):
                wave = sessions[offset:offset + workers]
                prepared = [_prepare_session_extraction(self.memory, str(sid), date, turns, index, ingest_config)
                            for index, sid, date, turns in wave]
                snapshot = self.memory.runtime.memory_facts(self.session)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(
                        _extract_prepared_session_with_digest, extractor, item, snapshot, ingest_config.max_digest_keys,
                    ) for item in prepared]
                    results = {index: extracted for index, extracted in (future.result() for future in futures)}
                for item in prepared:
                    usages.extend(_persist_prepared_session(self.memory, item, results[item.index]))
                self.memory._post_pass_linking(self.session)
        else:
            raise ValueError(f"Unknown ingestion schedule: {schedule}")

        self._extract_cache_hits += extractor.cache_hits
        self._cached_input_tokens += extractor.cached_input_tokens
        self._cached_output_tokens += extractor.cached_output_tokens
        return usages

    def extract_cache_stats(self) -> dict[str, int]:
        return {
            "ingestion_cache_hits": self._extract_cache_hits,
            "cached_ingestion_input_tokens": self._cached_input_tokens,
            "cached_ingestion_output_tokens": self._cached_output_tokens,
        }


def normalize_entity(text: object) -> str:
    normalized = re.sub(r"[^a-z0-9 ]", " ", str(text or "").lower())
    normalized = " ".join(normalized.split())
    return re.sub(r"^(?:the|a|an|my)\s+", "", normalized)


class ThreadlineHub:
    """Small deterministic entity-to-fact/session index; no retrieval strategy uses it."""

    def __init__(self, facts_by_key: dict[str, list[int]], sessions_by_key: dict[str, list[str]]) -> None:
        self._facts_by_key = facts_by_key
        self._sessions_by_key = sessions_by_key

    @classmethod
    def build(cls, facts: list[dict[str, Any]]) -> "ThreadlineHub":
        facts_by_key: dict[str, set[int]] = defaultdict(set)
        sessions_by_key: dict[str, set[str]] = defaultdict(set)
        excluded = {"", "user", "assistant"}
        for fact in facts:
            keys = {normalize_entity(fact.get("entity"))}
            subject = normalize_entity(fact.get("subject"))
            if subject not in excluded:
                keys.add(subject)
            sid = ThreadlineFactStore.source_session_id(fact.get("source"))
            for key in keys - excluded:
                facts_by_key[key].add(int(fact["id"]))
                if sid is not None:
                    sessions_by_key[key].add(sid)
        return cls({key: sorted(ids) for key, ids in facts_by_key.items()}, {key: sorted(ids) for key, ids in sessions_by_key.items()})

    def keys(self) -> list[str]:
        return sorted(self._facts_by_key)

    def facts_for(self, term: str) -> list[int]:
        return list(self._facts_by_key.get(normalize_entity(term), []))

    def sessions_for(self, term: str) -> list[str]:
        return list(self._sessions_by_key.get(normalize_entity(term), []))

    def match(self, text: str) -> list[str]:
        normalized = f" {normalize_entity(text)} "
        found = [key for key in self.keys() if f" {key} " in normalized]
        return sorted(found, key=lambda key: (-len(key), key))


@dataclass
class ThreadlineMemory:
    episodes: ThreadlineEpisodeStore
    facts: ThreadlineFactStore
    _hub: ThreadlineHub | None = None
    _hub_signature: tuple[str, ...] = ()

    @property
    def hub(self) -> ThreadlineHub:
        facts = self.facts.facts()
        signature = tuple(json.dumps(fact, sort_keys=True, separators=(",", ":"), default=str) for fact in facts)
        if self._hub is None or signature != self._hub_signature:
            self._hub = ThreadlineHub.build(facts)
            self._hub_signature = signature
        return self._hub

    @classmethod
    def for_item(cls, item: dict[str, Any], memory: SemanticMemory) -> "ThreadlineMemory":
        return cls(ThreadlineEpisodeStore(item), ThreadlineFactStore(memory))
