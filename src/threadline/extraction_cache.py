"""Optional, content-addressed cache for deterministic extraction replay."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from threadline.memory import FACT_EXTRACTION_SYSTEM, FactDraft
from threadline.models import Usage


class ThreadlineExtractCache:
    """Cache fact extraction outputs without changing the extractor contract.

    ``reuse`` reads existing entries and records misses. ``record`` always calls
    the wrapped extractor and overwrites the content-addressed entry. ``off``
    never touches the configured directory.
    """

    def __init__(self, extractor: Any, model: str, directory: Path | None, mode: str = "off") -> None:
        if mode not in {"off", "record", "reuse"}:
            raise ValueError(f"Unknown extraction cache mode: {mode}")
        if mode != "off" and directory is None:
            raise ValueError("An extraction cache directory is required when cache mode is enabled.")
        self.extractor = extractor
        self.model = model
        self.directory = directory
        self.mode = mode
        self.cache_hits = 0
        self.cached_input_tokens = 0
        self.cached_output_tokens = 0
        self._stats_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._key_locks_lock = threading.Lock()

    @staticmethod
    def _draft_to_json(draft: FactDraft) -> dict[str, Any]:
        return asdict(draft)

    @staticmethod
    def _draft_from_json(value: dict[str, Any]) -> FactDraft:
        return FactDraft(**value)

    def _key(self, text: str) -> str:
        identity = json.dumps(
            [self.model, FACT_EXTRACTION_SYSTEM, text], ensure_ascii=False, separators=(",", ":"),
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _lock_for(self, key: str) -> threading.Lock:
        with self._key_locks_lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def extract(self, text: str) -> tuple[list[FactDraft], Usage]:
        if self.mode == "off":
            return self.extractor.extract(text)

        assert self.directory is not None
        key = self._key(text)
        path = self.directory / f"{key}.json"
        with self._lock_for(key):
            if self.mode == "reuse" and path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                drafts = [self._draft_from_json(item) for item in payload["drafts"]]
                usage = Usage(**payload["usage"])
                with self._stats_lock:
                    self.cache_hits += 1
                    self.cached_input_tokens += usage.input_tokens or 0
                    self.cached_output_tokens += usage.output_tokens or 0
                return drafts, usage

            drafts, usage = self.extractor.extract(text)
            self.directory.mkdir(parents=True, exist_ok=True)
            payload = {
                "model": self.model,
                "fact_extraction_system_sha256": hashlib.sha256(FACT_EXTRACTION_SYSTEM.encode("utf-8")).hexdigest(),
                "drafts": [self._draft_to_json(draft) for draft in drafts],
                "usage": asdict(usage),
            }
            pending = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
            pending.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            pending.replace(path)
            return drafts, usage
