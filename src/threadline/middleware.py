"""Provider-agnostic context assembly and usage capture."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from threadline.models import ContextFrame, ProviderResult
from threadline.memory import SemanticMemory
from threadline.policy import ContextPolicy
from threadline.providers import Provider
from threadline.runtime import Runtime


@dataclass(frozen=True)
class TurnRecord:
    frame: ContextFrame
    result: ProviderResult
    latency_ms: int


class ContextMiddleware:
    def __init__(self, runtime: Runtime, policy: ContextPolicy | None = None, memory: SemanticMemory | None = None):
        self.runtime = runtime
        self.policy = policy or ContextPolicy()
        self.memory = memory

    def frame(self, session_id: str, system: str, delta: str) -> ContextFrame:
        state, version = self.runtime.read(session_id)
        if self.memory:
            state = deepcopy(state)
            state["semantic_memory"] = self.memory.context(session_id, delta)
        state_json = self.policy.render_state(state)
        user = f"STATE_VERSION: {version}\nMEMORY_EVIDENCE: {state_json}\n\nNEW_INPUT: {delta}"
        return ContextFrame(session_id, version, system, user, state)

    def run(self, provider: Provider, *, model: str, session_id: str, system: str, delta: str) -> TurnRecord:
        frame = self.frame(session_id, system, delta)
        started = time.perf_counter()
        result = provider.complete(model=model, system=frame.system, user=frame.user)
        return TurnRecord(frame, result, round((time.perf_counter() - started) * 1000))

    def commit(self, record: TurnRecord, state: dict[str, Any]) -> int:
        return self.runtime.commit(record.frame.session_id, state, record.frame.version)
