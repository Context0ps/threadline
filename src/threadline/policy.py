"""Context policy is explicit, testable, and independent of storage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class ContextBudgetExceeded(ValueError):
    pass


@dataclass(frozen=True)
class ContextPolicy:
    max_state_chars: int = 12_000
    redact_keys: tuple[str, ...] = ("api_key", "authorization", "password", "secret", "token")

    def render_state(self, state: dict[str, Any]) -> str:
        rendered = json.dumps(self._redact(state), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        if len(rendered) > self.max_state_chars:
            raise ContextBudgetExceeded(
                f"Serialized state is {len(rendered)} chars; policy budget is {self.max_state_chars}. "
                "Compact or summarize state before the next model call."
            )
        return rendered

    def _redact(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: "[REDACTED]" if key.lower() in self.redact_keys else self._redact(child)
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [self._redact(child) for child in value]
        return value
