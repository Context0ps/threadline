"""Comparable, fixture-driven baseline versus context-runtime evaluations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from threadline.middleware import ContextMiddleware
from threadline.providers import Provider


@dataclass(frozen=True)
class EvalCase:
    name: str
    system: str
    inputs: tuple[str, ...]
    initial_state: dict
    passes: Callable[[str], bool]


def run_harness_case(middleware: ContextMiddleware, provider: Provider, model: str, case: EvalCase) -> list[dict[str, object]]:
    middleware.runtime.create_session(case.name, case.initial_state)
    rows: list[dict[str, object]] = []
    for delta in case.inputs:
        record = middleware.run(provider, model=model, session_id=case.name, system=case.system, delta=delta)
        rows.append({"case": case.name, "mode": "harness", "input_tokens": record.result.usage.input_tokens, "output_tokens": record.result.usage.output_tokens, "latency_ms": record.latency_ms, "passed": case.passes(record.result.text)})
    return rows


def run_baseline_case(provider: Provider, model: str, case: EvalCase) -> list[dict[str, object]]:
    history: list[str] = []
    rows: list[dict[str, object]] = []
    for delta in case.inputs:
        history.append(delta)
        started = time.perf_counter()
        result = provider.complete(model=model, system=case.system, user="\n\n".join(history))
        rows.append({"case": case.name, "mode": "baseline", "input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens, "latency_ms": round((time.perf_counter() - started) * 1000), "passed": case.passes(result.text)})
    return rows
