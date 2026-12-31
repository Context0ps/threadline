"""Executable, named retrieval stages for Threadline's evaluation runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, ClassVar

from threadline.models import Usage


STAGES = ("plan", "candidates", "rank", "select", "verify", "answer")
Strategy = Callable[["ThreadlineRetrievalState", Any, "ThreadlineStageContext"], "ThreadlineRetrievalState"]


@dataclass
class ThreadlineStageContext:
    provider: Any
    model: str
    config: Any
    item: dict[str, Any]
    runtime: Any
    handlers: dict[str, Strategy] = field(default_factory=dict)
    active_stage: str = ""
    active_strategy: str = ""


@dataclass
class ThreadlineRetrievalState:
    """Mutable per-question state passed through the ordered pipeline."""
    query: str
    question_date: str | None = None
    question_type: str = ""
    selector_meta: dict[str, Any] = field(default_factory=dict)
    ingest_usages: list[Usage] = field(default_factory=list)
    time_window: Any = None
    cues: list[str] = field(default_factory=list)
    cue_terms: list[str] = field(default_factory=list)
    prefilter_cue_terms: list[str] = field(default_factory=list)
    cue_parse_error: bool = False
    plan_usages: list[Usage] = field(default_factory=list)
    snippet_session_ids: list[str] | None = None
    catalog: list[dict[str, Any]] = field(default_factory=list)
    escalation_catalog: list[dict[str, Any]] | None = None
    prefilter_meta: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] | None = None
    selected_ids: list[int] = field(default_factory=list)
    selector_usages: list[Usage] = field(default_factory=list)
    snippet_text: str | None = None
    snippet_fallback_fired: bool = False
    snippet_fallback_reason: str = ""
    result: Any = None
    rendered_context: str = ""
    row_extra: dict[str, Any] = field(default_factory=dict)
    executed_stages: list[str] = field(default_factory=list)
    stage_latency_ms: dict[str, int] = field(default_factory=dict)


def _dispatch(state: ThreadlineRetrievalState, store: Any, ctx: ThreadlineStageContext) -> ThreadlineRetrievalState:
    """Call the per-run implementation bound by the evaluator, if any."""
    name = getattr(ctx, "active_strategy", None)
    handler = ctx.handlers.get(str(name)) if name else None
    if handler is not None:
        state = handler(state, store, ctx)
    state.executed_stages.append(str(getattr(ctx, "active_stage", "unknown")))
    return state


class ThreadlineStage:
    """Stage-scoped registry; duplicate strategy names are rejected."""
    _registry: ClassVar[dict[str, dict[str, Strategy]]] = {stage: {} for stage in STAGES}

    @classmethod
    def register(cls, stage: str, name: str, implementation: Strategy) -> Strategy:
        if stage not in cls._registry:
            raise ValueError(f"Unknown stage: {stage}")
        if name in cls._registry[stage]:
            raise ValueError(f"Duplicate {stage} strategy: {name}")
        cls._registry[stage][name] = implementation
        return implementation

    @classmethod
    def get(cls, stage: str, name: str) -> Strategy:
        if stage not in cls._registry:
            raise ValueError(f"Unknown stage: {stage}")
        try:
            return cls._registry[stage][name]
        except KeyError as exc:
            raise KeyError(f"Unknown {stage} strategy: {name}") from exc

    @classmethod
    def names(cls, stage: str) -> tuple[str, ...]:
        if stage not in cls._registry:
            raise ValueError(f"Unknown stage: {stage}")
        return tuple(sorted(cls._registry[stage]))


@dataclass(frozen=True)
class ThreadlinePipeline:
    plan: tuple[str, ...] = ()
    candidates: str = "threadline-candidates-legacy-v1"
    rank: str = "threadline-rank-fixed200-v1"
    select: str = "threadline-select-llm-v1"
    verify: str = "threadline-oneshot-v1"
    answer: str = "threadline-answer-middleware-v1"

    def as_protocol(self) -> dict[str, Any]:
        return {stage: list(self.plan) if stage == "plan" else getattr(self, stage) for stage in STAGES}

    def run(self, state: ThreadlineRetrievalState, store: Any, ctx: ThreadlineStageContext) -> ThreadlineRetrievalState:
        """Execute configured strategies in pipeline order, threading returned state."""
        for name in self.plan:
            strategy = ThreadlineStage.get("plan", name)
            ctx.active_stage, ctx.active_strategy = "plan", name
            started = time.perf_counter()
            state = strategy(state, store, ctx)
            state.stage_latency_ms["plan"] = state.stage_latency_ms.get("plan", 0) + round((time.perf_counter() - started) * 1000)
        for stage in STAGES[1:]:
            name = getattr(self, stage)
            strategy = ThreadlineStage.get(stage, name)
            ctx.active_stage, ctx.active_strategy = stage, name
            started = time.perf_counter()
            state = strategy(state, store, ctx)
            state.stage_latency_ms[stage] = state.stage_latency_ms.get(stage, 0) + round((time.perf_counter() - started) * 1000)
        return state


for _stage, _name in (
    ("plan", "threadline-timewindow-v1"),
    ("plan", "threadline-cueexpand-v1"),
    ("candidates", "threadline-candidates-legacy-v1"),
    ("rank", "threadline-rank-fixed200-v1"),
    ("rank", "threadline-rank-adaptive-v1"),
    ("select", "threadline-select-llm-v1"),
    ("select", "threadline-select-recall-v1"),
    ("verify", "threadline-oneshot-v1"),
    ("verify", "threadline-verify-v1"),
    ("answer", "threadline-answer-middleware-v1"),
):
    ThreadlineStage.register(_stage, _name, _dispatch)


def pipeline_from_config(config: Any) -> ThreadlinePipeline:
    """Map current config choices to stable protocol strategy names."""
    session_cue = getattr(config, "session_cue", "none")
    cue_expansion = getattr(config, "cue_expansion", "none")
    cue_weight = getattr(config, "cue_weight", 0.5)
    retrieval_control = getattr(config, "retrieval_control", "threadline-oneshot-v1")
    catalog_depth = getattr(config, "catalog_depth", "threadline-fixed200-v1")
    if session_cue not in ("none", "threadline-timewindow-v1"):
        raise ValueError(f"Unknown session_cue: {session_cue}")
    if cue_expansion not in ("none", "threadline-cueexpand-v1"):
        raise ValueError(f"Unknown cue_expansion: {cue_expansion}")
    if retrieval_control not in ("threadline-oneshot-v1", "threadline-verify-v1"):
        raise ValueError(f"Unknown retrieval_control: {retrieval_control}")
    if catalog_depth not in ("threadline-fixed200-v1", "threadline-adaptive-v1"):
        raise ValueError(f"Unknown catalog_depth: {catalog_depth}")
    if cue_expansion != "none" and getattr(config, "session_ranker", "bm25-v1") != "bm25-v1":
        raise ValueError("cue_expansion requires session_ranker='bm25-v1'.")
    if cue_expansion == "none" and cue_weight != 0.5:
        raise ValueError("cue_weight differs from 0.5 but cue_expansion is disabled.")
    if cue_expansion != "none" and not 0 < cue_weight <= 1:
        raise ValueError("cue_weight must be in (0, 1] when cue_expansion is enabled.")
    if getattr(config, "retrieval", "model") == "lexical":
        for field_name, value, default in (
            ("session_cue", session_cue, "none"),
            ("cue_expansion", cue_expansion, "none"),
            ("retrieval_control", retrieval_control, "threadline-oneshot-v1"),
            ("catalog_depth", catalog_depth, "threadline-fixed200-v1"),
            ("version_policy", getattr(config, "version_policy", "threadline-flat-v1"), "threadline-flat-v1"),
        ):
            if value != default:
                raise ValueError(f"{field_name} requires retrieval='model'.")
    plan: list[str] = []
    if session_cue != "none":
        plan.append(session_cue)
    if cue_expansion != "none":
        plan.append(cue_expansion)
    return ThreadlinePipeline(
        plan=tuple(plan),
        rank="threadline-rank-adaptive-v1" if catalog_depth == "threadline-adaptive-v1" else "threadline-rank-fixed200-v1",
        select="threadline-select-llm-v1" if getattr(config, "retrieval", "model") == "model" else "threadline-select-recall-v1",
        verify=retrieval_control,
    )
