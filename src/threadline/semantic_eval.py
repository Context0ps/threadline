"""LongMemEval-style evaluation for incremental semantic-memory ingestion."""

from __future__ import annotations

import calendar
import hashlib
import json
import math
import re
import sys
import statistics
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from threadline.longmemeval import JUDGE_SYSTEM, SYSTEM, _category, _cost, _judge_prompt, _prompt, _session_text, parse_selected_ids, stratified_cases, lexical_packet
from threadline.memory import FACT_EXTRACTION_SYSTEM, ChunkConfig, OpenAIFactExtractor, PrefilterConfig, SemanticMemory, prefilter_facts, IngestConfig, _chunk_session, _generate_digest_from_facts
from threadline.middleware import ContextMiddleware
from threadline.models import Usage
from threadline.policy import ContextPolicy
from threadline.pipeline import ThreadlinePipeline, ThreadlineRetrievalState, ThreadlineStageContext, pipeline_from_config
from threadline.cues import THREADLINE_CUE_EXPANSION_SYSTEM, ThreadlineCue, rank_sessions_with_cues
from threadline.catalog import THREADLINE_CATALOG_TIER1, ThreadlineCatalog
from threadline.verify import THREADLINE_VERIFY_EXTRA_SESSIONS, ThreadlineVerify
from threadline.versions import ThreadlineVersions, VERSION_POLICIES
from threadline.store import ThreadlineFactStore, ThreadlineMemory
from threadline.providers import Provider
from threadline.reporting import PriceCard
from threadline.runtime import Runtime

# Global inflight limiter semaphore (set during run_semantic_smoke)
_INFLIGHT_SEMAPHORE: threading.Semaphore | None = None


class _SemaphoreProvider:
    """Provider wrapper that enforces global inflight limit via semaphore."""
    def __init__(self, provider: Provider):
        self.provider = provider

    def complete(self, *, model: str, system: str, user: str):
        global _INFLIGHT_SEMAPHORE
        if _INFLIGHT_SEMAPHORE:
            with _INFLIGHT_SEMAPHORE:
                return self.provider.complete(model=model, system=system, user=user)
        else:
            return self.provider.complete(model=model, system=system, user=user)


class _CostAccumulator:
    """Thread-safe cost accumulator with reservation system."""
    def __init__(self):
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0

    def reserve(self, amount: float) -> bool:
        """Try to reserve cost. Returns True if reservation succeeds."""
        with self._lock:
            return True  # Always allow reservation for now; cap check happens before

    def commit(self, reserved: float, actual: float):
        """Commit actual cost and release reservation."""
        with self._lock:
            self._spent += actual
            self._reserved -= reserved

    def get_spent(self) -> float:
        with self._lock:
            return self._spent

    def get_total_reserved(self) -> float:
        with self._lock:
            return self._spent + self._reserved


class _CheckpointWriter:
    """Thread-safe checkpoint writer."""
    def __init__(self, checkpoint_path: Path | None):
        self.checkpoint_path = checkpoint_path
        self._lock = threading.Lock()

    def write(self, report: dict[str, Any]):
        if self.checkpoint_path is None:
            return
        with self._lock:
            _write_checkpoint(self.checkpoint_path, report)


# v3a: Original strict prompt requiring exact entity/attribute matches
SEMANTIC_SYSTEM_V3A = """You answer questions using only the supplied semantic-memory evidence.
Each fact has a date, role, status, value, and evidence quote. Facts may form dated chains showing value history (e.g., v1 (2023-05-02) -> v2 (2023-08-10)).

First, check that every entity, qualifier, quantity, time, and location named in the question is supported by the evidence.
If any is unsupported or the evidence mentions a different entity (e.g., question asks about 30-gallon tank but evidence only mentions 20-gallon tank, or question asks about table tennis but evidence only mentions tennis), say the history does not mention it and stop. Do not substitute near matches or provide partial answers.

If the evidence has conflicting values for the time asked about, state both with their dates.
When the question asks about a time not established in the evidence, say so.
Answer from the chain entry that matches the asked time; if the question does not specify a time, use the latest active fact.

Be concise and do not explain your reasoning."""

# v3b: Calibrated prompt allowing paraphrased answers while preserving false-premise abstention
SEMANTIC_SYSTEM_V3B = """You answer questions using only the supplied semantic-memory evidence.
Each fact has a date, role, status, value, and evidence quote. Facts may form dated chains showing value history (e.g., v1 (2023-05-02) -> v2 (2023-08-10)).

When the evidence supports answering the question's subject (even if the exact wording or attribute differs), provide the answer from the evidence.
Only abstain if no selected fact or snippet bears on the question's subject.

Preserve false-premise abstention: if the question asks about a distinctly different entity than what the evidence describes (e.g., question asks about 30-gallon tank but evidence only mentions 20-gallon tank, or question asks about table tennis but evidence only mentions tennis), say the history does not mention it and stop.

If the evidence has conflicting values for the time asked about, state both with their dates.
When the question asks about a time not established in the evidence, say so.
Answer from the chain entry that matches the asked time; if the question does not specify a time, use the latest active fact.

Be concise and do not explain your reasoning."""

# v3c: v3b plus partial-evidence answering; false-premise abstention preserved
SEMANTIC_SYSTEM_V3C = """You answer questions using only the supplied semantic-memory evidence.
Each fact has a date, role, status, value, and evidence quote. Facts may form dated chains showing value history (e.g., v1 (2023-05-02) -> v2 (2023-08-10)).

When the evidence supports answering the question's subject (even if the exact wording or attribute differs), provide the answer from the evidence.
When the evidence is partial but points to an answer, give the best supported answer first, then add at most one short clause naming what is uncertain. Draw direct inferences from dated facts and from the user's own statements; do not decline only because a detail is implied rather than stated word for word.
For counts, totals, and lists, include every matching item the evidence states and give the result.
For advice or recommendation requests, use any personal detail in the evidence that bears on the request.
Only abstain if no selected fact or snippet bears on the question's subject.

Preserve false-premise abstention: if the question asks about a distinctly different entity than what the evidence describes (e.g., question asks about 30-gallon tank but evidence only mentions 20-gallon tank, or question asks about table tennis but evidence only mentions tennis), say the history does not mention it and stop.
If the question needs a value for an item, event, or person that the evidence never mentions, say which part is missing instead of guessing it.

If the evidence has conflicting values for the time asked about, state both with their dates.
When the question asks about a time not established in the evidence, say so.
Answer from the chain entry that matches the asked time; if the question does not specify a time, use the latest active fact.

Be concise and do not explain your reasoning."""

THREADLINE_INFER_V1 = """Inference policy (threadline-infer-v1):
- selector_premise and selector_missing are a retrieval guess, not evidence. Check them against the facts and snippets before declining.
- When the evidence names a specific place, item, person, or event and the question asks for a broader attribute of it (the state or country a named city is in, what kind of thing a named item is, whether someone has done an activity the evidence shows them doing, how many of the described events happened), answer with that attribute and name the supporting detail in one short clause.
- For counts and lists, combine every matching item or event across all facts and snippets and give the result; do not decline because the items are spread across sessions.
- Never treat a different named entity as the one asked about, even a related one: a different item (golf clubs vs tennis rackets), size (two-bedroom vs three-bedroom), place (Brooklyn vs Queens), person (brother vs cousin), or title (Product Lead vs Senior Product Manager) means the history does not mention it; say so and stop.
- If a total or comparison needs a value the evidence never gives for one of its parts, say which part is missing.
- Abstain only when the question's topic or named entity is absent from the evidence."""

# Default to v3a for backwards compatibility (will be changed to v3b by config)
SEMANTIC_SYSTEM = SEMANTIC_SYSTEM_V3A
FACT_SELECTOR_SYSTEM = """Select the smallest set of fact IDs needed to answer the question.
Use DATE, ROLE, STATUS, VALUE, and EVIDENCE. Assistant-role facts count when they state a concrete detail.
Include every fact required to connect multiple sessions, compare preferences, or reason about time.
Prefer including the full dated value history (showing the chain) for a matched key rather than only the latest.

Return a JSON object with:
- "ids": array of fact IDs (at most 12)
- "premise": "supported" if all entities/qualifiers/quantities in the question match the evidence, "partial" if only some match, "unsupported" if key elements are missing or different
- "missing": array of question elements not found in the evidence (e.g., ["30-gallon tank", "table tennis"])

Do not answer the question."""


def _get_semantic_prompt(answer_prompt_version: str = "v3a") -> str:
    """Get the semantic answer prompt for the specified version."""
    if answer_prompt_version == "v3a":
        return SEMANTIC_SYSTEM_V3A
    elif answer_prompt_version == "v3b":
        return SEMANTIC_SYSTEM_V3B
    elif answer_prompt_version == "v3c":
        return SEMANTIC_SYSTEM_V3C
    else:
        raise ValueError(f"Unknown answer_prompt version: {answer_prompt_version}")


def _with_question_date(system: str, question_date: str | None) -> str:
    """Append QUESTION_DATE in the shared semantic-arm format."""
    return f"{system}\n\nQUESTION_DATE: {question_date}" if question_date else system


def _answer_system(config: "SemanticSmokeConfig") -> str:
    prompt = _get_semantic_prompt(config.answer_prompt)
    if config.answer_inference == "threadline-infer-v1":
        prompt += "\n\n" + THREADLINE_INFER_V1
    return prompt


def _baseline_system(item: dict[str, Any], baseline_question_date: str) -> str:
    if baseline_question_date == "on":
        return _with_question_date(SYSTEM, item.get("question_date"))
    if baseline_question_date == "off":
        return SYSTEM
    raise ValueError(f"Unknown baseline_question_date: {baseline_question_date}")


def _prompt_hash(answer_prompt_version: str = "v3a", preference_trigger: str = "v2", baseline_question_date: str = "off", abstain_detector: str = "v1", answer_selector_hints: str = "show", *, session_cue: str = "none", cue_expansion: str = "none", cue_weight: float = 0.5, retrieval_control: str = "threadline-oneshot-v1", catalog_depth: str = "threadline-fixed200-v1", version_policy: str = "threadline-flat-v1", answer_inference: str = "none", entity_gather: str = "none") -> str:
    """Compute a compatibility hash for prompts and answer-time policy flags."""
    # The preference policy changes the fact catalog exposed to selection, so it
    # is part of checkpoint compatibility even though it is not prompt text.
    semantic_prompt = _get_semantic_prompt(answer_prompt_version)
    combined = (
        f"{FACT_EXTRACTION_SYSTEM}\n{FACT_SELECTOR_SYSTEM}\n{semantic_prompt}\n{JUDGE_SYSTEM}"
        f"\nanswer_prompt:{answer_prompt_version}\npreference_trigger:{preference_trigger}"
    )
    if baseline_question_date != "off":
        combined += f"\nbaseline_system:{SYSTEM}\nbaseline_question_date:{baseline_question_date}"
    if abstain_detector != "v1":
        combined += f"\nabstain_detector:{abstain_detector}"
    if answer_selector_hints != "show":
        combined += f"\nanswer_selector_hints:{answer_selector_hints}"
    if session_cue != "none":
        combined += f"\nsession_cue:{session_cue}"
    if cue_expansion != "none":
        combined += f"\ncue_expansion:{cue_expansion}\ncue_system:{THREADLINE_CUE_EXPANSION_SYSTEM}\ncue_weight:{cue_weight:g}"
    if retrieval_control != "threadline-oneshot-v1":
        combined += f"\nretrieval_control:{retrieval_control}"
    if catalog_depth != "threadline-fixed200-v1":
        combined += f"\ncatalog_depth:{catalog_depth}"
    if version_policy != "threadline-flat-v1":
        combined += f"\nversion_policy:{version_policy}"
    if answer_inference != "none":
        combined += f"\nanswer_inference:{answer_inference}\ninference_system:{THREADLINE_INFER_V1}"
    if entity_gather != "none":
        combined += f"\nentity_gather:{entity_gather}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def _answer_abstained(answer_text: str) -> bool:
    """Detect if an answer abstains (does not provide information)."""
    answer_lower = answer_text.lower().strip()
    abstention_phrases = [
        "does not mention",
        "do not mention",
        "history does not",
        "evidence does not",
        "facts do not",
        "no information",
        "not mentioned",
        "cannot find",
        "cannot answer",
        "insufficient information",
    ]
    return any(phrase in answer_lower for phrase in abstention_phrases)


_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "′": "'"})
_CONTRACTIONS = ((re.compile(r"\bcan't\b"), "cannot"), (re.compile(r"\bwon't\b"), "will not"), (re.compile(r"\b(\w+)n't\b"), r"\1 not"))
_ABSTAIN_PATTERNS_V2: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("v1_phrase", re.compile(r"does not mention|do not mention|history does not|evidence does not|facts do not|no information|not mentioned|cannot find|cannot answer|insufficient information")),
    ("source_does_not_verb", re.compile(r"\b(?:does|do|did) not (?:mention|say|specify|establish|confirm|indicate|state|show|record|include|provide|contain|identify)\b")),
    ("is_not_participle", re.compile(r"\b(?:is|are|was|were) not (?:mentioned|specified|established|confirmed|stated|recorded|provided|identified|given|known|clear)\b")),
    ("has_not_been_participle", re.compile(r"\b(?:has|have) not been (?:mentioned|specified|established|confirmed|stated|recorded|provided|identified|given)\b")),
    ("cannot_be_determined", re.compile(r"\bcannot be (?:determined|calculated|confirmed|established|answered|compared|known)\b")),
    ("i_cannot_verb", re.compile(r"\b(?:cannot|unable to) (?:determine|calculate|compare|confirm|answer|tell|say|establish|know)\b")),
    ("not_enough_information", re.compile(r"\b(?:not enough|insufficient|no) (?:information|evidence|details?|record)\b|\bdo not have enough\b")),
)


def abstain_markers_v2(answer_text: str) -> list[str]:
    """Return names of detected abstention or hedge markers."""
    normalized = str(answer_text).translate(_APOSTROPHES).lower()
    for pattern, replacement in _CONTRACTIONS:
        normalized = pattern.sub(replacement, normalized)
    normalized = " ".join(normalized.split())
    return [name for name, pattern in _ABSTAIN_PATTERNS_V2 if pattern.search(normalized)]


ABSTAIN_DETECTORS = {
    "v1": lambda answer: ["v1_phrase"] if _answer_abstained(str(answer)) else [],
    "v2": abstain_markers_v2,
}


def session_observed(date: str, index: int) -> tuple[float, str]:
    """Use the source session date. Fall back to chronology when the date cannot be parsed."""
    label = " ".join(str(date).split())[:80]
    match = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[ T](\d{1,2}):(\d{2}))?", label)
    if match is None:
        return float(index), label
    year, month, day, hour, minute = match.groups()
    try:
        stamp = datetime(int(year), int(month), int(day), int(hour or 0), int(minute or 0))
    except ValueError:
        return float(index), label
    return float(calendar.timegm(stamp.utctimetuple())), label


def render_fact_catalog(facts: list[dict[str, Any]]) -> str:
    """Chronological ledger preview showing dated chains. Values and quotes are clipped so selection stays bounded."""
    def clip(text: object, limit: int) -> str:
        compact = " ".join(str(text).split())
        return compact if len(compact) <= limit else compact[: limit - 1] + "…"

    # Build chains: group facts by subject+predicate, following supersedes links
    by_id = {fact["id"]: fact for fact in facts}
    chains: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for fact in facts:
        key = (fact["subject"], fact["predicate"])
        if key not in chains:
            chains[key] = []
        chains[key].append(fact)

    # Sort each chain by observed_at, then by supersedes relationship
    for key in chains:
        chain = chains[key]
        # Sort chronologically first
        chain.sort(key=lambda f: (f["observed_at"], f["id"]))

    lines: list[str] = []
    for fact in sorted(facts, key=lambda item: (item["observed_at"], item["id"])):
        when = fact.get("observed_on") or f"{fact['observed_at']:.0f}"
        supersedes_info = f" SUPERSEDES={fact['supersedes']}" if fact.get("supersedes") else ""
        entity_info = f" ENTITY={clip(fact['entity'], 80)}" if fact.get("entity") else ""
        lines.append(
            f"ID={fact['id']} DATE={when} ROLE={fact.get('source_role') or 'user'} STATUS={fact.get('status') or 'active'}{supersedes_info}{entity_info} "
            f"SUBJECT={clip(fact['subject'], 80)} PREDICATE={clip(fact['predicate'], 80)} "
            f"VALUE={clip(fact['value'], 500)} EVIDENCE={clip(fact.get('evidence') or '', 240)}"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class SemanticSmokeConfig:
    cases_per_category: int = 1
    seed: int = 20261006
    cap_usd: float = 7.50
    max_state_chars: int = 48_000
    retrieval: str = "lexical"
    require_independent_judge: bool = False
    ingest_policy: str = "eager"  # eager | incremental | lazy
    use_prefilter: bool = True
    use_snippet_fallback: bool = True
    workers: int = 1
    max_retries: int = 6
    ingest_workers: int = 1
    threadline_ingest_schedule: str | None = None
    threadline_ingest_fanout: str = "session"
    threadline_extract_cache: Path | None = None
    threadline_extract_cache_mode: str = "off"
    max_inflight: int = 16  # Global concurrency limit across all workers
    store_context: bool = False  # Store full rendered context text in report
    abstain_retry: bool = True  # Retry with snippet fallback if answer abstains despite supported premise
    answer_prompt: str = "v3b"  # v3a (strict) or v3b (calibrated for paraphrased answers)
    lazy_observed_order: str = "lazy-list-v1"
    session_ranker: str = "bm25-v1"
    preference_trigger: str = "v2"
    baseline_question_date: str = "on"
    abstain_detector: str = "v1"
    answer_selector_hints: str = "show"
    session_cue: str = "none"
    cue_expansion: str = "none"
    cue_weight: float = 0.5
    retrieval_control: str = "threadline-oneshot-v1"
    catalog_depth: str = "threadline-fixed200-v1"
    version_policy: str = "threadline-flat-v1"
    answer_inference: str = "none"
    entity_gather: str = "none"
    case_ids_filter: tuple[str, ...] = ()


def _validate_mechanism_config(config: SemanticSmokeConfig) -> None:
    """Reject invalid experimental combinations before a provider is contacted."""
    enabled = any((config.session_cue != "none", config.cue_expansion != "none", config.retrieval_control != "threadline-oneshot-v1", config.catalog_depth != "threadline-fixed200-v1", config.version_policy != "threadline-flat-v1", config.answer_inference != "none", config.entity_gather != "none"))
    if enabled and config.retrieval == "lexical":
        raise ValueError("Threadline v4 mechanisms require retrieval='model'.")
    if config.cue_expansion != "none" and config.session_ranker != "bm25-v1":
        raise ValueError("cue expansion requires session_ranker='bm25-v1'.")
    if config.cue_expansion == "none" and config.cue_weight != 0.5:
        raise ValueError("cue_weight differs from 0.5 but cue_expansion is disabled.")
    if not 0 < config.cue_weight <= 1:
        raise ValueError("cue_weight must be in (0, 1].")
    if config.version_policy not in VERSION_POLICIES:
        raise ValueError(f"Unknown version_policy: {config.version_policy}")
    if config.answer_inference not in ("none", "threadline-infer-v1"):
        raise ValueError(f"Unknown answer_inference: {config.answer_inference}")
    if config.answer_inference != "none" and (config.answer_prompt != "v3b" or config.retrieval != "model"):
        raise ValueError("threadline-infer-v1 requires answer_prompt='v3b' and retrieval='model'.")
    if config.entity_gather not in ("none", "threadline-hub-gather-v1"):
        raise ValueError(f"Unknown entity_gather: {config.entity_gather}")
    if config.ingest_workers < 1:
        raise ValueError("ingest_workers must be at least 1.")
    if config.threadline_ingest_schedule not in (None, "threadline-serial-digest-v1", "threadline-parallel-v1", "threadline-wave-digest-v1"):
        raise ValueError(f"Unknown ingestion schedule: {config.threadline_ingest_schedule}")
    if config.threadline_ingest_fanout not in ("session", "chunk"):
        raise ValueError(f"Unknown ingestion fanout: {config.threadline_ingest_fanout}")
    if config.threadline_ingest_fanout == "chunk" and _resolved_ingest_schedule(config) != "threadline-parallel-v1":
        raise ValueError("chunk fanout is supported only with threadline-parallel-v1.")
    if config.threadline_extract_cache_mode not in ("off", "record", "reuse"):
        raise ValueError(f"Unknown extraction cache mode: {config.threadline_extract_cache_mode}")
    if config.threadline_extract_cache_mode != "off" and config.threadline_extract_cache is None:
        raise ValueError("--threadline-extract-cache is required when extraction cache mode is enabled.")


def _resolved_ingest_schedule(config: SemanticSmokeConfig) -> str:
    schedule = config.threadline_ingest_schedule
    if schedule is not None:
        return schedule
    return "threadline-serial-digest-v1" if config.ingest_workers == 1 else "threadline-parallel-v1"


def _model_fact_context(provider: Provider, model: str, memory: SemanticMemory, query: str, question_date: str | None = None, use_prefilter: bool = True, preference_trigger: str = "v2", answer_selector_hints: str = "show", cue_terms: tuple[str, ...] = (), cue_weight: float = 0.5, max_facts: int = 200) -> tuple[dict[str, Any], Usage, dict[str, Any], list[int]]:
    facts_for_selector, prefilter_meta = _prefilter_for_selector(
        memory, query, use_prefilter, preference_trigger,
        cue_terms=cue_terms, cue_weight=cue_weight, max_facts=max_facts,
    )
    return _select_from_catalog(provider, model, memory, query, question_date,
                                facts_for_selector, prefilter_meta, answer_selector_hints)


def _prefilter_for_selector(memory: SemanticMemory, query: str, use_prefilter: bool,
                            preference_trigger: str = "v2", *, cue_terms: tuple[str, ...] = (),
                            cue_weight: float = 0.5, max_facts: int = 200) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    facts = memory.runtime.memory_facts("case", include_superseded=True)
    if use_prefilter:
        prefilter_config = PrefilterConfig(max_facts=max_facts,
            preference_quota=6 if max_facts == THREADLINE_CATALOG_TIER1 else 20,
            temporal_quota=6 if max_facts == THREADLINE_CATALOG_TIER1 else 20,
            preference_trigger=preference_trigger)
        return prefilter_facts(query, facts, config=prefilter_config, cue_terms=cue_terms, cue_weight=cue_weight)
    return facts, {"prefilter_size": len(facts), "top_score": 0.0, "fallback": False,
                   "preference_quota_fired": False}


def _select_from_catalog(provider: Provider, model: str, memory: SemanticMemory, query: str,
                         question_date: str | None, facts_for_selector: list[dict[str, Any]],
                         prefilter_meta: dict[str, Any], answer_selector_hints: str = "show") -> tuple[dict[str, Any], Usage, dict[str, Any], list[int]]:
    manifest = render_fact_catalog(facts_for_selector)
    question_prompt = f"QUESTION:\n{query}\n"
    if question_date:
        question_prompt += f"QUESTION_DATE: {question_date}\n"
    question_prompt += f"\nFACTS:\n{manifest}\n\nRESPONSE:"
    result = provider.complete(model=model, system=FACT_SELECTOR_SYSTEM, user=question_prompt)
    by_id = {str(fact["id"]): fact for fact in facts_for_selector}
    ids, selector_meta = parse_selected_ids(result.text, set(by_id), 12)
    selected = [by_id[fact_id] for fact_id in ids]
    selected_ids = [int(fact_id) for fact_id in ids if fact_id.isdigit()]

    # Merge prefilter metadata into selector metadata
    selector_meta.update(prefilter_meta)

    if not selected:
        fallback = memory.recall("case", query)
        context = memory.context_for_facts(query, fallback.facts, confidence=fallback.confidence, expanded=fallback.expanded, strategy="typed-fact-hybrid-fallback-v2")
        fallback_ids = [fact["id"] for fact in fallback.facts]
        return context, result.usage, selector_meta, fallback_ids
    # Use actual fact confidences instead of hard-coded 1.0
    avg_confidence = sum(fact.get("confidence", 1.0) for fact in selected) / len(selected) if selected else 0.0
    context = memory.context_for_facts(query, selected, confidence=round(avg_confidence, 4), expanded=False, strategy="model-selected-typed-facts-v1")
    # Add selector metadata to context
    if answer_selector_hints not in ("show", "hide"):
        raise ValueError(f"Unknown answer_selector_hints: {answer_selector_hints}")
    if answer_selector_hints == "show":
        context["selector_premise"] = selector_meta.get("premise", "unknown")
        context["selector_missing"] = selector_meta.get("missing", [])
    return context, result.usage, selector_meta, selected_ids


@dataclass(frozen=True)
class _PreparedSession:
    """A write-free extraction plan for one source session.

    SQLite access and fact persistence deliberately stay on the caller thread.
    This makes fact IDs, watermark writes, and supersedes chains independent of
    worker completion order.
    """

    index: int
    source_session_id: str
    observed_at: float
    observed_on: str
    chunks: tuple[tuple[int, str, str], ...]
    skipped_chunks: int


def _prepare_session_extraction(
    memory: SemanticMemory, session_id: str, date: str, session: list[dict[str, str]],
    index: int, ingest_config: IngestConfig,
) -> _PreparedSession:
    """Read watermarks serially and build immutable chunk prompts for workers."""
    chunk_config = ingest_config.chunk_config
    chunks = _chunk_session(session_id, date, session, chunk_config or ChunkConfig())
    pending: list[tuple[int, str, str]] = []
    skipped = 0
    for chunk_index, chunk_text in chunks:
        content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
        if memory.runtime.check_watermark("case", str(session_id), chunk_index, content_hash):
            skipped += 1
        else:
            pending.append((chunk_index, chunk_text, content_hash))
    observed_at, observed_on = session_observed(date, index)
    return _PreparedSession(index, str(session_id), observed_at, observed_on, tuple(pending), skipped)


def _extract_prepared_session(
    extractor: OpenAIFactExtractor, prepared: _PreparedSession,
) -> tuple[int, list[tuple[int, str, list[Any], Usage]]]:
    """Perform model calls only. This function must not touch runtime or memory."""
    extracted: list[tuple[int, str, list[Any], Usage]] = []
    for chunk_index, chunk_text, content_hash in prepared.chunks:
        drafts, usage = extractor.extract(chunk_text)
        extracted.append((chunk_index, content_hash, drafts, usage))
    return prepared.index, extracted


def _extract_prepared_chunk(extractor: Any, prepared: _PreparedSession, chunk: tuple[int, str, str]):
    """Extract one prepared chunk and return its owning session index."""
    chunk_index, chunk_text, content_hash = chunk
    drafts, usage = extractor.extract(chunk_text)
    return prepared.index, (chunk_index, content_hash, drafts, usage)


def _extract_prepared_session_with_digest(
    extractor: Any, prepared: _PreparedSession, fact_snapshot: list[dict[str, Any]], max_digest_keys: int,
) -> tuple[int, list[tuple[int, str, list[Any], Usage]]]:
    """Extract a wave session with wave-start facts plus its own prior drafts."""
    extracted: list[tuple[int, str, list[Any], Usage]] = []
    own_facts: list[dict[str, Any]] = []
    for chunk_index, chunk_text, content_hash in prepared.chunks:
        digest = _generate_digest_from_facts(
            [*fact_snapshot, *own_facts], max_keys=max_digest_keys,
        )
        prompt = f"PRIOR FACTS:\n{digest}\n\n{chunk_text}" if digest else chunk_text
        drafts, usage = extractor.extract(prompt)
        extracted.append((chunk_index, content_hash, drafts, usage))
        own_facts.extend({
            "subject": draft.subject, "predicate": draft.predicate, "value": draft.value,
            "entity": draft.entity, "observed_at": prepared.observed_at,
            "observed_on": prepared.observed_on, "source_role": draft.source_role,
            "status": "active",
        } for draft in drafts)
    return prepared.index, extracted


def _persist_prepared_session(
    memory: SemanticMemory, prepared: _PreparedSession,
    extracted: list[tuple[int, str, list[Any], Usage]],
) -> list[Usage]:
    """Persist one session serially, in source chunk order."""
    usages: list[Usage] = []
    for chunk_index, content_hash, drafts, usage in extracted:
        memory.remember(
            "case", drafts, source=f"session:{prepared.source_session_id}:chunk:{chunk_index}",
            observed_at=prepared.observed_at, observed_on=prepared.observed_on,
        )
        memory.runtime.set_watermark("case", prepared.source_session_id, chunk_index, content_hash)
        usages.append(usage)
    return usages


def _run_case_from_memory(provider: Provider, model: str, item: dict[str, Any], config: SemanticSmokeConfig, *, _runtime: Runtime, _memory: SemanticMemory, _ingest_usages: list[Usage] | None = None, _selector_meta: dict[str, Any] | None = None) -> tuple[object, list[Usage], list[Usage], int, dict[str, Any], list[int], str]:
    """Run the six configured retrieval stages over a case memory."""
    runtime, memory = _runtime, _memory
    threadline_store = ThreadlineMemory.for_item(item, memory)
    if config.entity_gather != "none":
        from threadline.gather import ThreadlineGather
        gatherer = ThreadlineGather()
    else:
        gatherer = None
    sessions = list(zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]))
    state = ThreadlineRetrievalState(
        query=item["question"], question_date=item.get("question_date"),
        question_type=item.get("question_type", ""),
        selector_meta=dict(_selector_meta or {}), ingest_usages=list(_ingest_usages or []),
    )
    pipeline = pipeline_from_config(config)
    stage_latency_ms: dict[str, int] = dict((_selector_meta or {}).get("_threadline_latency_ms", {}))

    def record_stage(name: str, started: float) -> None:
        stage_latency_ms[name] = stage_latency_ms.get(name, 0) + round((time.perf_counter() - started) * 1000)

    def plan_time(state, _store, _ctx):
        state.time_window = ThreadlineCue.parse_time_window(state.query, state.question_date)
        state.selector_meta["plan"] = {"time_window": state.time_window.as_row() if state.time_window else None}
        return state

    def plan_cues(state, _store, _ctx):
        started = time.perf_counter()
        cues, usage, error = ThreadlineCue.expand(provider, model, state.query, state.question_date)
        record_stage("cue", started)
        state.cues = cues
        state.cue_terms = ThreadlineCue.cue_terms(cues, state.query)
        state.prefilter_cue_terms = ThreadlineCue.prefilter_cue_terms(cues, state.query)
        state.cue_parse_error = error
        state.plan_usages.append(usage)
        state.selector_meta.setdefault("plan", {}).update({
            "cues": cues, "cue_terms": list(state.cue_terms), "cue_parse_error": error,
            "cue_input_tokens": usage.input_tokens, "cue_output_tokens": usage.output_tokens,
        })
        return state

    def candidates_stage(state, store, _ctx):
        if config.ingest_policy == "lazy":
            ids = rank_sessions_with_cues(item, 8, ranker=config.session_ranker,
                cue_terms=state.cue_terms, cue_weight=config.cue_weight, window=state.time_window)
            selected = set(ids)
            lazy_sessions = [(index, str(sid), date, turns)
                for index, (sid, date, turns) in enumerate(sessions, start=1) if str(sid) in selected]
            started = time.perf_counter()
            state.ingest_usages.extend(store.facts.ingest_sessions(provider, model, lazy_sessions, config))
            record_stage("ingest", started)
            state.selector_meta["lazy_ingested_sessions"] = [sid for _, sid, _, _ in lazy_sessions]
        elif config.ingest_policy not in ("eager", "incremental"):
            raise ValueError(f"Unknown ingest_policy: {config.ingest_policy}")
        if state.time_window is not None or state.cue_terms:
            state.snippet_session_ids = rank_sessions_with_cues(item, 4, ranker=config.session_ranker,
                cue_terms=state.cue_terms, cue_weight=config.cue_weight, window=state.time_window)
        return state

    def rank_fixed(state, store, _ctx):
        state.catalog, state.prefilter_meta = _prefilter_for_selector(
            store.facts.memory, state.query, config.use_prefilter, config.preference_trigger,
            cue_terms=tuple(state.prefilter_cue_terms), cue_weight=config.cue_weight,
        )
        _gather_into_catalog(state, store, gatherer)
        return state

    def rank_adaptive(state, store, _ctx):
        full, meta_full = _prefilter_for_selector(
            store.facts.memory, state.query, config.use_prefilter, config.preference_trigger,
            cue_terms=tuple(state.prefilter_cue_terms), cue_weight=config.cue_weight,
        )
        if meta_full.get("fallback") or len(full) <= THREADLINE_CATALOG_TIER1:
            state.catalog, state.prefilter_meta = full, meta_full
            _gather_into_catalog(state, store, gatherer)
            state.row_extra["catalog"] = ThreadlineCatalog.row(tier="fixed", tier1_size=None, tier2_size=len(full))
            return state
        tier1, meta1 = _prefilter_for_selector(
            store.facts.memory, state.query, config.use_prefilter, config.preference_trigger,
            cue_terms=tuple(state.prefilter_cue_terms), cue_weight=config.cue_weight,
            max_facts=THREADLINE_CATALOG_TIER1,
        )
        state.catalog, state.prefilter_meta, state.escalation_catalog = tier1, meta1, full
        _gather_into_catalog(state, store, gatherer)
        state.row_extra["_catalog_meta_full"] = meta_full
        state.row_extra["_catalog_tier1_size"] = len(tier1)
        return state

    def select_model(state, store, _ctx):
        started = time.perf_counter()
        context, usage, meta, ids = _select_from_catalog(
            provider, model, store.facts.memory, state.query, state.question_date,
            state.catalog, state.prefilter_meta, config.answer_selector_hints,
        )
        state.context, state.selected_ids = context, ids
        state.selector_meta.update(meta)
        state.selector_usages.append(usage)
        record_stage("select", started)
        if state.escalation_catalog is not None and ThreadlineCatalog.should_escalate(meta, ids):
            meta_full = state.row_extra.pop("_catalog_meta_full")
            started = time.perf_counter()
            context, usage, meta, ids = _select_from_catalog(
                provider, model, store.facts.memory, state.query, state.question_date,
                state.escalation_catalog, meta_full, config.answer_selector_hints,
            )
            state.context, state.selected_ids = context, ids
            state.selector_meta.update(meta)
            state.selector_usages.append(usage)
            record_stage("escalate", started)
            state.row_extra["catalog"] = ThreadlineCatalog.row(
                tier="escalated", tier1_size=state.row_extra.pop("_catalog_tier1_size"),
                tier2_size=meta.get("prefilter_size", len(state.escalation_catalog)),
            )
        elif state.escalation_catalog is not None:
            size = state.row_extra.pop("_catalog_tier1_size")
            state.row_extra.pop("_catalog_meta_full", None)
            state.row_extra["catalog"] = ThreadlineCatalog.row(tier="tier1", tier1_size=size, tier2_size=len(state.escalation_catalog))
        return state

    def select_recall(state, store, _ctx):
        # Recall remains the answer middleware's lexical path, matching legacy behavior.
        return state

    def verify_oneshot(state, store, _ctx):
        if config.retrieval != "model":
            return state
        gather_meta = state.row_extra.get("_gather_meta")
        if gather_meta is not None:
            candidate_facts = gather_meta.get("facts", [])
            existing_ids = {int(value) for value in state.selected_ids}
            additions = [fact for fact in candidate_facts if int(fact["id"]) not in existing_ids]
            additions = additions[:max(0, 12 - len(existing_ids))]
            if additions:
                ledger = runtime.memory_facts("case", include_superseded=True)
                by_id = {int(fact["id"]): fact for fact in ledger}
                merged = [by_id[int(value)] for value in state.selected_ids if int(value) in by_id]
                merged.extend(by_id[int(fact["id"])] for fact in additions if int(fact["id"]) in by_id)
                context = memory.context_for_facts(
                    state.query, merged, confidence=(state.context or {}).get("confidence", 0.0),
                    expanded=(state.context or {}).get("expanded", False),
                    strategy=(state.context or {}).get("strategy", "model-selected-typed-facts-v1"),
                )
                for key in ("selector_premise", "selector_missing"):
                    if key in (state.context or {}):
                        context[key] = state.context[key]
                state.context = context
                state.selected_ids.extend(int(fact["id"]) for fact in additions)
                gather_meta["added_ids"] = [int(fact["id"]) for fact in additions]
            else:
                gather_meta["added_ids"] = []
            state.row_extra["gather"] = {key: value for key, value in gather_meta.items() if key != "facts"}
            state.row_extra.pop("_gather_meta", None)
        if config.version_policy != "threadline-flat-v1":
            state.context, versions_row = ThreadlineVersions(config.version_policy).apply(
                state.context or {}, runtime.memory_facts("case", include_superseded=True))
            state.row_extra["versions"] = versions_row
        premise = state.selector_meta.get("premise", "unknown")
        fallback = bool(state.selector_meta.get("fallback", False))
        score = state.selector_meta.get("top_score", 1.0)
        temporal = "temporal" in state.question_type.lower() or "reasoning" in state.question_type.lower()
        multi = "multi-session" in state.question_type.lower()
        should_fallback = premise in ("partial", "unsupported") or fallback or score < 1.0 or temporal or multi
        if config.use_snippet_fallback and should_fallback:
            ids = state.snippet_session_ids
            base_ids = ids if ids is not None else rank_sessions_with_cues(item, 4, ranker=config.session_ranker,
                    cue_terms=state.cue_terms, cue_weight=config.cue_weight, window=state.time_window)
            newly_verified = state.row_extra.pop("_verify_sessions", [])
            ids = list(dict.fromkeys(list(newly_verified) + list(base_ids)))[:4] if newly_verified else base_ids
            _, packet = threadline_store.episodes.packet(4, 30_000, ranker=config.session_ranker, session_ids=ids)
            state.snippet_text = packet[:20_000]
            state.snippet_fallback_fired = True
            state.snippet_fallback_reason = f"premise={premise}, prefilter_fallback={fallback}, score={score:.2f}, temporal={temporal}, multi={multi}"
            if state.time_window is not None or state.cue_terms:
                state.snippet_session_ids = ids
        return state

    def verify_retrieve_again(state, store, _ctx):
        if config.retrieval != "model":
            return state
        first_usage = state.selector_usages[-1] if state.selector_usages else Usage(0, 0)
        should_run, reason = ThreadlineVerify.should_run(state.selector_meta, first_usage.input_tokens or 0)
        candidates: list[str] = []
        round_meta = None
        round_usage = Usage(0, 0)
        accepted = False
        round2_ran = False
        new_fact_ids: list[int] = []
        query2 = state.query + " " + " ".join(str(value).strip() for value in state.selector_meta.get("missing", []) if isinstance(value, str) and value.strip())
        round_query_terms = list(dict.fromkeys(re.findall(r"[a-z0-9]{3,}", query2.lower()))) if should_run else []
        if should_run and config.ingest_policy != "lazy":
            reason = "no_new_sessions"
        elif should_run and config.ingest_policy == "lazy":
            missing = [str(value).strip() for value in state.selector_meta.get("missing", []) if isinstance(value, str) and value.strip()]
            candidates = rank_sessions_with_cues({**item, "question": query2}, THREADLINE_VERIFY_EXTRA_SESSIONS,
                ranker=config.session_ranker, cue_terms=state.cue_terms, cue_weight=config.cue_weight,
                window=state.time_window, exclude=state.selector_meta.get("lazy_ingested_sessions", []))
            source = {str(sid): (index, str(sid), date, turns) for index, (sid, date, turns) in enumerate(sessions, start=1)}
            from threadline.longmemeval import _rank_tokens, _words
            tokenize = _rank_tokens if config.session_ranker == "bm25-v1" else _words
            query_terms = set(tokenize(query2)) | set(state.cue_terms)
            candidates = [sid for sid in candidates if query_terms & set(tokenize(" ".join(str(turn["content"]) for turn in source[sid][3])))]
            if not candidates:
                reason = "no_new_sessions"
        if should_run and (config.ingest_policy != "lazy" or candidates):
            if config.ingest_policy == "lazy":
                old_ids = {fact["id"] for fact in runtime.memory_facts("case", include_superseded=True)}
                ingest_list = sorted((source[sid] for sid in candidates), key=lambda row: row[0])
                started = time.perf_counter()
                state.ingest_usages.extend(store.facts.ingest_sessions(provider, model, ingest_list, config))
                record_stage("verify_ingest", started)
                state.row_extra["_verify_sessions"] = list(candidates)
                new_fact_ids = sorted(fact["id"] for fact in runtime.memory_facts("case", include_superseded=True) if fact["id"] not in old_ids)
            catalog, meta_full = _prefilter_for_selector(store.facts.memory, query2, config.use_prefilter,
                config.preference_trigger, cue_terms=tuple(state.prefilter_cue_terms), cue_weight=config.cue_weight)
            started = time.perf_counter()
            context2, round_usage, round_meta, ids2 = _select_from_catalog(
                provider, model, store.facts.memory, state.query, state.question_date,
                catalog, meta_full, config.answer_selector_hints)
            record_stage("verify_select", started)
            state.selector_usages.append(round_usage)
            accepted = ThreadlineVerify.accept(state.selector_meta, round_meta, state.selected_ids, ids2)
            if accepted:
                state.context, state.selected_ids = context2, ids2
                state.selector_meta.update(round_meta)
                if candidates:
                    state.selector_meta["lazy_ingested_sessions"] = state.selector_meta.get("lazy_ingested_sessions", []) + candidates
            round2_ran = True
            reason = "completed"
        row = ThreadlineVerify.row(fired=round2_ran, reason=reason,
            sessions=candidates if should_run else [], premise=round_meta.get("premise") if round_meta else None,
            new_fact_ids=new_fact_ids if should_run else [], accepted=accepted,
            selector_input_tokens=round_usage.input_tokens or 0, query_terms=round_query_terms)
        if config.retrieval_control == "threadline-verify-v1":
            state.row_extra["verify"] = row
        # The M3 row is attached when the experimental strategy is active; this
        # stage also retains the legacy one-shot snippet decision.
        return verify_oneshot(state, store, _ctx)

    def answer_stage(state, store, _ctx):
        if config.retrieval == "model":
            current, version = runtime.read("case")
            semantic_context = {**(state.context or {})}
            if state.snippet_text is not None:
                semantic_context["raw_snippets"] = state.snippet_text
            runtime.commit("case", {**current, "semantic_memory": semantic_context}, version)
            middleware = ContextMiddleware(runtime, ContextPolicy(max_state_chars=config.max_state_chars))
        elif config.retrieval == "lexical":
            middleware = ContextMiddleware(runtime, ContextPolicy(max_state_chars=config.max_state_chars), memory=memory)
        else:
            raise ValueError(f"Unknown semantic retrieval mode: {config.retrieval}")
        semantic_prompt = _answer_system(config)
        system_prompt = _with_question_date(semantic_prompt, state.question_date)
        t0 = time.perf_counter()
        record = middleware.run(provider, model=model, session_id="case", system=system_prompt, delta=state.query)
        stage_latency_ms["answer"] = round((time.perf_counter() - t0) * 1000)
        state.result, state.rendered_context = record.result, record.frame.user
        return state

    handlers = {
        "threadline-timewindow-v1": plan_time,
        "threadline-cueexpand-v1": plan_cues,
        "threadline-candidates-legacy-v1": candidates_stage,
        "threadline-rank-fixed200-v1": rank_fixed,
        "threadline-rank-adaptive-v1": rank_adaptive,
        "threadline-select-llm-v1": select_model,
        "threadline-select-recall-v1": select_recall,
        "threadline-oneshot-v1": verify_oneshot,
        "threadline-verify-v1": verify_retrieve_again,
        "threadline-answer-middleware-v1": answer_stage,
    }
    context = ThreadlineStageContext(provider, model, config, item, runtime, handlers)
    state = pipeline.run(state, threadline_store, context)
    stage_latency_ms.update(state.stage_latency_ms)
    state.selector_meta["snippet_fallback_fired"] = state.snippet_fallback_fired
    state.selector_meta["snippet_fallback_reason"] = state.snippet_fallback_reason
    if state.snippet_session_ids is not None:
        state.selector_meta["snippet_session_ids"] = state.snippet_session_ids
    for name in ("baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer"):
        stage_latency_ms.setdefault(name, 0)
    state.selector_meta["_extract_cache"] = threadline_store.facts.extract_cache_stats()
    state.selector_meta["_threadline_latency_ms"] = stage_latency_ms
    if state.row_extra:
        state.selector_meta["_threadline"] = state.row_extra
    selector_usages = list(state.plan_usages) + list(state.selector_usages)
    return (state.result, state.ingest_usages, selector_usages,
            len(runtime.memory_facts("case")), state.selector_meta,
            state.selected_ids, state.rendered_context)


def _gather_into_catalog(state: ThreadlineRetrievalState, store: ThreadlineMemory, gatherer: Any) -> None:
    if gatherer is None:
        return
    facts = store.facts.facts(include_superseded=True)
    meta = gatherer.gather(state.query, facts, store.hub)
    gathered = meta.pop("facts")
    ids = {int(fact["id"]) for fact in state.catalog}
    injected = [fact for fact in gathered if int(fact["id"]) not in ids]
    state.catalog.extend(injected)
    if state.escalation_catalog is not None:
        full_ids = {int(fact["id"]) for fact in state.escalation_catalog}
        state.escalation_catalog.extend(fact for fact in gathered if int(fact["id"]) not in full_ids)
    state.row_extra["_gather_meta"] = {**meta, "facts": gathered,
        "injected_ids": [int(fact["id"]) for fact in gathered]}


def _build_case_memory(provider: Provider, model: str, item: dict[str, Any], config: SemanticSmokeConfig, runtime: Runtime) -> tuple[SemanticMemory, list[Usage], dict[str, Any]]:
    """Build one eager case memory. Provider extraction may parallelize; writes are ordered."""
    runtime.create_session("case", {"memory_policy": "typed-fact-hybrid-v2"})
    memory = SemanticMemory(runtime)
    if config.ingest_policy == "lazy":
        return memory, [], {}
    if config.ingest_policy not in ("eager", "incremental"):
        raise ValueError(f"Unknown ingest_policy: {config.ingest_policy}")
    sessions = list(zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]))
    store = ThreadlineFactStore(memory)
    started = time.perf_counter()
    usages = store.ingest_sessions(
        provider, model,
        [(index, str(sid), date, turns) for index, (sid, date, turns) in enumerate(sessions, start=1)],
        config,
    )
    metadata: dict[str, Any] = {"_threadline_latency_ms": {"ingest": round((time.perf_counter() - started) * 1000)}}
    if config.threadline_extract_cache_mode != "off":
        metadata["_extract_cache"] = store.extract_cache_stats()
    return memory, usages, metadata


def _answer_case_from_memory(
    provider: Provider, model: str, item: dict[str, Any], config: SemanticSmokeConfig,
    runtime: Runtime, memory: SemanticMemory, selector_meta: dict[str, Any] | None = None,
    ingest_usages: list[Usage] | None = None,
) -> tuple[object, list[Usage], list[Usage], int, dict[str, Any], list[int], str]:
    """Run the retrieval/answer path against an already built case memory."""
    return _run_case_from_memory(provider, model, item, config, _runtime=runtime, _memory=memory, _ingest_usages=ingest_usages, _selector_meta=selector_meta)


def _ingest_case(provider: Provider, model: str, item: dict[str, Any], config: SemanticSmokeConfig) -> tuple[object, list[Usage], list[Usage], int, dict[str, Any], list[int], str]:
    """Compatibility entry point: build one memory and return the historical seven-tuple."""
    with TemporaryDirectory() as directory:
        runtime = Runtime(directory)
        ingest_started = time.perf_counter()
        memory, usages, selector_meta = _build_case_memory(provider, model, item, config, runtime)
        ingest_latency_ms = round((time.perf_counter() - ingest_started) * 1000)
        result = _answer_case_from_memory(provider, model, item, config, runtime, memory, selector_meta, usages)
        result[4].setdefault("_threadline_latency_ms", {}).setdefault("ingest", ingest_latency_ms)
        if config.threadline_extract_cache_mode != "off":
            build_cache = selector_meta.get("_extract_cache", {})
            answer_cache = result[4].get("_extract_cache", {})
            result[4]["_extract_cache"] = {
                key: int(build_cache.get(key, 0)) + int(answer_cache.get(key, 0))
                for key in ("ingestion_cache_hits", "cached_ingestion_input_tokens", "cached_ingestion_output_tokens")
            }
        return result


def _default_ingest_fn(provider: Provider, model: str, item: dict[str, Any], config: SemanticSmokeConfig):
    """Compatibility wrapper retaining the historical seven-value return contract."""
    return _ingest_case(provider, model, item, config)


def _usage_payload(usage: Usage) -> dict[str, int | None]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "rate_limit_retries": usage.rate_limit_retries,
    }


def _latency_percentiles(values: list[int | float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p90": None}
    ordered = sorted(float(value) for value in values)
    p90_index = max(0, math.ceil(0.90 * len(ordered)) - 1)
    return {"p50": statistics.median(ordered), "p90": ordered[p90_index]}


def _semantic_report(
    *, dataset: Path, model: str, judge_model: str, config: SemanticSmokeConfig,
    price_card: PriceCard, judge_price_card: PriceCard, rows: list[dict[str, Any]],
    planned_cases: int, status: str, operator_provider: str = "unspecified",
    judge_provider: str = "same-as-operator",
) -> dict[str, Any]:
    """Render both final reports and durable partial checkpoints from completed rows."""
    baseline_tokens = sum(row["baseline"]["input_tokens"] or 0 for row in rows)
    semantic_tokens = sum(row["semantic_context"]["input_tokens"] or 0 for row in rows)
    ingestion_tokens = sum(row["ingestion"]["input_tokens"] or 0 for row in rows)
    selection_tokens = sum(row["fact_selection"]["input_tokens"] or 0 for row in rows)
    completed = len(rows)
    total_rate_limit_retries = sum(int(row.get("retry_count_429", 0)) for row in rows)
    semantic_abstained_v2 = sum(bool(row.get("answer_abstained_v2")) for row in rows)
    baseline_abstained_v2 = sum(bool(row.get("baseline", {}).get("abstain_markers_v2")) for row in rows)
    fallback_retry_fired = sum(bool(row.get("fallback_retry_fired")) for row in rows)
    latency_fields = ("baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer")
    latency_summary = {
        "latency_ms": _latency_percentiles([int(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]),
        "baseline_call_ms": _latency_percentiles([int(row["baseline_call_ms"]) for row in rows if row.get("baseline_call_ms") is not None]),
        "answer_latency_ms": _latency_percentiles([int(row["answer_latency_ms"]) for row in rows if row.get("answer_latency_ms") is not None]),
        "breakdown_ms": {
            field: _latency_percentiles([int(row["latency_breakdown_ms"][field]) for row in rows if field in row.get("latency_breakdown_ms", {})])
            for field in latency_fields
        },
    }

    # Compute by_category accuracy
    by_category: dict[str, dict[str, Any]] = {}
    for row in rows:
        cat = row.get("category", "unknown")
        if cat not in by_category:
            by_category[cat] = {"baseline_passed": 0, "semantic_passed": 0, "total": 0}
        by_category[cat]["total"] += 1
        if row["baseline"]["passed"]:
            by_category[cat]["baseline_passed"] += 1
        if row["semantic_context"]["passed"]:
            by_category[cat]["semantic_passed"] += 1

    by_category_summary = {
        cat: {
            "baseline_accuracy": stats["baseline_passed"] / stats["total"] if stats["total"] else None,
            "semantic_accuracy": stats["semantic_passed"] / stats["total"] if stats["total"] else None,
            "cases": stats["total"],
        }
        for cat, stats in by_category.items()
    }

    report = {
        "protocol": {
            "benchmark": "LongMemEval", "dataset": str(dataset), "selection": f"incremental-typed-fact-{config.retrieval}-v3",
            "pipeline": pipeline_from_config(config).as_protocol(),
            "prompt_hash": _prompt_hash(config.answer_prompt, config.preference_trigger, config.baseline_question_date, config.abstain_detector, config.answer_selector_hints, session_cue=config.session_cue, cue_expansion=config.cue_expansion, cue_weight=config.cue_weight, retrieval_control=config.retrieval_control, catalog_depth=config.catalog_depth, version_policy=config.version_policy, answer_inference=config.answer_inference, entity_gather=config.entity_gather),
            "ingest_policy": config.ingest_policy,
            "lazy_observed_order": config.lazy_observed_order,
            "session_ranker": config.session_ranker,
            "preference_trigger": config.preference_trigger,
            "baseline_question_date": config.baseline_question_date,
            "use_prefilter": config.use_prefilter,
            "use_snippet_fallback": config.use_snippet_fallback,
            "abstain_retry": config.abstain_retry,
            "abstain_detector": config.abstain_detector,
            "answer_selector_hints": config.answer_selector_hints,
            "session_cue": config.session_cue,
            "cue_expansion": config.cue_expansion,
            "cue_weight": config.cue_weight,
            "retrieval_control": config.retrieval_control,
            "catalog_depth": config.catalog_depth,
            "version_policy": config.version_policy,
            "answer_inference": config.answer_inference,
            "entity_gather": config.entity_gather,
            "answer_prompt": config.answer_prompt,
            "store_context": config.store_context,
            "workers": config.workers,
            "ingest_workers": config.ingest_workers,
            "ingest_schedule": _resolved_ingest_schedule(config),
            "ingest_fanout": config.threadline_ingest_fanout,
            "extract_cache_mode": config.threadline_extract_cache_mode,
            "max_inflight": config.max_inflight,
            "retry_count_429": total_rate_limit_retries,
            "model": model, "judge_model": judge_model, "cases": completed, "planned_cases": planned_cases,
            "completed_cases": completed, "status": status, "cap_usd": config.cap_usd,
            "operator_provider": operator_provider, "judge_provider": judge_provider,
            "sampling_seed": config.seed, "cases_per_category": config.cases_per_category,
            "max_state_chars": config.max_state_chars,
            "price_card": price_card.__dict__, "judge_price_card": judge_price_card.__dict__,
            "disclosure": "Each source session is model-extracted in chunks into local typed memory. Ingestion is a one-time or incremental pipeline cost and is reported separately from answer-time context. BM25 prefilter selects ~200 facts before LLM selector. Snippet fallback appends lexical context when premise is weak. The same model extracts and answers; the judge is model-based. The full-history baseline receives QUESTION_DATE in its system prompt when baseline_question_date=on, matching the semantic arm.",
        },
        "summary": {
            "baseline_accuracy": sum(bool(row["baseline"]["passed"]) for row in rows) / completed if completed else None,
            "semantic_accuracy": sum(bool(row["semantic_context"]["passed"]) for row in rows) / completed if completed else None,
            "by_category": by_category_summary,
            "baseline_input_tokens": baseline_tokens, "semantic_answer_input_tokens": semantic_tokens,
            "one_time_ingestion_input_tokens": ingestion_tokens,
            "answer_time_fact_selection_input_tokens": selection_tokens,
            "answer_time_input_reduction_pct": (1 - semantic_tokens / baseline_tokens) * 100 if baseline_tokens else None,
            "answer_time_total_reduction_pct": (1 - (semantic_tokens + selection_tokens) / baseline_tokens) * 100 if baseline_tokens else None,
            "reported_cost_usd": sum(float(row["reported_cost_usd"]) for row in rows),
            "retry_count_429": total_rate_limit_retries,
            "semantic_abstained_v2": semantic_abstained_v2,
            "baseline_abstained_v2": baseline_abstained_v2,
            "fallback_retry_fired": fallback_retry_fired,
            "latency": latency_summary,
            "ingestion_cache_hits": sum(int(row.get("ingestion_cache_hits", 0)) for row in rows),
            "cached_ingestion_input_tokens": sum(int(row.get("cached_ingestion_input_tokens", 0)) for row in rows),
            "cached_ingestion_output_tokens": sum(int(row.get("cached_ingestion_output_tokens", 0)) for row in rows),
        },
        "rows": rows,
    }
    if config.case_ids_filter:
        report["protocol"]["case_ids_filter"] = list(config.case_ids_filter)
    return report


def _write_checkpoint(path: Path, report: dict[str, Any]) -> None:
    """Atomically replace a checkpoint only after a complete case has been recorded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(report, indent=2))
    pending.replace(path)


def _resume_rows(
    path: Path, *, dataset: Path, model: str, judge_model: str, config: SemanticSmokeConfig,
    price_card: PriceCard, judge_price_card: PriceCard, planned_cases: int,
    operator_provider: str, judge_provider: str,
) -> list[dict[str, Any]]:
    """Validate a checkpoint before trusting its completed cases and cost accounting."""
    try:
        checkpoint = json.loads(path.read_text())
        protocol = checkpoint["protocol"]
        rows = checkpoint["rows"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot resume invalid checkpoint {path}: {exc}") from exc

    # Check prompt_hash first - refuse resume if prompts changed
    current_hash = _prompt_hash(config.answer_prompt, config.preference_trigger, config.baseline_question_date, config.abstain_detector, config.answer_selector_hints, session_cue=config.session_cue, cue_expansion=config.cue_expansion, cue_weight=config.cue_weight, retrieval_control=config.retrieval_control, catalog_depth=config.catalog_depth, version_policy=config.version_policy, answer_inference=config.answer_inference, entity_gather=config.entity_gather)
    checkpoint_hash = protocol.get("prompt_hash")
    if checkpoint_hash and checkpoint_hash != current_hash:
        raise ValueError(f"Checkpoint {path} has prompt_hash {checkpoint_hash} but current prompts have hash {current_hash}. Prompts have changed; cannot resume.")

    # Support both v2 and v3 selection labels for transition
    selection_label = protocol.get("selection", "")
    expected_label = f"incremental-typed-fact-{config.retrieval}-v3"
    if selection_label not in (expected_label, f"incremental-typed-fact-{config.retrieval}-v2"):
        raise ValueError(f"Checkpoint {path} has selection={selection_label} but expected {expected_label}.")

    # Check ingest_policy if present
    if "ingest_policy" in protocol and protocol["ingest_policy"] != config.ingest_policy:
        raise ValueError(f"Checkpoint {path} has ingest_policy={protocol['ingest_policy']} but expected {config.ingest_policy}.")
    if "lazy_observed_order" in protocol and protocol["lazy_observed_order"] != config.lazy_observed_order:
        raise ValueError(f"Checkpoint {path} has lazy_observed_order={protocol['lazy_observed_order']} but expected {config.lazy_observed_order}.")
    if protocol.get("session_ranker") != config.session_ranker:
        raise ValueError(f"Checkpoint {path} has session_ranker={protocol.get('session_ranker')} but expected {config.session_ranker}.")
    if protocol.get("preference_trigger") != config.preference_trigger:
        raise ValueError(f"Checkpoint {path} has preference_trigger={protocol.get('preference_trigger')} but expected {config.preference_trigger}.")
    expected_schedule = _resolved_ingest_schedule(config)
    checkpoint_schedule = protocol.get("ingest_schedule")
    if checkpoint_schedule is None:
        checkpoint_schedule = "threadline-serial-digest-v1" if int(protocol.get("ingest_workers", 1)) == 1 else "threadline-parallel-v1"
    if checkpoint_schedule != expected_schedule:
        raise ValueError(f"Checkpoint {path} has ingest_schedule={checkpoint_schedule} but expected {expected_schedule}.")
    for key, expected, default in (
        ("ingest_fanout", config.threadline_ingest_fanout, "session"),
        ("extract_cache_mode", config.threadline_extract_cache_mode, "off"),
    ):
        if protocol.get(key, default) != expected:
            raise ValueError(f"Checkpoint {path} has {key}={protocol.get(key)} but expected {expected}.")
    checkpoint_bqd = protocol.get("baseline_question_date", "off")
    if checkpoint_bqd != config.baseline_question_date:
        raise ValueError(f"Checkpoint {path} has baseline_question_date={checkpoint_bqd} but expected {config.baseline_question_date}.")
    if protocol.get("abstain_detector", "v1") != config.abstain_detector:
        raise ValueError(f"Checkpoint {path} has abstain_detector={protocol.get('abstain_detector', 'v1')} but expected {config.abstain_detector}.")
    if protocol.get("answer_selector_hints", "show") != config.answer_selector_hints:
        raise ValueError(f"Checkpoint {path} has answer_selector_hints={protocol.get('answer_selector_hints', 'show')} but expected {config.answer_selector_hints}.")
    for key in ("session_cue", "cue_expansion", "cue_weight", "retrieval_control", "catalog_depth", "version_policy", "answer_inference", "entity_gather"):
        defaults = {"session_cue": "none", "cue_expansion": "none", "cue_weight": 0.5, "retrieval_control": "threadline-oneshot-v1", "catalog_depth": "threadline-fixed200-v1", "version_policy": "threadline-flat-v1", "answer_inference": "none", "entity_gather": "none"}
        if protocol.get(key, defaults[key]) != getattr(config, key):
            raise ValueError(f"Checkpoint {path} has {key}={protocol.get(key)} but expected {getattr(config, key)}.")
    if protocol.get("case_ids_filter", []) != list(config.case_ids_filter):
        raise ValueError(f"Checkpoint {path} has case_ids_filter={protocol.get('case_ids_filter', [])} but expected {list(config.case_ids_filter)}.")

    expected = {
        "dataset": str(dataset), "model": model, "judge_model": judge_model,
        "sampling_seed": config.seed, "cases_per_category": config.cases_per_category,
        "max_state_chars": config.max_state_chars,
        "price_card": price_card.__dict__, "judge_price_card": judge_price_card.__dict__, "planned_cases": planned_cases,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Checkpoint {path} does not match this study's {key}.")
    # Provider identity was added after checkpointing shipped. Old checkpoints
    # are still resumable, but a checkpoint that records identity must agree.
    for key, value in (("operator_provider", operator_provider), ("judge_provider", judge_provider)):
        if key in protocol and protocol[key] != value:
            raise ValueError(f"Checkpoint {path} does not match this study's {key}.")
    if not isinstance(rows, list) or any("reported_cost_usd" not in row for row in rows):
        raise ValueError(f"Checkpoint {path} lacks per-case cost accounting and cannot be resumed safely.")
    case_ids = [str(row.get("case", "")) for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"Checkpoint {path} contains duplicate case IDs.")
    return rows


def _process_case(
    provider: Provider, judge_provider: Provider, model: str, judge_model: str,
    item: dict[str, Any], config: SemanticSmokeConfig, price_card: PriceCard,
    judge_price_card: PriceCard, case_index: int, *, ingest_fn: Any = None,
    record_initial_passed: bool = False, overlap_baseline: bool = True,
) -> tuple[dict[str, Any], float]:
    """Process a single case. Returns (row, row_cost)."""
    start_time = time.perf_counter()
    baseline_system = _baseline_system(item, config.baseline_question_date)
    def complete_baseline():
        baseline_started = time.perf_counter()
        result = provider.complete(model=model, system=baseline_system, user=_prompt(_session_text(item), item["question"]))
        return result, round((time.perf_counter() - baseline_started) * 1000)

    ingest_fn = ingest_fn or _default_ingest_fn
    runtime_started = time.perf_counter()
    if overlap_baseline:
        with ThreadPoolExecutor(max_workers=1) as baseline_executor:
            baseline_future = baseline_executor.submit(complete_baseline)
            semantic, ingest_usages, selector_usages, fact_count, selector_meta, selected_fact_ids, rendered_context = ingest_fn(provider, model, item, config)
            baseline, baseline_call_ms = baseline_future.result()
    else:
        baseline, baseline_call_ms = complete_baseline()
        semantic, ingest_usages, selector_usages, fact_count, selector_meta, selected_fact_ids, rendered_context = ingest_fn(provider, model, item, config)
    runtime_latency_ms = round((time.perf_counter() - runtime_started) * 1000)
    threadline_extra = selector_meta.pop("_threadline", {})
    stage_latencies = dict(selector_meta.pop("_threadline_latency_ms", {}))
    extract_cache = selector_meta.pop("_extract_cache", {})
    cached_input_tokens = int(extract_cache.get("cached_ingestion_input_tokens", 0))
    cached_output_tokens = int(extract_cache.get("cached_ingestion_output_tokens", 0))
    cached_ingestion_cost = _cost(price_card, [Usage(cached_input_tokens, cached_output_tokens)])
    latency_ms = round((time.perf_counter() - start_time) * 1000)
    stage_latencies["baseline"] = max(0, baseline_call_ms - runtime_latency_ms)
    for name in ("cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer"):
        stage_latencies.setdefault(name, 0)

    baseline_judge = judge_provider.complete(model=judge_model, system=JUDGE_SYSTEM, user=_judge_prompt(item["question"], item["answer"], baseline.text))
    semantic_judge = judge_provider.complete(model=judge_model, system=JUDGE_SYSTEM, user=_judge_prompt(item["question"], item["answer"], semantic.text))
    answer_usages = (baseline.usage, *ingest_usages, *selector_usages, semantic.usage)
    judge_usages = (baseline_judge.usage, semantic_judge.usage)
    row_cost = _cost(price_card, answer_usages) + _cost(judge_price_card, judge_usages)
    row_cost = max(0.0, row_cost - cached_ingestion_cost)

    # Store context hash and char count for the actual rendered context
    semantic_context_hash = hashlib.sha256(rendered_context.encode("utf-8")).hexdigest()[:16] if len(rendered_context) > 1000 else None

    # Detect if answer abstained
    answer_abstained_v1 = _answer_abstained(semantic.text)
    abstain_markers = ABSTAIN_DETECTORS["v2"](semantic.text)
    answer_abstained_v2 = bool(abstain_markers)
    if config.abstain_detector not in ABSTAIN_DETECTORS:
        raise ValueError(f"Unknown abstain_detector: {config.abstain_detector}")
    answer_abstained = bool(ABSTAIN_DETECTORS[config.abstain_detector](semantic.text))

    # Abstention-consistency retry: if answer abstains but we have facts, retry with snippet fallback
    fallback_retry_fired = False
    retry_latency_ms = 0
    retry_answer = None
    retry_usage = None
    retry_judge = None
    retry_judge_usage = None

    premise = selector_meta.get("premise", "unknown")
    if (config.abstain_retry and
        answer_abstained and
        premise in ("supported", "partial") and
        len(selected_fact_ids) >= 1):
        # Retry with snippet fallback
        retry_window = ThreadlineCue.parse_time_window(item["question"], item.get("question_date")) if config.session_cue == "threadline-timewindow-v1" else None
        retry_cues = tuple(selector_meta.get("plan", {}).get("cue_terms", []))
        retry_ids = rank_sessions_with_cues(item, 4, ranker=config.session_ranker, cue_terms=retry_cues, cue_weight=config.cue_weight, window=retry_window)
        _, snippet_text = lexical_packet(item, 4, 30_000, ranker=config.session_ranker, session_ids=selector_meta.get("snippet_session_ids", retry_ids))
        # Build context with snippets appended
        retry_user_context = rendered_context + f"\n\nADDITIONAL_CONTEXT (raw session snippets):\n{snippet_text[:20_000]}"

        # Build system prompt
        question_date = item.get("question_date")
        semantic_prompt = _answer_system(config)
        system_prompt = _with_question_date(semantic_prompt, question_date)

        # Retry the answer
        retry_started = time.perf_counter()
        retry_result = provider.complete(model=model, system=system_prompt, user=retry_user_context)
        retry_latency_ms = round((time.perf_counter() - retry_started) * 1000)
        retry_answer = retry_result.text
        retry_usage = retry_result.usage

        # Judge the retry answer
        retry_judge_result = judge_provider.complete(model=judge_model, system=JUDGE_SYSTEM, user=_judge_prompt(item["question"], item["answer"], retry_answer))
        retry_judge = retry_judge_result.text
        retry_judge_usage = retry_judge_result.usage

        fallback_retry_fired = True

        # Update costs to include retry
        answer_usages = (baseline.usage, *ingest_usages, *selector_usages, semantic.usage, retry_usage)
        judge_usages = (baseline_judge.usage, semantic_judge.usage, retry_judge_usage)
        row_cost = max(0.0, _cost(price_card, answer_usages) + _cost(judge_price_card, judge_usages) - cached_ingestion_cost)

    # Final answer is retry if it happened, otherwise original
    final_answer = retry_answer if fallback_retry_fired else semantic.text
    final_passed = retry_judge.strip().upper().startswith("PASS") if fallback_retry_fired else semantic_judge.text.strip().upper().startswith("PASS")

    row = {
        "case": item["question_id"], "category": _category(item), "stored_facts": fact_count,
        "latency_ms": latency_ms,
        "baseline_call_ms": baseline_call_ms,
        "answer_latency_ms": sum(stage_latencies[name] for name in ("cue", "select", "escalate", "verify_select", "answer")),
        "latency_breakdown_ms": {
            name: stage_latencies[name]
            for name in ("baseline", "cue", "ingest", "select", "escalate", "verify_ingest", "verify_select", "answer")
        } | {
            "retry": retry_latency_ms,
        },
        "retry_count_429": sum(
            usage.rate_limit_retries
            for usage in (*answer_usages, *judge_usages)
        ),
        "selected_fact_ids": selected_fact_ids,
        "lazy_ingested_sessions": selector_meta.get("lazy_ingested_sessions", []) if selector_meta else [],
        "semantic_context_hash": semantic_context_hash,
        "semantic_context_chars": len(rendered_context) if semantic_context_hash else None,
        "semantic_context_rendered": rendered_context if config.store_context else None,
        "answer_abstained": answer_abstained,
        "abstain_detector": config.abstain_detector,
        "answer_abstained_v1": answer_abstained_v1,
        "answer_abstained_v2": answer_abstained_v2,
        "abstain_markers_v2": abstain_markers,
        "fallback_retry_fired": fallback_retry_fired,
        "selector_premise": selector_meta.get("premise", "unknown") if selector_meta else "unknown",
        "selector_missing": selector_meta.get("missing", []) if selector_meta else [],
        "prefilter_size": selector_meta.get("prefilter_size", 0) if selector_meta else 0,
        "prefilter_top_score": selector_meta.get("top_score", 0.0) if selector_meta else 0.0,
        "prefilter_fallback": selector_meta.get("fallback", False) if selector_meta else False,
        "preference_quota_fired": selector_meta.get("preference_quota_fired", False) if selector_meta else False,
        "snippet_fallback_fired": selector_meta.get("snippet_fallback_fired", False) if selector_meta else False,
        "snippet_fallback_reason": selector_meta.get("snippet_fallback_reason", "") if selector_meta else "",
        "ingestion": {
            "input_tokens": max(0, sum(usage.input_tokens or 0 for usage in ingest_usages) - cached_input_tokens),
            "output_tokens": max(0, sum(usage.output_tokens or 0 for usage in ingest_usages) - cached_output_tokens),
        },
        "fact_selection": {"input_tokens": sum(usage.input_tokens or 0 for usage in selector_usages), "output_tokens": sum(usage.output_tokens or 0 for usage in selector_usages)},
        "baseline_question_date_injected": baseline_system != SYSTEM,
        "baseline": {"input_tokens": baseline.usage.input_tokens, "output_tokens": baseline.usage.output_tokens, "answer": baseline.text, "passed": baseline_judge.text.strip().upper().startswith("PASS"), "abstain_markers_v2": abstain_markers_v2(baseline.text)},
        "semantic_context": {
            "input_tokens": semantic.usage.input_tokens,
            "output_tokens": semantic.usage.output_tokens,
            "answer": final_answer,  # Final answer (retry if it happened)
            "passed": final_passed,
            **({"initial_passed": semantic_judge.text.strip().upper().startswith("PASS")} if record_initial_passed else {}),
            "initial_answer": semantic.text if fallback_retry_fired else None,  # Store initial abstaining answer
            "retry_answer": retry_answer if fallback_retry_fired else None,
            "retry_input_tokens": retry_usage.input_tokens if fallback_retry_fired else None,
            "retry_output_tokens": retry_usage.output_tokens if fallback_retry_fired else None,
            "retry_context_rendered": retry_user_context if fallback_retry_fired and config.store_context else None,
            "retry_abstain_markers_v2": abstain_markers_v2(retry_answer) if fallback_retry_fired else None,
        },
        "judging": {
            "baseline": _usage_payload(baseline_judge.usage),
            "semantic": _usage_payload(semantic_judge.usage),
            "retry": _usage_payload(retry_judge_usage) if fallback_retry_fired else None,
        },
        "reported_cost_usd": row_cost,
        "_case_index": case_index,  # For deterministic ordering
    }
    if config.threadline_extract_cache_mode != "off":
        row["ingestion_cache_hits"] = int(extract_cache.get("ingestion_cache_hits", 0))
        row["cached_ingestion_input_tokens"] = int(extract_cache.get("cached_ingestion_input_tokens", 0))
        row["cached_ingestion_output_tokens"] = int(extract_cache.get("cached_ingestion_output_tokens", 0))
    if config.session_cue != "none" or config.cue_expansion != "none":
        row["plan"] = selector_meta.get("plan", {"time_window": None})
    if config.catalog_depth != "threadline-fixed200-v1":
        row["catalog"] = selector_meta.get("catalog", ThreadlineCatalog.row(tier="fixed", tier1_size=None, tier2_size=selector_meta.get("prefilter_size", 0)))
    if config.retrieval_control != "threadline-oneshot-v1":
        row["verify"] = selector_meta.get("verify", ThreadlineVerify.row(fired=False, reason="no_missing"))
    if config.version_policy != "threadline-flat-v1":
        row["versions"] = selector_meta.get("versions", {"policy": config.version_policy, "chains": [], "slot_groups": [], "status_flipped_ids": [], "added_fact_ids": []})
    if isinstance(threadline_extra, dict):
        row.update(threadline_extra)
    return row, row_cost


def run_semantic_smoke(
    provider: Provider, *, model: str, judge_model: str, dataset: Path,
    config: SemanticSmokeConfig, price_card: PriceCard, judge_price_card: PriceCard | None = None,
    checkpoint_path: Path | None = None, resume: bool = False, judge_provider: Provider | None = None,
    operator_provider_name: str = "unspecified", judge_provider_name: str | None = None,
) -> dict[str, Any]:
    _validate_mechanism_config(config)
    if config.require_independent_judge and judge_model == model:
        raise ValueError("Independent judging requires a judge model distinct from the extraction and answer model.")

    run_start_time = time.perf_counter()
    items = json.loads(dataset.read_text())
    judge_price_card = judge_price_card or price_card
    judge_provider = judge_provider or provider
    judge_provider_name = judge_provider_name or operator_provider_name

    # Reuse the same stable category sampler as the other LongMemEval arms.
    from threadline.longmemeval import SmokeConfig
    cases = stratified_cases(items, SmokeConfig(cases_per_category=config.cases_per_category, seed=config.seed))
    if config.case_ids_filter:
        if len(set(config.case_ids_filter)) != len(config.case_ids_filter):
            raise ValueError("case_ids_filter must not contain duplicates")
        requested = set(config.case_ids_filter)
        found = {str(item["question_id"]) for item in cases}
        missing = requested - found
        if missing:
            raise ValueError(f"case_ids_filter contains IDs outside the sampled cases: {', '.join(sorted(missing))}")
        cases = [item for item in cases if str(item["question_id"]) in requested]

    if resume and checkpoint_path is None:
        raise ValueError("resume requires checkpoint_path.")

    rows = _resume_rows(
        checkpoint_path, dataset=dataset, model=model, judge_model=judge_model, config=config,
        price_card=price_card, judge_price_card=judge_price_card, planned_cases=len(cases),
        operator_provider=operator_provider_name, judge_provider=judge_provider_name,
    ) if resume else []

    completed_cases = {str(row["case"]) for row in rows}
    row_costs: list[float] = [float(row["reported_cost_usd"]) for row in rows]

    # Thread-safe state
    cost_acc = _CostAccumulator()
    checkpoint_writer = _CheckpointWriter(checkpoint_path)

    # Initialize global inflight semaphore
    global _INFLIGHT_SEMAPHORE
    _INFLIGHT_SEMAPHORE = threading.Semaphore(config.max_inflight)

    # Wrap providers with semaphore limiter
    semaphore_provider = _SemaphoreProvider(provider)
    semaphore_judge_provider = _SemaphoreProvider(judge_provider)

    # Initialize cost accumulator with resumed costs
    for cost in row_costs:
        cost_acc.commit(0.0, cost)

    # Build list of pending cases with their indices
    pending_cases: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(cases):
        if str(item["question_id"]) not in completed_cases:
            pending_cases.append((index, item))

    if config.workers == 1:
        # Serial execution (original behavior)
        for case_index, item in pending_cases:
            spent = cost_acc.get_spent()

            # Cap projection
            if row_costs:
                mean_cost = sum(row_costs) / len(row_costs)
                projected_total = spent + 1.5 * mean_cost
                if projected_total > config.cap_usd:
                    final_report = _semantic_report(
                        dataset=dataset, model=model, judge_model=judge_model, config=config, price_card=price_card,
                        judge_price_card=judge_price_card, rows=rows, planned_cases=len(cases), status="stopped_at_cap",
                        operator_provider=operator_provider_name, judge_provider=judge_provider_name,
                    )
                    checkpoint_writer.write(final_report)
                    return final_report
            elif spent >= config.cap_usd:
                final_report = _semantic_report(
                    dataset=dataset, model=model, judge_model=judge_model, config=config, price_card=price_card,
                    judge_price_card=judge_price_card, rows=rows, planned_cases=len(cases), status="stopped_at_cap",
                    operator_provider=operator_provider_name, judge_provider=judge_provider_name,
                )
                checkpoint_writer.write(final_report)
                return final_report

            row, row_cost = _process_case(
                semaphore_provider, semaphore_judge_provider, model, judge_model, item, config,
                price_card, judge_price_card, case_index
            )
            row.pop("_case_index", None)
            rows.append(row)
            row_costs.append(row_cost)
            cost_acc.commit(0.0, row_cost)

            # Progress
            elapsed = time.perf_counter() - run_start_time
            if len(rows) > 0 and len(rows) < len(cases):
                per_case = elapsed / len(rows)
                remaining = len(cases) - len(rows)
                eta = remaining * per_case
                print(f"Completed {len(rows)}/{len(cases)} cases (elapsed: {elapsed:.1f}s, ETA: {eta:.1f}s)", file=sys.stderr, flush=True)

            checkpoint_writer.write(_semantic_report(
                dataset=dataset, model=model, judge_model=judge_model, config=config, price_card=price_card,
                judge_price_card=judge_price_card, rows=rows, planned_cases=len(cases), status="running",
                operator_provider=operator_provider_name, judge_provider=judge_provider_name,
            ))
    else:
        # Parallel execution
        futures_map = {}
        stop_submitting = False
        results_by_index = {}

        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            # Submit initial batch
            for case_index, item in pending_cases[:min(config.workers * 2, len(pending_cases))]:
                future = executor.submit(_process_case, semaphore_provider, semaphore_judge_provider, model, judge_model, item, config, price_card, judge_price_card, case_index)
                futures_map[future] = (case_index, item)

            next_to_submit = min(config.workers * 2, len(pending_cases))

            # `as_completed(futures_map)` snapshots its input. Use `wait` in a
            # loop instead so cases submitted after the initial batch are also
            # collected, checkpointed, and allowed to advance the study.
            while futures_map:
                completed_futures, _ = wait(tuple(futures_map), return_when=FIRST_COMPLETED)
                for future in completed_futures:
                    case_index, item = futures_map.pop(future)
                    try:
                        row, row_cost = future.result()
                        results_by_index[case_index] = (row, row_cost)

                        # Collect all completed results in order
                        while len(rows) < len(cases) and len(rows) in results_by_index:
                            r, c = results_by_index.pop(len(rows))
                            r.pop("_case_index", None)
                            rows.append(r)
                            row_costs.append(c)
                            cost_acc.commit(0.0, c)

                        # Progress
                        elapsed = time.perf_counter() - run_start_time
                        if len(rows) > 0 and len(rows) < len(cases):
                            per_case = elapsed / len(rows)
                            remaining = len(cases) - len(rows)
                            eta = remaining * per_case
                            print(f"Completed {len(rows)}/{len(cases)} cases (elapsed: {elapsed:.1f}s, ETA: {eta:.1f}s)", file=sys.stderr, flush=True)

                        # Checkpoint after each completion
                        checkpoint_writer.write(_semantic_report(
                            dataset=dataset, model=model, judge_model=judge_model, config=config, price_card=price_card,
                            judge_price_card=judge_price_card, rows=rows, planned_cases=len(cases), status="running",
                            operator_provider=operator_provider_name, judge_provider=judge_provider_name,
                        ))

                        # Submit next case if not stopped
                        if not stop_submitting and next_to_submit < len(pending_cases):
                            # Cap check before submitting
                            spent = cost_acc.get_spent()
                            if row_costs:
                                mean_cost = sum(row_costs) / len(row_costs)
                                projected_total = spent + 1.5 * mean_cost
                                if projected_total > config.cap_usd:
                                    stop_submitting = True
                            elif spent >= config.cap_usd:
                                stop_submitting = True

                            if not stop_submitting:
                                next_case_index, next_item = pending_cases[next_to_submit]
                                next_to_submit += 1
                                new_future = executor.submit(_process_case, semaphore_provider, semaphore_judge_provider, model, judge_model, next_item, config, price_card, judge_price_card, next_case_index)
                                futures_map[new_future] = (next_case_index, next_item)

                    except Exception as exc:
                        print(f"Case {item['question_id']} failed: {exc}", file=sys.stderr, flush=True)
                        raise

    wall_time_seconds = time.perf_counter() - run_start_time

    # Check if stopped by cap
    status = "stopped_at_cap" if len(rows) < len(cases) else "complete"

    final_report = _semantic_report(
        dataset=dataset, model=model, judge_model=judge_model, config=config, price_card=price_card,
        judge_price_card=judge_price_card, rows=rows, planned_cases=len(cases), status=status,
        operator_provider=operator_provider_name, judge_provider=judge_provider_name,
    )

    # Add wall time to report
    final_report["wall_time_seconds"] = round(wall_time_seconds, 2)
    if status == "complete" and len(rows) > 0:
        final_report["per_case_wall_time_seconds"] = round(wall_time_seconds / len(rows), 2)

    return final_report


def run_repeated_semantic_smoke(
    provider: Provider, *, model: str, judge_model: str, dataset: Path,
    config: SemanticSmokeConfig, price_card: PriceCard, trials: int, total_cap_usd: float, judge_price_card: PriceCard | None = None,
) -> dict[str, Any]:
    """Repeat fixed-size samples with distinct deterministic seeds under a total cap."""
    if trials < 1:
        raise ValueError("Trials must be at least 1.")
    runs: list[dict[str, Any]] = []
    spent = 0.0
    for offset in range(trials):
        if spent >= total_cap_usd:
            raise RuntimeError(f"Stopped before trial {offset + 1}: reported spend reached ${spent:.4f}, cap ${total_cap_usd:.2f}.")
        run = run_semantic_smoke(
            provider, model=model, judge_model=judge_model, dataset=dataset,
            config=replace(config, seed=config.seed + offset, cap_usd=total_cap_usd - spent), price_card=price_card, judge_price_card=judge_price_card,
        )
        spent += float(run["summary"]["reported_cost_usd"])
        runs.append(run)
    return {
        "protocol": {
            "benchmark": "LongMemEval", "trials": trials, "base_seed": config.seed,
            "model": model, "judge_model": judge_model, "total_cap_usd": total_cap_usd,
            "independent_judge_required": config.require_independent_judge,
            "disclosure": "Each trial uses a distinct deterministic sample seed. Aggregate accuracy is descriptive; quality remains subject to the individual-run protocol disclosure.",
        },
        "summary": {
            "mean_baseline_accuracy": sum(run["summary"]["baseline_accuracy"] for run in runs) / len(runs),
            "mean_semantic_accuracy": sum(run["summary"]["semantic_accuracy"] for run in runs) / len(runs),
            "total_reported_cost_usd": spent,
            "trial_costs_usd": [run["summary"]["reported_cost_usd"] for run in runs],
        },
        "runs": runs,
    }


def abstention_detector_audit(report_path: Path) -> dict[str, Any]:
    """Re-score stored report answers without provider calls."""
    report = json.loads(report_path.read_text())
    rows = report.get("rows", [])
    by_category: dict[str, dict[str, int]] = {}
    would_retry: list[dict[str, Any]] = []
    semantic_v1 = semantic_v2 = baseline_v2 = 0
    for row in rows:
        answer = str(row.get("semantic_context", {}).get("initial_answer") or row.get("semantic_context", {}).get("answer") or "")
        baseline = str(row.get("baseline", {}).get("answer") or "")
        v1 = _answer_abstained(answer); v2 = bool(abstain_markers_v2(answer))
        semantic_v1 += v1; semantic_v2 += v2; baseline_v2 += bool(abstain_markers_v2(baseline))
        category = str(row.get("category", "unknown"))
        stats = by_category.setdefault(category, {"cases": 0, "semantic_v2": 0})
        stats["cases"] += 1; stats["semantic_v2"] += v2
        eligible = v2 and row.get("selector_premise") in {"supported", "partial"} and bool(row.get("selected_fact_ids"))
        if eligible:
            would_retry.append({"case": row.get("case"), "category": category, "semantic_passed": row.get("semantic_context", {}).get("passed")})
    return {
        "protocol": {"source_report": str(report_path), "source_prompt_hash": report.get("protocol", {}).get("prompt_hash"), "provider_calls": 0, "disclosure": "Zero provider calls; re-scores stored answers only."},
        "summary": {"cases": len(rows), "semantic_v1": semantic_v1, "semantic_v2": semantic_v2, "baseline_v2": baseline_v2, "would_retry_v2": len(would_retry)},
        "by_category": by_category, "would_retry_v2": would_retry,
    }
