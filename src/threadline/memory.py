"""Typed, temporal memory built on Threadline's versioned local runtime."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from threadline.models import Usage
from threadline.providers import Provider
from threadline.runtime import Runtime


FACT_EXTRACTION_SYSTEM = (
    "Extract durable facts from the supplied timestamped chat. Return a compact JSON array of arrays: [[subject, predicate, value, source_role, operation, turn_index, evidence_span, entity, qualifier, value_kind], ...]. "
    "subject, predicate: lowercase keys. value: the fact value. source_role: 'user' or 'assistant'. operation: 'assert' or 'update'. "
    "turn_index: 0-based index of the turn where this fact appears. evidence_span: a <=100-char substring from that turn showing the fact. "
    "entity: full noun phrase or named entity (e.g. 'table tennis', '30-gallon tank', 'Shinjuku apartment'); never shorten. null if not applicable. "
    "qualifier: comma-separated contextual qualifiers (e.g. 'previous,current', 'home,work'), or null. "
    "value_kind: 'user_state' (user preferences, properties, events), 'assistant_info' (assistant recalls, recommendations, confirmations), 'plan' (decisions, actions, deadlines), or null. "
    "Store a fact when a user or assistant explicitly states, confirms, recalls, recommends, decides, lists, or records a specific detail. "
    "Assistant facts must stay concrete: keep the named recommendation, plan, number, date, choice, or recorded detail. "
    "Do not store questions, hedging, or generic advice. Limit: <=15 user facts, <=5 assistant facts per session; assistant facts only when concrete. "
    "Each distinct preference, plan item, or event is its own fact with operation 'assert'. "
    "Use operation 'update' only when a later statement replaces an earlier value for the same subject and predicate. "
    "Use stable, short predicate names: preference, location, status, deadline, duration, recommendation, event."
)

_HISTORY_TERMS = frozenset({
    "before", "after", "previous", "previously", "earlier", "ago", "when", "between",
    "originally", "prior", "first", "last", "changed", "change", "used",
})


# This is deliberately a named, versioned policy rather than an untracked
# keyword list. Evaluations can therefore compare the prior trigger with the
# broader advice-request trigger without changing any other memory policy.
PREFERENCE_TRIGGERS = {
    "v1": re.compile(r"\b(prefer\w*|like|favou?rite|want)\b", re.IGNORECASE),
    "v2": re.compile(
        r"\b(prefer\w*|like|favou?rite|want|recommend\w*|suggest\w*|advice|tips?|ideas?|resources?|inspiration)\b",
        re.IGNORECASE,
    ),
}
_V2_ASSISTANT_REFERENCE_TRIGGERS = (
    re.compile(r"\byou\s+(recommended|suggested|mentioned|told|said|gave)\b", re.IGNORECASE),
    re.compile(r"\b(remind me|what was the)\b.*\byou\b", re.IGNORECASE),
)


def preference_trigger_fires(question: str, trigger: str = "v2") -> bool:
    """Return whether a question should reserve preference facts for selection."""
    try:
        pattern = PREFERENCE_TRIGGERS[trigger]
    except KeyError as exc:
        raise ValueError(f"Unknown preference trigger: {trigger}") from exc
    if not pattern.search(question):
        return False
    return trigger != "v2" or not any(pattern.search(question) for pattern in _V2_ASSISTANT_REFERENCE_TRIGGERS)


@dataclass(frozen=True)
class FactDraft:
    subject: str
    predicate: str
    value: str
    confidence: float = 1.0
    source_role: str = "user"
    operation: str = "assert"
    evidence: str = ""
    observed_on: str = ""
    entity: str | None = None
    qualifier: str | None = None
    value_kind: str | None = None


@dataclass(frozen=True)
class RetrievedMemory:
    facts: tuple[dict[str, Any], ...]
    confidence: float
    expanded: bool
    strategy: str = "typed-fact-hybrid-v2"


class FactExtractor(Protocol):
    def extract(self, text: str) -> tuple[list[FactDraft], Usage]: ...


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def _tokenize_with_bigrams(text: str) -> list[str]:
    """Tokenize for BM25 with bigrams, no length cutoff."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    unigrams = [w for w in words if len(w) >= 2]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1) if len(words[i]) >= 2 and len(words[i+1]) >= 2]
    return unigrams + bigrams


def _bm25_score(query_terms: list[str], doc_terms: list[str], corpus_stats: dict[str, Any], k1: float = 1.5, b: float = 0.75) -> float:
    """Compute BM25 score for a document given query terms.
    
    corpus_stats: {"doc_count": int, "avgdl": float, "df": Counter[str]}
    """
    doc_len = len(doc_terms)
    doc_term_freqs = Counter(doc_terms)
    avgdl = corpus_stats["avgdl"]
    doc_count = corpus_stats["doc_count"]
    df = corpus_stats["df"]
    
    score = 0.0
    for term in set(query_terms):
        if term not in doc_term_freqs:
            continue
        tf = doc_term_freqs[term]
        doc_freq = df.get(term, 0)
        idf = math.log((doc_count - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * doc_len / avgdl)
        score += idf * (numerator / denominator)
    return score


@dataclass(frozen=True)
class PrefilterConfig:
    max_facts: int = 200
    fallback_threshold: float = 0.5
    entity_match_boost: float = 2.0
    preference_quota: int = 20
    temporal_quota: int = 20
    preference_trigger: str = "v2"


def prefilter_facts(
    question: str, facts: list[dict[str, Any]], *, config: PrefilterConfig | None = None,
    cue_terms: Iterable[str] = (), cue_weight: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic BM25-style prefilter before LLM selector.
    
    Returns (filtered_facts, metadata) where metadata includes:
    - prefilter_size: number of facts returned
    - top_score: highest BM25 score
    - fallback: True if fell back to full ledger
    """
    config = config or PrefilterConfig()
    preference_quota_fired = preference_trigger_fires(question, config.preference_trigger)
    if not facts:
        return [], {
            "prefilter_size": 0, "top_score": 0.0, "fallback": False,
            "preference_quota_fired": preference_quota_fired,
        }
    
    # Tokenize question
    query_terms = _tokenize_with_bigrams(question)
    cue_terms = tuple(term for term in dict.fromkeys(cue_terms) if term not in set(query_terms))
    query_lower = question.lower()
    
    # Build corpus stats
    all_doc_terms: list[list[str]] = []
    fact_docs: list[str] = []
    for fact in facts:
        doc = " ".join(str(fact.get(k, "")) for k in ("subject", "predicate", "entity", "value", "evidence"))
        fact_docs.append(doc)
        all_doc_terms.append(_tokenize_with_bigrams(doc))
    
    doc_count = len(all_doc_terms)
    avgdl = sum(len(terms) for terms in all_doc_terms) / doc_count if doc_count else 1.0
    df: Counter[str] = Counter()
    for terms in all_doc_terms:
        df.update(set(terms))
    
    corpus_stats = {"doc_count": doc_count, "avgdl": avgdl, "df": df}
    
    # Score each fact
    scored: list[tuple[float, dict[str, Any]]] = []
    for fact, doc_terms, doc_text in zip(facts, all_doc_terms, fact_docs):
        score = _bm25_score(query_terms, doc_terms, corpus_stats) + cue_weight * _bm25_score(list(cue_terms), doc_terms, corpus_stats)
        
        # Entity match boost
        entity = fact.get("entity", "")
        if entity and entity.lower() in query_lower:
            score += config.entity_match_boost
        
        scored.append((score, fact))
    
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score = scored[0][0] if scored else 0.0
    
    # Check fallback threshold
    if top_score < config.fallback_threshold:
        return facts, {
            "prefilter_size": len(facts), "top_score": top_score, "fallback": True,
            "preference_quota_fired": preference_quota_fired,
        }
    
    # Take top facts
    selected_ids = set()
    selected_facts: list[dict[str, Any]] = []
    
    # Build supersedes chains and same-key groups
    by_id = {fact["id"]: fact for fact in facts}
    
    def expand_chain(fact_id: int) -> list[int]:
        """Follow supersedes links backward and forward."""
        chain_ids = {fact_id}
        fact = by_id.get(fact_id)
        if not fact:
            return [fact_id]
        
        # Follow supersedes backward
        current = fact
        while current.get("supersedes"):
            prev_id = current["supersedes"]
            if prev_id in chain_ids:
                break
            chain_ids.add(prev_id)
            current = by_id.get(prev_id)
            if not current:
                break
        
        # Find facts that supersede this one (forward)
        for other in facts:
            if other.get("supersedes") == fact_id:
                chain_ids.add(other["id"])
        
        return list(chain_ids)
    
    def same_key_facts(fact: dict[str, Any]) -> list[int]:
        """Find all facts with same subject+predicate+entity."""
        key = (fact["subject"], fact["predicate"], fact.get("entity"))
        return [f["id"] for f in facts if (f["subject"], f["predicate"], f.get("entity")) == key]
    
    # Type quotas: reserve space before lexical selection so facts that rank
    # below the global cutoff can still be considered by the fact selector.
    has_preference = preference_quota_fired
    has_temporal = any(term in query_lower for term in ("before", "after", "when", "previously", "change", "earlier", "first", "last"))
    preference_facts = [
        fact for fact in facts if "preference" in fact["predicate"].lower()
    ] if has_preference else []
    preference_reserve = min(config.preference_quota, len(preference_facts), config.max_facts)
    lexical_limit = config.max_facts - preference_reserve
    
    # Add top facts with chain expansion
    for score, fact in scored:
        if len(selected_facts) >= lexical_limit:
            break
        
        fact_id = fact["id"]
        if fact_id in selected_ids:
            continue
        
        # Expand to full chain and same-key facts
        related_ids = set(expand_chain(fact_id))
        related_ids.update(same_key_facts(fact))
        
        for rid in related_ids:
            if rid not in selected_ids and rid in by_id:
                selected_ids.add(rid)
                selected_facts.append(by_id[rid])
                if len(selected_facts) >= lexical_limit:
                    break
    
    # Apply type quotas
    if has_preference:
        for pf in preference_facts:
            if len(selected_facts) < config.max_facts:
                if pf["id"] not in selected_ids:
                    selected_ids.add(pf["id"])
                    selected_facts.append(pf)
    
    if has_temporal:
        temporal_facts = [f for f in facts if f.get("status") == "superseded" and f["id"] not in selected_ids]
        for tf in temporal_facts[:config.temporal_quota]:
            if len(selected_facts) < config.max_facts:
                selected_ids.add(tf["id"])
                selected_facts.append(tf)
    
    return selected_facts, {
        "prefilter_size": len(selected_facts), "top_score": round(top_score, 4), "fallback": False,
        "preference_quota_fired": preference_quota_fired,
    }


def _json_array(text: str) -> list[Any]:
    """Parse a JSON array without accepting arbitrary executable output."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


class OpenAIFactExtractor:
    """Optional adapter; extraction usage is returned for measurement, never guessed."""

    def __init__(self, provider: Provider, model: str):
        self.provider = provider
        self.model = model

    def extract(self, text: str) -> tuple[list[FactDraft], Usage]:
        result = self.provider.complete(model=self.model, system=FACT_EXTRACTION_SYSTEM, user=text)
        drafts: list[FactDraft] = []
        parsed = _json_array(result.text)
        
        for item in parsed:
            try:
                # New compact array format: [subject, predicate, value, source_role, operation, turn_index, evidence_span, entity, qualifier, value_kind]
                if isinstance(item, list) and len(item) >= 5:
                    subject = str(item[0]).strip()
                    predicate = str(item[1]).strip()
                    value = str(item[2]).strip()
                    source_role = str(item[3]).strip().lower()
                    operation = str(item[4]).strip().lower()
                    turn_index = int(item[5]) if len(item) > 5 and item[5] is not None else 0
                    evidence_span = " ".join(str(item[6]).split())[:100] if len(item) > 6 and item[6] else ""
                    entity = " ".join(str(item[7]).split())[:300] if len(item) > 7 and item[7] else None
                    qualifier = " ".join(str(item[8]).split())[:300] if len(item) > 8 and item[8] else None
                    value_kind = str(item[9]).strip().lower()[:50] if len(item) > 9 and item[9] else None
                    confidence = 1.0
                    evidence = evidence_span
                
                # Legacy object format: backward compatibility
                elif isinstance(item, dict):
                    subject = str(item["subject"]).strip()
                    predicate = str(item["predicate"]).strip()
                    value = str(item["value"]).strip()
                    source_role = str(item.get("source_role", "user")).strip().lower()
                    operation = str(item.get("operation", "assert")).strip().lower()
                    confidence = float(item.get("confidence", 1.0))
                    entity = " ".join(str(item["entity"]).split())[:300] if "entity" in item and item["entity"] else None
                    qualifier_raw = item.get("qualifier")
                    qualifier = None
                    if qualifier_raw:
                        if isinstance(qualifier_raw, list):
                            qualifier = ", ".join(str(q).strip() for q in qualifier_raw if q)[:300] if qualifier_raw else None
                        else:
                            qualifier = " ".join(str(qualifier_raw).split())[:300]
                    value_kind = str(item["value_kind"]).strip().lower()[:50] if "value_kind" in item and item["value_kind"] else None
                    evidence = " ".join(str(item.get("evidence", "")).split())[:500]
                else:
                    continue
                
                draft = FactDraft(
                    subject, predicate, value, confidence, source_role, operation, evidence,
                    entity=entity, qualifier=qualifier, value_kind=value_kind,
                )
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            
            if all((draft.subject, draft.predicate, draft.value)) and draft.source_role in {"user", "assistant"} and draft.operation in {"assert", "update"}:
                drafts.append(draft)
        
        # Apply per-session caps and dedupe
        user_facts = [d for d in drafts if d.source_role == "user"]
        assistant_facts = [d for d in drafts if d.source_role == "assistant"]
        
        # Dedupe near-identical values per key
        def normalize_value(v: str) -> str:
            return " ".join(v.lower().split())
        
        seen_keys: dict[tuple[str, str, str], str] = {}  # (subject, predicate, normalized_value) -> first_value
        deduped: list[FactDraft] = []
        
        for draft in user_facts[:15] + assistant_facts[:5]:  # Apply caps
            key = (draft.subject, draft.predicate, normalize_value(draft.value))
            if key not in seen_keys:
                seen_keys[key] = draft.value
                deduped.append(draft)
        
        return deduped, result.usage


@dataclass(frozen=True)
class ChunkConfig:
    max_chunk_chars: int = 4000
    max_chunk_tokens_estimate: int = 1000  # Conservative 4:1 char:token
    overlap_turns: int = 1


@dataclass(frozen=True)
class IngestConfig:
    policy: str = "eager"  # eager | incremental | lazy
    chunk_config: ChunkConfig | None = None
    max_digest_keys: int = 30


def _chunk_session(session_id: str, date: str, turns: list[dict[str, str]], config: ChunkConfig) -> list[tuple[int, str]]:
    """Split a session into chunks by character/token budget, returning (chunk_index, chunk_text) pairs."""
    chunks: list[tuple[int, str]] = []
    current_chunk_turns: list[str] = []
    current_len = 0
    chunk_index = 0
    
    header = f"SESSION {session_id} · {date}\n"
    header_len = len(header)
    
    for i, turn in enumerate(turns):
        turn_text = f"{turn['role'].upper()}: {turn['content']}"
        turn_len = len(turn_text) + 1  # +1 for newline
        
        # Check if adding this turn exceeds budget
        if current_len + turn_len > config.max_chunk_chars and current_chunk_turns:
            # Emit current chunk
            chunk_text = header + "\n".join(current_chunk_turns)
            chunks.append((chunk_index, chunk_text))
            chunk_index += 1
            
            # Start new chunk with overlap
            if config.overlap_turns > 0:
                current_chunk_turns = current_chunk_turns[-config.overlap_turns:]
                current_len = sum(len(t) + 1 for t in current_chunk_turns)
            else:
                current_chunk_turns = []
                current_len = 0
        
        current_chunk_turns.append(turn_text)
        current_len += turn_len
    
    # Emit final chunk
    if current_chunk_turns:
        chunk_text = header + "\n".join(current_chunk_turns)
        chunks.append((chunk_index, chunk_text))
    
    return chunks if chunks else [(0, header)]


def _generate_digest(runtime: Runtime, session_id: str, question_terms: list[str] | None = None, max_keys: int = 30) -> str:
    """Generate a short digest of active keys for linking across sessions."""
    return _generate_digest_from_facts(runtime.memory_facts(session_id), question_terms, max_keys)


def _generate_digest_from_facts(
    facts: list[dict[str, Any]], question_terms: list[str] | None = None, max_keys: int = 30,
) -> str:
    """Render the legacy digest format from a caller-provided fact snapshot."""
    if not facts:
        return ""
    
    # Build key summaries: subject/predicate/entity + latest value + date
    key_summaries: list[str] = []
    seen_keys: set[tuple[str, str, str | None]] = set()
    
    # If question terms provided, score by relevance
    if question_terms:
        scored_facts: list[tuple[float, dict[str, Any]]] = []
        for fact in facts:
            doc_text = " ".join(str(fact.get(k, "")) for k in ("subject", "predicate", "entity", "value"))
            doc_terms = _tokenize_with_bigrams(doc_text)
            score = sum(1 for term in question_terms if term in doc_terms)
            scored_facts.append((score, fact))
        scored_facts.sort(key=lambda x: (x[0], x[1]["observed_at"]), reverse=True)
        relevant_facts = [f for _, f in scored_facts[:max_keys]]
    else:
        # Take most recent facts
        relevant_facts = sorted(facts, key=lambda f: f["observed_at"], reverse=True)[:max_keys]
    
    for fact in relevant_facts:
        key = (fact["subject"], fact["predicate"], fact.get("entity"))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        
        date_str = fact.get("observed_on", "")[:20]
        entity_str = f"[{fact['entity']}]" if fact.get("entity") else ""
        key_summaries.append(f"{fact['subject']}/{fact['predicate']}{entity_str}={fact['value'][:50]} ({date_str})")
    
    return "\n".join(key_summaries[:max_keys])


def _estimate_ingestion_cost(
    chunks_processed: int, tokens_per_chunk: float, facts_per_chunk: float,
    tokens_per_fact: float, input_price_per_million: float, output_price_per_million: float
) -> float:
    """Estimate ingestion cost for processed chunks."""
    input_tokens = chunks_processed * tokens_per_chunk
    output_tokens = chunks_processed * facts_per_chunk * tokens_per_fact
    return (input_tokens * input_price_per_million / 1_000_000) + (output_tokens * output_price_per_million / 1_000_000)


class SemanticMemory:
    """Fact ledger plus explainable hybrid retrieval and controlled expansion."""

    def __init__(self, runtime: Runtime, *, initial_limit: int = 4, expanded_limit: int = 12, confidence_threshold: float = 0.45):
        if not 1 <= initial_limit <= expanded_limit:
            raise ValueError("Memory limits must satisfy 1 <= initial_limit <= expanded_limit.")
        self.runtime = runtime
        self.initial_limit = initial_limit
        self.expanded_limit = expanded_limit
        self.confidence_threshold = confidence_threshold

    def remember(
        self, session_id: str, facts: list[FactDraft], *, source: str,
        observed_at: float | None = None, observed_on: str = "",
    ) -> list[dict[str, Any]]:
        stored: list[dict[str, Any]] = []
        for fact in facts:
            label = " ".join((observed_on or fact.observed_on).split())[:80]
            stored.append(self.runtime.upsert_memory_fact(
                session_id, subject=fact.subject, predicate=fact.predicate, value=fact.value,
                source=f"{source};role={fact.source_role};operation={fact.operation}",
                confidence=fact.confidence, observed_at=observed_at, operation=fact.operation,
                evidence=" ".join(fact.evidence.split())[:500], observed_on=label, source_role=fact.source_role,
                entity=fact.entity, qualifier=fact.qualifier, value_kind=fact.value_kind,
            ))
        return stored

    def ingest(self, session_id: str, text: str, extractor: FactExtractor, *, source: str, observed_at: float | None = None) -> tuple[list[dict[str, Any]], Usage]:
        drafts, usage = extractor.extract(text)
        return self.remember(session_id, drafts, source=source, observed_at=observed_at), usage

    def ingest_chunked(
        self, session_id: str, source_session_id: str, date: str, turns: list[dict[str, str]],
        extractor: FactExtractor, *, observed_at: float, observed_on: str, config: IngestConfig | None = None
    ) -> tuple[list[dict[str, Any]], list[Usage], dict[str, Any]]:
        """Ingest a session in chunks with watermark-based skipping.
        
        Returns (stored_facts, usages, metadata) where metadata includes:
        - chunks_processed: number of chunks actually extracted
        - chunks_skipped: number of chunks skipped (cached)
        - chunk_tokens: list of input tokens per chunk
        """
        config = config or IngestConfig()
        chunk_config = config.chunk_config or ChunkConfig()
        
        chunks = _chunk_session(source_session_id, date, turns, chunk_config)
        stored_facts: list[dict[str, Any]] = []
        usages: list[Usage] = []
        chunks_processed = 0
        chunks_skipped = 0
        chunk_tokens: list[int] = []
        
        for chunk_index, chunk_text in chunks:
            # Check watermark
            import hashlib
            content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
            
            if self.runtime.check_watermark(session_id, source_session_id, chunk_index, content_hash):
                chunks_skipped += 1
                continue
            
            # Generate digest for linking
            digest = _generate_digest(self.runtime, session_id, max_keys=config.max_digest_keys)
            if digest:
                chunk_text = f"PRIOR FACTS:\n{digest}\n\n{chunk_text}"
            
            # Extract
            drafts, usage = extractor.extract(chunk_text)
            usages.append(usage)
            chunks_processed += 1
            chunk_tokens.append(usage.input_tokens or 0)
            
            # Store
            facts = self.remember(session_id, drafts, source=f"session:{source_session_id}:chunk:{chunk_index}", observed_at=observed_at, observed_on=observed_on)
            stored_facts.extend(facts)
            
            # Set watermark
            self.runtime.set_watermark(session_id, source_session_id, chunk_index, content_hash)
        
        # Post-pass linking: find facts with same entity+predicate that should be linked
        self._post_pass_linking(session_id)
        
        metadata = {
            "chunks_processed": chunks_processed,
            "chunks_skipped": chunks_skipped,
            "chunk_tokens": chunk_tokens,
            "total_chunks": len(chunks),
        }
        return stored_facts, usages, metadata

    def _post_pass_linking(self, session_id: str) -> None:
        """Conservative post-pass linking for single-valued slots only.
        
        Only auto-links when:
        - value_kind is single-valued (user_state with quantity/attribute semantics, NOT preference/event)
        - OR predicate signals current state (allowlist)
        - Earlier fact is active (not already superseded)
        - Neither fact already in a chain
        - Entities match or at least one is None
        - Qualifiers match if both set
        """
        facts = self.runtime.memory_facts(session_id, include_superseded=True)
        
        # Single-valued value_kinds and predicates (explicit allowlist)
        SINGLE_VALUED_KINDS = {"user_state", "plan"}  # When combined with appropriate predicates
        MULTI_VALUED_KINDS = {"preference", "event", "assistant_statement", "assistant_info"}
        
        # Single-valued predicates (current state slots)
        SINGLE_VALUED_PREDICATES = {
            "count", "quantity", "number", "size", "amount",
            "date", "deadline", "start_date", "end_date",
            "location", "city", "country", "address",
            "status", "state", "phase",
            "name", "title", "role", "position",
            "owner", "manager", "lead",
            "version", "model", "type",
        }
        
        def is_single_valued_slot(fact: dict[str, Any]) -> bool:
            """Check if this fact represents a single-valued slot that should be auto-linked."""
            value_kind = fact.get("value_kind")
            predicate = fact["predicate"].lower()
            
            # Never auto-link multi-valued kinds
            if value_kind in MULTI_VALUED_KINDS:
                return False
            
            # Single-valued if predicate is in allowlist
            if predicate in SINGLE_VALUED_PREDICATES:
                return True
            
            # Single-valued if value_kind is user_state/plan and predicate suggests quantity/attribute
            if value_kind in SINGLE_VALUED_KINDS:
                # Additional predicate checks for user_state
                if any(term in predicate for term in ["count", "size", "number", "amount", "quantity", "date", "location", "status", "name"]):
                    return True
            
            return False
        
        # Group by normalized (entity or subject, predicate)
        def normalize_key(fact: dict[str, Any]) -> tuple[str, str]:
            entity_or_subject = fact.get("entity") or fact["subject"]
            return (entity_or_subject.lower(), fact["predicate"].lower())
        
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for fact in facts:
            if not is_single_valued_slot(fact):
                continue  # Skip multi-valued slots
            key = normalize_key(fact)
            if key not in groups:
                groups[key] = []
            groups[key].append(fact)
        
        # For each group, link chronologically under strict conditions
        updates: list[tuple[int, int]] = []  # (fact_id, supersedes_id)
        
        for key, group_facts in groups.items():
            if len(group_facts) < 2:
                continue
            
            group_facts.sort(key=lambda f: (f["observed_at"], f["id"]))
            
            # Find linkable pairs
            for i in range(1, len(group_facts)):
                current = group_facts[i]
                prev = group_facts[i - 1]
                
                # Requirement: earlier fact must be active (not already superseded)
                if prev["status"] != "active":
                    continue
                
                # Requirement: neither fact already in a chain (has supersedes set)
                if current.get("supersedes") is not None or prev.get("supersedes") is not None:
                    continue
                
                # Requirement: entities must match or at least one is None
                current_entity = current.get("entity")
                prev_entity = prev.get("entity")
                if current_entity and prev_entity and current_entity != prev_entity:
                    continue  # Different entities -> don't link
                
                # Requirement: qualifiers must match if both set
                current_qual = current.get("qualifier")
                prev_qual = prev.get("qualifier")
                if current_qual and prev_qual:
                    # Normalize for comparison
                    current_qual_norm = " ".join(str(current_qual).lower().split())
                    prev_qual_norm = " ".join(str(prev_qual).lower().split())
                    if current_qual_norm != prev_qual_norm:
                        continue  # Different qualifiers -> don't link
                
                # Normalize values for comparison
                current_val = " ".join(str(current["value"]).lower().split())
                prev_val = " ".join(str(prev["value"]).lower().split())
                
                # Link if values differ (skip exact duplicates)
                if current_val != prev_val:
                    updates.append((current["id"], prev["id"]))
        
        # Apply updates to database with link provenance
        if updates:
            import sqlite3
            from contextlib import closing
            with closing(self.runtime._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                for fact_id, supersedes_id in updates:
                    # Update supersedes link
                    conn.execute(
                        "UPDATE memory_facts SET supersedes=? WHERE id=? AND supersedes IS NULL",
                        (supersedes_id, fact_id)
                    )
                    # Record provenance in source field (append to existing source)
                    conn.execute(
                        "UPDATE memory_facts SET source=source||';link_source=post_pass' WHERE id=?",
                        (fact_id,)
                    )
                conn.execute("COMMIT")

    def recall(self, session_id: str, query: str) -> RetrievedMemory:
        now = time.time()
        query_terms = _tokens(query)
        include_history = bool(query_terms & _HISTORY_TERMS)
        ranked: list[dict[str, Any]] = []
        for fact in self.runtime.memory_facts(session_id, include_superseded=include_history):
            fact_terms = _tokens(" ".join((fact["subject"], fact["predicate"], fact["value"], fact.get("evidence") or "")))
            overlap = len(query_terms & fact_terms) / max(1, len(query_terms))
            phrase_bonus = 0.25 if fact["subject"].lower() in query.lower() or fact["predicate"].lower() in query.lower() else 0.0
            age_days = max(0.0, (now - fact["observed_at"]) / 86_400)
            recency = 0.15 / (1 + age_days / 30)
            score = overlap + phrase_bonus + recency + 0.15 * fact["confidence"]
            if fact["status"] == "superseded":
                score -= 0.05
            if overlap or phrase_bonus:
                ranked.append({**fact, "retrieval_score": round(score, 4)})
        ranked.sort(key=lambda fact: (fact["retrieval_score"], fact["observed_at"], fact["id"]), reverse=True)
        initial = ranked[: self.initial_limit]
        confidence = initial[0]["retrieval_score"] if initial else 0.0
        expanded = include_history or confidence < self.confidence_threshold
        selected = ranked[: self.expanded_limit if expanded else self.initial_limit]
        strategy = "typed-fact-hybrid-v2-history" if include_history else "typed-fact-hybrid-v2"
        return RetrievedMemory(tuple(selected), round(confidence, 4), expanded, strategy)

    def context(self, session_id: str, query: str) -> dict[str, Any]:
        recalled = self.recall(session_id, query)
        return self.context_for_facts(query, recalled.facts, confidence=recalled.confidence, expanded=recalled.expanded, strategy=recalled.strategy)

    def context_for_facts(
        self, query: str, facts: tuple[dict[str, Any], ...] | list[dict[str, Any]], *,
        confidence: float, expanded: bool, strategy: str,
    ) -> dict[str, Any]:
        return {
            "strategy": strategy,
            "query": query,
            "confidence": confidence,
            "expanded": expanded,
            "facts": [_public_fact(fact) for fact in sorted(facts, key=lambda item: (item.get("observed_at", 0), item.get("id", 0)))],
        }


def _public_fact(fact: dict[str, Any]) -> dict[str, Any]:
    """Render the fields an answer needs in order to audit why a fact was kept."""
    rendered = {key: fact[key] for key in ("id", "subject", "predicate", "value", "observed_at", "source", "confidence") if key in fact}
    if "retrieval_score" in fact:
        rendered["retrieval_score"] = fact["retrieval_score"]
    for key in ("observed_on", "source_role", "status", "evidence"):
        if key in fact and fact[key] not in ("", None):
            rendered[key] = fact[key]
    return rendered
