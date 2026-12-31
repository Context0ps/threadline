"""Budget-capped LongMemEval context-retrieval smoke runner.

It compares full history with oracle, lexical, or experimental model-assisted
evidence selection. Oracle selection is strictly an upper bound because it uses
benchmark ground-truth session labels.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from threadline.middleware import ContextMiddleware
from threadline.models import Usage
from threadline.policy import ContextPolicy
from threadline.providers import Provider
from threadline.reporting import PriceCard
from threadline.runtime import Runtime


SYSTEM = """You answer questions using only the supplied timestamped chat history.
Be concise. If the answer is absent, say that it is absent. Do not explain your reasoning."""
JUDGE_SYSTEM = """You are a strict benchmark grader. Decide whether the candidate answer
correctly answers the question according to the reference answer. Return exactly PASS or FAIL.
Treat correct abstention as correct only when the reference is an abstention."""
SELECTOR_SYSTEM = """You select the smallest set of timestamped chat sessions needed to
answer a question. Return only a JSON array of session IDs, with at most 8 IDs. Prefer recent
facts when history contains an update. Include multiple sessions when the question requires a
cross-session connection. Do not answer the question."""


@dataclass(frozen=True)
class SmokeConfig:
    cases_per_category: int = 5
    seed: int = 20261006
    cap_usd: float = 7.50
    selection: str = "oracle"
    max_sessions: int = 8
    min_expanded_sessions: int = 4
    max_state_chars: int = 48_000


def _session_text(item: dict[str, Any], include_ids: set[str] | None = None) -> str:
    pieces: list[str] = []
    for session_id, date, session in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
        if include_ids is not None and session_id not in include_ids:
            continue
        turns = "\n".join(f"{turn['role'].upper()}: {turn['content']}" for turn in session)
        pieces.append(f"SESSION {session_id} · {date}\n{turns}")
    return "\n\n---\n\n".join(pieces)


def _prompt(history: str, question: str) -> str:
    return f"CHAT HISTORY:\n{history}\n\nQUESTION:\n{question}\n\nANSWER:"


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{3,}", text.lower()) if word not in {"the", "and", "that", "with", "what", "when", "which", "from", "have", "about", "this", "were", "your"}}


RANK_STOPWORDS = frozenset("""the and that with what when which from have about this were your any been can you how new bit did does doing done for are was not but all its into out our has had her his him she they them their there then than too very just also some such only own same over under again further once here why where who whom whose would could should will shall may might must lately recently ever really much many more most other others like get got getting make made know think want need let ive i'm im youre dont didnt doesnt one two way ways thing things help give tell remind recall something anything mention mentioned earlier previous last time feel feeling lot""".split())


def _rank_tokens(text: str) -> list[str]:
    """Normalize query/session text for deterministic BM25 ranking.

    This intentionally uses only transparent stopword removal and light suffix
    stemming. It is not a semantic or benchmark-label-based retriever.
    """
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9]{3,}", text.lower()):
        if token in RANK_STOPWORDS:
            continue
        if len(token) > 4:
            if token.endswith("ings"):
                token = token[:-4]
            elif token.endswith("ing"):
                token = token[:-3]
            elif token.endswith("edly"):
                token = token[:-4]
            elif token.endswith("ed"):
                token = token[:-2]
            elif token.endswith("ies"):
                token = token[:-3] + "y"
            elif token.endswith("es"):
                token = token[:-2]
            elif token.endswith("s"):
                token = token[:-1]
        tokens.append(token)
    return tokens


def bm25_session_ids(item: dict[str, Any], limit: int, *, k1: float = 1.2, b: float = 0.75) -> list[str]:
    """Rank source sessions with per-haystack BM25 and a recency tie-break."""
    if limit < 1:
        return []
    query_terms = set(_rank_tokens(str(item["question"])))
    sessions = list(zip(item["haystack_session_ids"], item["haystack_sessions"]))
    documents = [_rank_tokens(" ".join(str(turn["content"]) for turn in session)) for _, session in sessions]
    count = len(documents)
    if not count:
        return []
    document_frequency = Counter(term for document in documents for term in set(document))
    average_length = sum(len(document) for document in documents) / count
    scored: list[tuple[float, int, str]] = []
    for index, ((session_id, _), document) in enumerate(zip(sessions, documents)):
        term_frequency = Counter(document)
        length = len(document)
        score = 0.0
        for term in query_terms:
            frequency = term_frequency[term]
            if not frequency:
                continue
            inverse_frequency = math.log(1 + (count - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            score += inverse_frequency * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length / average_length))
        scored.append((score, index, str(session_id)))
    return [session_id for _, _, session_id in sorted(scored, key=lambda row: (row[0], row[1]), reverse=True)[:limit]]


def lexical_session_ids(item: dict[str, Any], limit: int, *, ranker: str = "overlap-v1") -> list[str]:
    """Deterministic, label-free session ranking with a named policy."""
    if ranker == "bm25-v1":
        return bm25_session_ids(item, limit)
    if ranker != "overlap-v1":
        raise ValueError(f"Unknown session ranker: {ranker}")
    question_words = _words(item["question"])
    scored: list[tuple[int, int, str]] = []
    for index, (session_id, session) in enumerate(zip(item["haystack_session_ids"], item["haystack_sessions"])):
        session_words = _words(" ".join(str(turn["content"]) for turn in session))
        scored.append((len(question_words & session_words), index, str(session_id)))
    return [session_id for _, _, session_id in sorted(scored, key=lambda row: (row[0], row[1]), reverse=True)[:limit]]


def lexical_packet(item: dict[str, Any], limit_sessions: int, max_chars: int, *, ranker: str = "overlap-v1", session_ids: list[str] | None = None) -> tuple[list[str], str]:
    """Build a bounded, label-free packet from the most query-relevant turns."""
    ids = session_ids if session_ids is not None else lexical_session_ids(item, limit_sessions, ranker=ranker)
    question_words = set(_rank_tokens(item["question"])) if ranker == "bm25-v1" else _words(item["question"])
    source = {str(session_id): (date, session) for session_id, date, session in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"])}
    blocks: list[str] = []
    remaining = max_chars
    for session_id in ids:
        date, session = source[session_id]
        ranked_turns = sorted(
            enumerate(session),
            key=lambda pair: (len(question_words & (set(_rank_tokens(str(pair[1]["content"]))) if ranker == "bm25-v1" else _words(str(pair[1]["content"])))), pair[0]),
            reverse=True,
        )[:4]
        ranked_turns.sort(key=lambda pair: pair[0])
        header = f"SESSION {session_id} · {date}\n"
        if len(header) >= remaining:
            break
        lines = [header]
        for _, turn in ranked_turns:
            content = str(turn["content"])
            available = max(0, remaining - sum(len(line) + 1 for line in lines) - 30)
            if not available:
                break
            lines.append(f"{turn['role'].upper()}: {content[: min(2400, available)]}")
        block = "\n".join(lines)
        if len(block) <= len(header):
            continue
        blocks.append(block)
        remaining -= len(block) + 7
        if remaining <= 0:
            break
    return ids, "\n\n---\n\n".join(blocks)


def selected_session_packet(item: dict[str, Any], selected_ids: list[str], max_chars: int) -> str:
    """Keep complete model-selected sessions, in source chronology, within a hard budget.

    This is intentionally distinct from ``lexical_packet``: it lets the
    retrieval evaluation isolate loss caused by turn-level clipping after a
    session selector has chosen its candidates. Sessions are all-or-nothing so
    that a conversational update cannot be split from its surrounding context.
    """
    selected = set(selected_ids)
    blocks: list[str] = []
    remaining = max_chars
    for session_id, date, session in zip(
        item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
    ):
        if str(session_id) not in selected:
            continue
        turns = "\n".join(f"{turn['role'].upper()}: {turn['content']}" for turn in session)
        block = f"SESSION {session_id} · {date}\n{turns}"
        if len(block) + (7 if blocks else 0) > remaining:
            continue
        blocks.append(block)
        remaining -= len(block) + 7
    return "\n\n---\n\n".join(blocks)


def expand_session_ids(item: dict[str, Any], selected_ids: list[str], minimum: int, maximum: int) -> list[str]:
    """Add deterministic recall candidates without discarding model-selected IDs."""
    expanded = selected_ids[:maximum]
    if len(expanded) >= minimum:
        return expanded
    for session_id in lexical_session_ids(item, maximum):
        if session_id not in expanded:
            expanded.append(session_id)
        if len(expanded) >= minimum or len(expanded) >= maximum:
            break
    return expanded


def _session_manifest(item: dict[str, Any], max_chars_per_session: int = 900) -> str:
    """Timestamped, bounded candidate index for a model-assisted selector."""
    question_words = _words(item["question"])
    entries: list[str] = []
    for session_id, date, session in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
        ranked = sorted(
            enumerate(session),
            key=lambda pair: (len(question_words & _words(str(pair[1]["content"]))), pair[0]),
            reverse=True,
        )[:3]
        ranked.sort(key=lambda pair: pair[0])
        lines = []
        remaining = max_chars_per_session
        for _, turn in ranked:
            prefix = f"{turn['role'].upper()}: "
            chunk = str(turn["content"])[: max(0, remaining - len(prefix))]
            if chunk:
                lines.append(prefix + chunk)
                remaining -= len(prefix) + len(chunk)
            if remaining <= 0:
                break
        entries.append(f"ID={session_id} DATE={date}\n" + "\n".join(lines))
    return "\n\n---\n\n".join(entries)


def parse_selected_ids(text: str, valid_ids: set[str], limit: int) -> tuple[list[str], dict[str, Any]]:
    """Accept model JSON object or legacy array, but only retain declared candidate IDs.
    
    Returns (ids, metadata) where metadata contains premise verdict and missing elements if present.
    """
    import re
    metadata: dict[str, Any] = {"premise": "unknown", "missing": []}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "ids" in parsed:
            # New format: {"ids": [...], "premise": "...", "missing": [...]}
            ids = [str(value) for value in parsed["ids"]] if isinstance(parsed["ids"], list) else []
            metadata["premise"] = str(parsed.get("premise", "unknown"))
            metadata["missing"] = list(parsed.get("missing", []))
        elif isinstance(parsed, list):
            # Legacy format: just an array of IDs
            ids = [str(value) for value in parsed]
        else:
            ids = []
    except json.JSONDecodeError:
        ids = re.findall(r"[A-Za-z0-9_-]+", text)
    selected: list[str] = []
    for session_id in ids:
        if session_id in valid_ids and session_id not in selected:
            selected.append(session_id)
        if len(selected) == limit:
            break
    return selected, metadata


def model_session_ids(provider: Provider, model: str, item: dict[str, Any], limit: int) -> tuple[list[str], Usage]:
    manifest = _session_manifest(item)
    request = f"QUESTION:\n{item['question']}\n\nCANDIDATE SESSIONS:\n{manifest}\n\nSESSION IDS:"
    result = provider.complete(model=model, system=SELECTOR_SYSTEM, user=request)
    valid_ids = {str(session_id) for session_id in item["haystack_session_ids"]}
    ids, _ = parse_selected_ids(result.text, valid_ids, limit)  # Ignore metadata for session selection
    return ids, result.usage


def _threadline_answer(provider: Provider, model: str, item: dict[str, Any], ids: list[str], context: str, config: SmokeConfig):
    state = {
        "memory": {
            "selection_policy": {
                "oracle": "benchmark-oracle-evidence-v1",
                "lexical": "lexical-question-term-v1",
                "model": "model-assisted-session-selector-v1",
                "model-full": "model-assisted-full-session-selector-v1",
                "model-full-expand": "model-assisted-recall-expanded-full-session-selector-v1",
            }[config.selection],
            "selected_session_ids": ids,
            "sessions": context,
        }
    }
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        middleware = ContextMiddleware(Runtime(directory), ContextPolicy(max_state_chars=config.max_state_chars))
        middleware.runtime.create_session("case", state)
        return middleware.run(provider, model=model, session_id="case", system=SYSTEM, delta=item["question"]).result


def _judge_prompt(question: str, expected: str, candidate: str) -> str:
    return f"QUESTION:\n{question}\n\nREFERENCE:\n{expected}\n\nCANDIDATE:\n{candidate}\n\nVERDICT:"


def _cost(card: PriceCard, usages: Iterable[Usage]) -> float:
    return sum(card.cost(usage) or 0.0 for usage in usages)


def _category(item: dict[str, Any]) -> str:
    return "abstention" if str(item["question_id"]).endswith("_abs") else str(item["question_type"])


def stratified_cases(items: list[dict[str, Any]], config: SmokeConfig) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        groups.setdefault(_category(item), []).append(item)
    rng = random.Random(config.seed)
    selected: list[dict[str, Any]] = []
    for category in sorted(groups):
        candidates = groups[category][:]
        rng.shuffle(candidates)
        selected.extend(candidates[: config.cases_per_category])
    return selected


def run_smoke(
    provider: Provider,
    *,
    model: str,
    judge_model: str,
    dataset: Path,
    config: SmokeConfig,
    price_card: PriceCard,
) -> dict[str, Any]:
    items = json.loads(dataset.read_text())
    cases = stratified_cases(items, config)
    usages: list[Usage] = []
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(cases, start=1):
        if _cost(price_card, usages) >= config.cap_usd:
            raise RuntimeError(f"Stopped before case {index}: reported spend reached ${_cost(price_card, usages):.4f}, cap ${config.cap_usd:.2f}.")
        full = provider.complete(model=model, system=SYSTEM, user=_prompt(_session_text(item), item["question"]))
        if config.selection == "oracle":
            ids = [str(session_id) for session_id in item["answer_session_ids"]]
            context = _session_text(item, set(ids))
        elif config.selection == "lexical":
            ids, context = lexical_packet(item, config.max_sessions, config.max_state_chars - 4_000)
        elif config.selection in {"model", "model-full", "model-full-expand"}:
            ids, selector_usage = model_session_ids(provider, model, item, config.max_sessions)
            usages.append(selector_usage)
            if not ids:
                ids, context = lexical_packet(item, config.max_sessions, config.max_state_chars - 4_000)
            elif config.selection == "model-full-expand":
                ids = expand_session_ids(
                    item, ids, config.min_expanded_sessions, config.max_sessions
                )
                context = selected_session_packet(item, ids, config.max_state_chars - 4_000)
            elif config.selection == "model-full":
                context = selected_session_packet(item, ids, config.max_state_chars - 4_000)
            else:
                # Apply the same bounded-snippet policy after model selection.
                selected = set(ids)
                selected_item = {
                    **item,
                    # Keep dates, sessions, and IDs aligned in their original
                    # chronological order; the selector's rank is stored in ids.
                    "haystack_session_ids": [
                        session_id for session_id in item["haystack_session_ids"]
                        if str(session_id) in selected
                    ],
                    "haystack_dates": [
                        date for session_id, date in zip(item["haystack_session_ids"], item["haystack_dates"])
                        if str(session_id) in selected
                    ],
                    "haystack_sessions": [
                        session for session_id, session in zip(item["haystack_session_ids"], item["haystack_sessions"])
                        if str(session_id) in selected
                    ],
                }
                context = lexical_packet(
                    selected_item, len(ids), config.max_state_chars - 4_000
                )[1]
        else:
            raise ValueError(f"Unknown selection policy: {config.selection}")
        reduced = _threadline_answer(provider, model, item, ids, context, config)
        full_judge = provider.complete(model=judge_model, system=JUDGE_SYSTEM, user=_judge_prompt(item["question"], item["answer"], full.text))
        reduced_judge = provider.complete(model=judge_model, system=JUDGE_SYSTEM, user=_judge_prompt(item["question"], item["answer"], reduced.text))
        usages.extend((full.usage, reduced.usage, full_judge.usage, reduced_judge.usage))
        rows.append({
            "case": item["question_id"], "category": _category(item), "selected_sessions": len(ids),
            "baseline": {"input_tokens": full.usage.input_tokens, "output_tokens": full.usage.output_tokens, "answer": full.text, "passed": full_judge.text.strip().upper().startswith("PASS")},
            "oracle_context": {"input_tokens": reduced.usage.input_tokens, "output_tokens": reduced.usage.output_tokens, "answer": reduced.text, "passed": reduced_judge.text.strip().upper().startswith("PASS")},
        })
    baseline_tokens = sum(row["baseline"]["input_tokens"] or 0 for row in rows)
    reduced_tokens = sum(row["oracle_context"]["input_tokens"] or 0 for row in rows)
    return {
        "protocol": {"benchmark": "LongMemEval", "dataset": str(dataset), "selection": config.selection, "max_sessions": config.max_sessions, "disclosure": "Oracle selection is an upper-bound experiment. Lexical selection is a label-free deterministic baseline. Model selection is an experimental same-model retrieval policy, not an independent evaluator.", "model": model, "judge_model": judge_model, "cases": len(rows), "cap_usd": config.cap_usd, "price_card": price_card.__dict__},
        "summary": {"baseline_accuracy": sum(bool(row["baseline"]["passed"]) for row in rows) / len(rows), "oracle_context_accuracy": sum(bool(row["oracle_context"]["passed"]) for row in rows) / len(rows), "baseline_input_tokens": baseline_tokens, "oracle_context_input_tokens": reduced_tokens, "input_token_reduction_pct": (1 - reduced_tokens / baseline_tokens) * 100 if baseline_tokens else None, "reported_cost_usd": _cost(price_card, usages)},
        "rows": rows,
    }


def load_env_file(path: str | None) -> None:
    """Load only simple KEY=VALUE entries; never execute a dotenv file."""
    if not path:
        return
    import os
    for line in Path(path).read_text().splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key == "OPENAI_API_KEY" and value and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")
