"""Offline LoCoMo dataset adapter with explicit, auditable rendering choices."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import random
from typing import Any


LOCOMO_LOADER_VERSION = "v1"
LOCOMO_DATASET_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
LOCOMO_CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
LOCOMO_HEADLINE_EXCLUDES = ("locomo-adversarial",)
ADVERSARIAL_GOLD = "Not answerable: the conversation does not contain this information."
ROLE_MAPS = ("both-user", "a-user-b-assistant")
IMAGE_RENDERS = ("caption", "none")
QUESTION_DATE_POLICIES = ("last-session", "none")
DATE_FORMATS = ("lme", "raw")
_SESSION_KEY = re.compile(r"session_(\d+)")


def conversation_hash(ids: list[str], dates: list[str], sessions: list[list[dict[str, Any]]]) -> str:
    canonical = json.dumps({"haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": sessions}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _session_date(sample_id: str, number: int, raw: str, date_format: str) -> str:
    if date_format == "raw":
        return raw
    try:
        parsed = datetime.strptime(raw.strip(), "%I:%M %p on %d %B, %Y")
    except ValueError as exc:
        raise ValueError(f"{sample_id} session_{number}: unparseable date {raw!r}") from exc
    return parsed.strftime("%Y/%m/%d (%a) %H:%M")


def load_locomo(path: Path, *, role_map: str = "both-user", image_render: str = "caption", question_date: str = "last-session", date_format: str = "lme") -> list[dict[str, Any]]:
    if role_map not in ROLE_MAPS or image_render not in IMAGE_RENDERS or question_date not in QUESTION_DATE_POLICIES or date_format not in DATE_FORMATS:
        raise ValueError("Unknown LoCoMo loader option.")
    samples = json.loads(Path(path).read_text())
    output: list[dict[str, Any]] = []
    for sample in sorted(samples, key=lambda value: str(value["sample_id"])):
        sample_id = str(sample["sample_id"])
        conversation = sample["conversation"]
        session_numbers = sorted(int(match.group(1)) for key, value in conversation.items() if (match := _SESSION_KEY.fullmatch(str(key))) and isinstance(value, list))
        ids: list[str] = []
        dates: list[str] = []
        sessions: list[list[dict[str, Any]]] = []
        for number in session_numbers:
            raw_date = str(conversation.get(f"session_{number}_date_time", ""))
            formatted_date = _session_date(sample_id, number, raw_date, date_format)
            converted: list[dict[str, Any]] = []
            for turn in conversation[f"session_{number}"]:
                speaker = str(turn["speaker"])
                role = "user" if role_map == "both-user" or speaker == str(conversation["speaker_a"]) else "assistant"
                content = f"{speaker}: {turn.get('text', '')}"
                if image_render == "caption" and turn.get("blip_caption"):
                    content += f" [shared image: {turn['blip_caption']}]"
                converted.append({"role": role, "content": content, "dia_id": turn.get("dia_id")})
            ids.append(f"{sample_id}:S{number}")
            dates.append(formatted_date)
            sessions.append(converted)
        conv_hash = conversation_hash(ids, dates, sessions)
        latest_date = dates[-1] if dates else None
        for qa_index, qa in enumerate(sample.get("qa", [])):
            category = int(qa["category"])
            if category not in LOCOMO_CATEGORY_NAMES:
                raise ValueError(f"Unknown LoCoMo category {category} in {sample_id}.")
            if category == 5 and "answer" not in qa:
                gold, gold_kind = ADVERSARIAL_GOLD, "abstain"
            elif category == 5:
                gold, gold_kind = str(qa["answer"]), "explicit"
            else:
                gold, gold_kind = str(qa["answer"]), "answer"
            evidence = qa.get("evidence", [])
            evidence_session_ids: set[str] = set()
            evidence_parse_errors = 0
            for entry in evidence if isinstance(evidence, list) else []:
                matches = list(re.finditer(r"D(\d+):", str(entry)))
                evidence_session_ids.update(f"{sample_id}:S{match.group(1)}" for match in matches)
                if not matches:
                    evidence_parse_errors += 1
            output.append({
                "question_id": f"{sample_id}:q{qa_index:04d}",
                "question_type": f"locomo-{LOCOMO_CATEGORY_NAMES[category]}",
                "question": str(qa["question"]), "answer": gold,
                "question_date": latest_date if question_date == "last-session" else None,
                "haystack_session_ids": ids, "haystack_dates": dates, "haystack_sessions": sessions,
                "locomo": {"sample_id": sample_id, "qa_index": qa_index, "category": category, "gold_kind": gold_kind,
                           "adversarial_answer": qa.get("adversarial_answer"), "evidence": evidence,
                           "evidence_session_ids": sorted(evidence_session_ids), "evidence_parse_errors": evidence_parse_errors,
                           "conversation_hash": conv_hash},
            })
    return output


def dataset_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locomo_stratified_cases(items: list[dict[str, Any]], per_category: int, seed: int) -> list[dict[str, Any]]:
    if per_category < 0:
        raise ValueError("per_category must be >= 0")
    if per_category == 0:
        return sorted(items, key=lambda item: (item["locomo"]["sample_id"], item["locomo"]["qa_index"]))
    rng = random.Random(seed)
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for item in items:
        groups.setdefault(item["question_type"], {}).setdefault(item["locomo"]["sample_id"], []).append(item)
    chosen = []
    for category in sorted(groups):
        conversations = [groups[category][sample_id][:] for sample_id in sorted(groups[category])]
        for conversation in conversations:
            rng.shuffle(conversation)
        picked = []
        while len(picked) < per_category and any(conversations):
            for conversation in conversations:
                if conversation and len(picked) < per_category:
                    picked.append(conversation.pop(0))
        chosen.extend(picked)
    return sorted(chosen, key=lambda item: (item["locomo"]["sample_id"], item["locomo"]["qa_index"]))


def locomo_dataset_audit(path: Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text())
    items = load_locomo(path)
    counts = {category: sum(item["locomo"]["category"] == category for item in items) for category in range(1, 6)}
    session_count = turn_count = image_turns = dangling = chunks = 0
    per_conversation: dict[str, Any] = {}
    duplicates: dict[tuple[str, str], int] = {}
    for sample in raw:
        for qa in sample.get("qa", []):
            key = (str(sample.get("sample_id")), str(qa.get("question", "")))
            duplicates[key] = duplicates.get(key, 0) + 1
    from threadline.memory import ChunkConfig, _chunk_session
    for sample in raw:
        conversation = sample["conversation"]
        numbers = sorted(int(match.group(1)) for key, value in conversation.items() if (match := _SESSION_KEY.fullmatch(str(key))) and isinstance(value, list))
        conv_sessions = conv_turns = conv_images = conv_chunks = conv_dangling = 0
        conv_numbers = set(numbers)
        conv_dangling = sum(1 for key in conversation if (match := re.fullmatch(r"session_(\d+)_date_time", str(key))) and int(match.group(1)) not in conv_numbers)
        dangling += conv_dangling
        converted = next((item for item in items if item["locomo"]["sample_id"] == sample["sample_id"]), None)
        if converted:
            for sid, day, turns in zip(converted["haystack_session_ids"], converted["haystack_dates"], converted["haystack_sessions"]):
                conv_turns += len(turns)
                conv_images += sum("[shared image:" in turn["content"] for turn in turns)
                conv_chunks += len(_chunk_session(sid, day, turns, ChunkConfig()))
        qa_items = [item for item in items if item["locomo"]["sample_id"] == sample["sample_id"]]
        conv_sessions = len(numbers)
        session_count += conv_sessions; turn_count += conv_turns; image_turns += conv_images; chunks += conv_chunks
        per_conversation[str(sample["sample_id"])] = {
            "sessions": conv_sessions, "turns": conv_turns, "qa": len(qa_items),
            "by_category": {category: sum(item["locomo"]["category"] == category for item in qa_items) for category in range(1, 6)},
            "image_turns": conv_images, "chunks": conv_chunks, "dangling_date_keys": conv_dangling,
            "conversation_hash": qa_items[0]["locomo"]["conversation_hash"] if qa_items else None,
        }
    gold_kinds = {kind: sum(item["locomo"]["gold_kind"] == kind for item in items) for kind in ("answer", "abstain", "explicit")}
    return {"protocol": {"dataset": str(path), "dataset_sha256": dataset_sha256(path), "provider_calls": 0}, "summary": {"conversations": len(raw), "sessions": session_count, "turns": turn_count, "image_turns": image_turns, "qa": len(items), "by_category": counts, "gold_kinds": gold_kinds, "dangling_date_keys": dangling, "evidence_parse_errors": sum(item["locomo"]["evidence_parse_errors"] for item in items), "empty_evidence": sum(not item["locomo"]["evidence"] for item in items), "int_answers": sum(isinstance(qa.get("answer"), int) for sample in raw for qa in sample.get("qa", [])), "duplicate_questions": sum(count - 1 for count in duplicates.values() if count > 1), "chunks": chunks, "per_conversation": per_conversation}}


@dataclass(frozen=True)
class ThreadlineLoCoMoLoader:
    role_map: str = "both-user"
    image_render: str = "caption"
    question_date: str = "last-session"
    date_format: str = "lme"

    def __post_init__(self) -> None:
        if self.role_map not in ROLE_MAPS or self.image_render not in IMAGE_RENDERS or self.question_date not in QUESTION_DATE_POLICIES or self.date_format not in DATE_FORMATS:
            raise ValueError("Unknown LoCoMo loader option.")

    def load(self, path: Path) -> list[dict[str, Any]]:
        return load_locomo(path, role_map=self.role_map, image_render=self.image_render, question_date=self.question_date, date_format=self.date_format)

    def as_protocol(self) -> dict[str, str]:
        return {"locomo_loader_version": LOCOMO_LOADER_VERSION, "locomo_role_map": self.role_map, "locomo_image_render": self.image_render, "locomo_question_date": self.question_date, "locomo_date_format": self.date_format}
