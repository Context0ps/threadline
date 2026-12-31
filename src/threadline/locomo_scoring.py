"""Offline implementation of the official LoCoMo answer token-F1 metrics."""

from __future__ import annotations

from collections import Counter
import re
import string
from pathlib import Path
from typing import Callable


_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the|and)\b")


def normalize_answer(value: object) -> str:
    text = str(value).replace(",", "").lower()
    text = "".join(char for char in text if char not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def f1_score(pred: object, gold: object, stem: Callable[[str], str]) -> float:
    predicted = [stem(word) for word in normalize_answer(pred).split()]
    expected = [stem(word) for word in normalize_answer(gold).split()]
    same = sum((Counter(predicted) & Counter(expected)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(predicted), same / len(expected)
    return 2 * precision * recall / (precision + recall)


def multi_f1(pred: object, gold: object, stem: Callable[[str], str]) -> float:
    predicted = [part.strip() for part in str(pred).split(",")]
    expected = [part.strip() for part in str(gold).split(",")]
    return sum(max(f1_score(p, g, stem) for p in predicted) for g in expected) / len(expected)


def locomo_qa_score(category: int, pred: object, gold: object, stem: Callable[[str], str]) -> float:
    if category == 5:
        lowered = str(pred).lower()
        return float("no information available" in lowered or "not mentioned" in lowered)
    if category == 3:
        gold = str(gold).split(";")[0].strip()
    return multi_f1(pred, gold, stem) if category == 1 else f1_score(pred, gold, stem)


class ThreadlineLoCoMoScorer:
    def __init__(self, stemmer: str = "porter-nltk") -> None:
        if stemmer == "none":
            self.stem = lambda word: word
            self.protocol_name = "none"
        elif stemmer == "porter-nltk":
            try:
                import nltk
                from nltk.stem import PorterStemmer
            except ImportError as exc:
                raise ImportError("porter-nltk requires the optional 'locomo' extra (nltk>=3.8)") from exc
            self.stem = PorterStemmer().stem
            self.protocol_name = f"porter-nltk-{nltk.__version__}"
        else:
            raise ValueError(f"Unknown LoCoMo stemmer: {stemmer}")

    def score(self, category: int, pred: object, gold: object) -> float:
        return locomo_qa_score(category, pred, gold, self.stem)


def locomo_f1_audit(report_path: Path, stemmer: str = "porter-nltk") -> dict:
    """Re-score saved report answers without provider calls."""
    import json
    from threadline.locomo import dataset_sha256, load_locomo, LOCOMO_CATEGORY_NAMES
    report = json.loads(Path(report_path).read_text())
    dataset_path = Path(report["protocol"]["dataset"])
    if dataset_sha256(dataset_path) != report["protocol"]["dataset_sha256"]:
        raise ValueError("LoCoMo dataset hash changed since the report was created")
    items = {item["question_id"]: item for item in load_locomo(dataset_path)}
    scorer = ThreadlineLoCoMoScorer(stemmer)
    rows = []
    for row in report.get("rows", []):
        item = items[str(row["case"])]
        category, gold = item["locomo"]["category"], item["answer"]
        rows.append({"case": row["case"], "category": category,
            "f1_baseline": None if category == 5 else scorer.score(category, row["baseline"]["answer"], gold),
            "f1_semantic": None if category == 5 else scorer.score(category, row["semantic_context"]["answer"], gold),
            "official_adversarial_match_baseline": scorer.score(category, row["baseline"]["answer"], gold) if category == 5 else None,
            "official_adversarial_match_semantic": scorer.score(category, row["semantic_context"]["answer"], gold) if category == 5 else None})
    headline = [row for row in rows if row["category"] != 5]
    by_category = {}
    for category, name in LOCOMO_CATEGORY_NAMES.items():
        selected = [row for row in rows if row["category"] == category]
        if selected:
            base = [row["f1_baseline"] for row in selected if row["f1_baseline"] is not None]
            semantic = [row["f1_semantic"] for row in selected if row["f1_semantic"] is not None]
            by_category[f"locomo-{name}"] = {"cases": len(selected), "baseline_mean": sum(base) / len(base) if base else None, "semantic_mean": sum(semantic) / len(semantic) if semantic else None}
    return {"protocol": {"source_report": str(report_path), "source_prompt_hash": report["protocol"].get("prompt_hash"), "f1_stemmer": scorer.protocol_name, "provider_calls": 0, "disclosure": "Zero provider calls; re-scores stored answers only."}, "summary": {"cases": len(rows), "headline_baseline_mean": sum(row["f1_baseline"] for row in headline) / len(headline) if headline else None, "headline_semantic_mean": sum(row["f1_semantic"] for row in headline) / len(headline) if headline else None, "by_category": by_category}, "rows": rows}
