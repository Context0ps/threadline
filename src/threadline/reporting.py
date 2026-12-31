"""Transparent cost and evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from threadline.models import Usage


@dataclass(frozen=True)
class PriceCard:
    model: str
    input_per_million_usd: float
    output_per_million_usd: float
    effective_date: str

    def cost(self, usage: Usage) -> float | None:
        if usage.input_tokens is None or usage.output_tokens is None:
            return None
        return (usage.input_tokens * self.input_per_million_usd + usage.output_tokens * self.output_per_million_usd) / 1_000_000


def usage_cost(price_card: PriceCard, bucket: dict[str, Any]) -> float:
    """Price a reported usage bucket; never substitute an estimate for missing usage."""
    input_tokens, output_tokens = bucket.get("input_tokens"), bucket.get("output_tokens")
    if input_tokens is None or output_tokens is None:
        raise ValueError("Cost projection requires provider-reported input and output token counts.")
    return price_card.cost(Usage(int(input_tokens), int(output_tokens))) or 0.0


def semantic_cost_projection(report: dict[str, Any], *, volumes: Sequence[int] = (1, 7, 15, 25, 100)) -> dict[str, Any]:
    """Project the measured semantic-memory lifecycle at specified answer volumes.

    The input report must be produced by ``run_semantic_smoke``. Ingestion is a
    one-time cost, while fact selection and final answer context recur per
    answer. This is a scenario model for the measured workload, not a pricing
    forecast or a quality claim.
    """
    protocol = report["protocol"]
    price_card = PriceCard(**protocol["price_card"])
    rows = report["rows"]
    if not rows:
        raise ValueError("Cost projection requires at least one benchmark row.")
    def total(bucket: str) -> float:
        return sum(usage_cost(price_card, row[bucket]) for row in rows)
    baseline_total = total("baseline")
    ingestion_total = total("ingestion")
    selection_total = total("fact_selection")
    semantic_answer_total = total("semantic_context")
    sample_answers = len(rows)
    baseline_per_answer = baseline_total / sample_answers
    recurring_per_answer = (selection_total + semantic_answer_total) / sample_answers
    savings_per_answer = baseline_per_answer - recurring_per_answer
    break_even_answers = ingestion_total / savings_per_answer if savings_per_answer > 0 else None
    projections = []
    for volume in volumes:
        if volume < 1:
            raise ValueError("Projection volumes must be positive integers.")
        baseline_cost = baseline_per_answer * volume
        semantic_cost = ingestion_total + recurring_per_answer * volume
        projections.append({
            "answers": volume,
            "baseline_cost_usd": baseline_cost,
            "semantic_cost_usd": semantic_cost,
            "savings_usd": baseline_cost - semantic_cost,
            "savings_pct": (1 - semantic_cost / baseline_cost) * 100 if baseline_cost else None,
        })
    return {
        "price_card": price_card.__dict__, "sample_answers": sample_answers,
        "baseline_per_answer_usd": baseline_per_answer,
        "one_time_ingestion_usd": ingestion_total,
        "recurring_fact_selection_per_answer_usd": selection_total / sample_answers,
        "recurring_semantic_answer_per_answer_usd": semantic_answer_total / sample_answers,
        "recurring_semantic_total_per_answer_usd": recurring_per_answer,
        "recurring_savings_per_answer_usd": savings_per_answer,
        "break_even_answers": break_even_answers,
        "projections": projections,
    }


def summary(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    rows = list(rows)
    measured = [row for row in rows if row.get("input_tokens") is not None]
    return {
        "runs": len(rows),
        "measured_runs": len(measured),
        "success_rate": sum(bool(row.get("passed")) for row in rows) / len(rows) if rows else 0.0,
        "input_tokens": sum(int(row["input_tokens"]) for row in measured),
        "output_tokens": sum(int(row.get("output_tokens") or 0) for row in measured),
        "latency_ms": sum(int(row.get("latency_ms") or 0) for row in rows),
    }
