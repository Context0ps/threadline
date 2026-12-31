# Threadline semantic-memory repeated smoke v2 — 2026-10-06

## Result

On the same 28-question, two-trial LongMemEval-S slice as the preceding study,
v2 reached **85.7% (24/28)** semantic-memory accuracy—the same aggregate score
as the full-history baseline.

| Arm | Correct | Accuracy |
| --- | ---: | ---: |
| Full-history baseline | 24 / 28 | 85.7% |
| Threadline semantic memory v2 | 24 / 28 | 85.7% |

This is same-model grading (`gpt-6-luna` extracts, answers, and judges), so it
is a promising internal quality signal, **not independent validation**.

## What changed versus the previous repeated run

| Measure | Previous | v2 |
| --- | ---: | ---: |
| Semantic accuracy | 64.3% (18/28) | 85.7% (24/28) |
| Answer-context input reduction | 99.63% | 99.55% |
| Total reported run cost | $1.1681 | $2.7002 |

v2 repaired the prior assistant-fact collapse (1/4 → 4/4) and preserved
abstention and single-session user facts. It still has paired regressions: one
knowledge-update and one temporal-reasoning case passed with full history but
failed with semantic memory; two different cases moved the other direction.

## Cost implication

The improved accuracy came with much broader fact selection and more expensive
extraction. Using the report's `gpt-6-luna` price card:

| Lifecycle measure | v2 estimate |
| --- | ---: |
| Full-history baseline per answer | $0.010509 |
| One-time memory ingestion | $2.172405 |
| Recurring semantic selection + answer per answer | $0.008272 |
| Recurring saving after ingestion | $0.002237 / answer (21.3%) |
| Estimated cost break-even | about **971** reuses |

Therefore v2 is a **quality-for-cost tradeoff**, not an immediate savings win.
It establishes that richer memory retrieval can close this sample's aggregate
quality gap; the next optimization target is selective recall so it retains
that accuracy without sending a much larger fact ledger to the selector.

## Claim boundary

We can say that v2 matched this named same-model benchmark slice at the
aggregate level and used far less final answer context. We cannot say it is
quality-preserving generally, independently validated, or cost-saving for
short/medium workloads.

Machine-readable source: `semantic-repeated-2x2-smoke-v2-2026-10-06.json`.
