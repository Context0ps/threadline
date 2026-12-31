# Threadline semantic-memory repeated smoke — 2026-10-07

## Scope

- LongMemEval-S; two deterministic trials; two cases from each of seven categories per trial
- **28 questions total**, seeds `20261006` and `20261007`
- `gpt-6-luna` for extraction, fact selection, answering, and same-model grading
- $3.00 cap; reported run cost: **$2.693036**

Same-model grading is useful iteration evidence, not independent validation.

## Result

| Arm | Correct | Accuracy |
| --- | ---: | ---: |
| Full-history baseline | 24 / 28 | 85.7% |
| Threadline semantic memory | 25 / 28 | 89.3% |

There was one paired semantic-memory win (a single-session preference case),
no paired regressions, and three cases both arms missed. This is the first
repeated sample in this project where the semantic arm exceeded the full-history
baseline at the aggregate level.

## Category view

| Category | Baseline | Semantic memory |
| --- | ---: | ---: |
| Abstention | 4/4 | 4/4 |
| Knowledge update | 4/4 | 4/4 |
| Multi-session | 3/4 | 3/4 |
| Single-session assistant | 4/4 | 4/4 |
| Single-session preference | 3/4 | 4/4 |
| Single-session user | 4/4 | 4/4 |
| Temporal reasoning | 2/4 | 2/4 |

## Context and cost

- Full-history answer input: **2,931,207** tokens
- Semantic final-answer input: **13,051** tokens (**99.55% lower**)
- One-time ingestion input: **3,227,618** tokens
- Fact-selection input: **2,270,076** tokens

Using the report's Luna price card, recurring semantic selection plus answer
cost about **$0.008262 per answer**, compared with **$0.010509** for repeatedly
sending full history: a **21.4% recurring saving**. The richer retrieval path
requires about **$2.1724** in one-time ingestion for this slice, producing an
estimated raw cost break-even around **967 reuses** of the same memory.

## What this means

Threadline now has evidence that it can preserve—and on this small repeated
same-model slice slightly improve—answer correctness while dramatically
shrinking the final context sent to the answering model. It does not yet have
evidence for a universal quality or savings claim: the sample is small,
grading is same-model, and the current high-recall configuration only pays off
economically in very long-lived, heavily reused memories.

Machine-readable source: `semantic-repeated-2x2-smoke-2026-10-07.json`.
