# LongMemEval incremental semantic-memory pilot — 2026-10-06

## Scope

- One fixed LongMemEval-S question from each of seven categories (7 total; seed `20261006`)
- Extraction, fact selection, answering, and model-based judging: `gpt-6-luna`
- Baseline: complete timestamped history on every answer
- Semantic arm: extract each source session once into typed facts, supersede updates in the local ledger, then model-select at most 12 facts for each answer
- Reported-cost estimate: **$0.218679**; hard cap: $7.50

This is a directional engineering pilot, not independent validation. The same model extracts, selects, and answers; grading is also model-based.

## Result

| Measure | Full-history baseline | Semantic-memory arm |
| --- | ---: | ---: |
| Accuracy | 100.0% (7/7) | 71.4% (5/7) |
| Answer-call input tokens | 730,921 | 1,764 |
| Per-answer fact-selection input tokens | — | 36,625 total |
| One-time session-ingestion input tokens | — | 755,053 |

The semantic answer payload used **99.76%** fewer input tokens than full history. It did **not** meet the quality gate: knowledge-update and single-session-assistant each failed once.

## Lifecycle accounting

The fact ledger is built once, then reused. On this exact seven-query slice, the
one-time ingestion cost is about the same size as reading full history once;
fact selection plus final answer average about 5,484 input tokens per future
query, compared with about 104,417 baseline input tokens per query. Under that
specific workload shape, the raw input-token break-even is approximately the
eighth downstream query. This is an input-token calculation, not an API-billing
or universal savings claim.

## Decision

This validates the architecture: model-selected typed facts improved the first
semantic pilot from 42.9% to 71.4% while making answer-time context tiny. It is
not ready for public quality-preservation messaging. The next gate is a larger,
repeatable sample with an independent judge or human audit, plus targeted work
on update extraction and assistant-originated facts.

The machine-readable report is `semantic-model-accounted-smoke-2026-10-06.json`.
