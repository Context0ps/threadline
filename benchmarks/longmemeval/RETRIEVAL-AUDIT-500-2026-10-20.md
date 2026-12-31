# LongMemEval-S offline retrieval audit — 2026-10-20

## Scope

- Dataset: `longmemeval_s_cleaned.json`, 500 cases, all seven categories.
- Retrieval: Threadline's deterministic, label-free
  `lexical-question-term-v1` session selector.
- Provider calls: **0**.
- LongMemEval `answer_session_ids` are used only after retrieval to score
  diagnostic recall. They are never supplied to the selector.

This is an engineering diagnostic, not task-accuracy, API-token, cost, or
quality-preservation evidence. Serialized character counts are intentionally
not reported as tokens or billing savings.

## Aggregate results

| Policy | Answer-session recall | Full answer-session coverage | Serialized-character reduction |
| --- | ---: | ---: | ---: |
| Lexical top 1 | 38.19% | 21.60% | 98.93% |
| Lexical top 4 | 74.68% | 67.20% | 95.51% |
| Lexical top 8 | 84.18% | 77.40% | 91.47% |

The top-8 diagnostic has useful recall but misses all required sessions in
22.60% of cases. The largest weakness is multi-session reasoning: 60.33% full
answer-session coverage at top 8. This confirms that lexical session retrieval
is an appropriate cheap baseline and regression signal, not a release policy.

## Per-category full answer-session coverage

| Category | Top 1 | Top 4 | Top 8 |
| --- | ---: | ---: | ---: |
| Abstention | 10.00% | 63.33% | 73.33% |
| Knowledge update | 0.00% | 81.94% | 90.28% |
| Multi-session | 0.00% | 48.76% | 60.33% |
| Single-session assistant | 76.79% | 92.86% | 96.43% |
| Single-session preference | 13.33% | 43.33% | 60.00% |
| Single-session user | 70.31% | 90.62% | 93.75% |
| Temporal reasoning | 10.24% | 59.84% | 74.80% |

## Next gate

Run `longmemeval-semantic-holdout` only after providing a distinct answer and
judge model, explicit current price cards, a hard budget cap, and a new report
path. The pre-registered study is 70 stratified cases: 10 per category.

Machine-readable source:
`retrieval-audit-500-2026-10-20.json`.
