# Threadline semantic-memory cost model — 2026-10-06

## What this measures

This model is computed from provider-reported token usage in the seven-case
incremental semantic-memory pilot, using the versioned `gpt-6-luna` price card
saved in that report (`$0.10 / 1M` input tokens and `$0.50 / 1M` output tokens,
effective `2026-10-06`). It separates:

1. **One-time ingestion** — extracting source sessions into typed memory.
2. **Recurring selection** — choosing relevant facts from that memory for each answer.
3. **Recurring answer context** — sending the selected facts to the answer model.

It is a workload-specific scenario model, not live invoice data, a universal
pricing forecast, or a quality claim.

## Measured unit economics

| Metric | Measured value |
| --- | ---: |
| Full-history baseline per answer | $0.010487 |
| One-time semantic-memory ingestion | $0.140496 |
| Recurring fact selection per answer | $0.000563 |
| Recurring semantic answer per answer | $0.000054 |
| Total recurring semantic cost per answer | $0.000617 |
| Recurring saving after memory exists | $0.009870 / answer (94.1%) |
| Break-even | about **15** downstream answers |

The initial ingest is not free. On this workload, Threadline costs more for a
new memory or a short interaction, then becomes cheaper when the same durable
memory is reused. That is the honest product boundary.

## Cost at different reuse volumes

| Downstream answers using the same memory | Full history | Threadline semantic memory | Difference |
| ---: | ---: | ---: | ---: |
| 1 | $0.010487 | $0.141114 | -$0.130626 |
| 7 | $0.073410 | $0.144817 | -$0.071407 |
| 15 | $0.157306 | $0.149754 | **+$0.007552** |
| 25 | $0.262177 | $0.155926 | **+$0.106251 (40.5%)** |
| 100 | $1.048709 | $0.202216 | **+$0.846492 (80.7%)** |

## Claims we can responsibly make today

- Threadline provides an auditable, provider-usage-based cost model for a named workload and price card.
- On this pilot's workload shape, semantic-memory **answer-time** context used 99.76% fewer input tokens than repeatedly sending full history.
- At the measured prices, recurring calls were 94.1% cheaper after the memory had been created; the initial ingest broke even at about 15 reuses.

## Claims we cannot make yet

- We cannot say Threadline always saves money: a one-off or short workflow costs more here.
- We cannot claim quality preservation: the pilot scored 5/7 versus 7/7 full history.
- We cannot turn this pilot into universal API billing, model-quality, or production-performance evidence.

Reproduce the projection with:

```bash
PYTHONPATH=src python3 -c 'from threadline.cli import main; main()' \
  cost-model \
  --report benchmarks/longmemeval/semantic-model-accounted-smoke-2026-10-06.json \
  --volumes 1,7,15,25,100
```
