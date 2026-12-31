# Reproduce the benchmarks

Place the datasets locally. LongMemEval-S goes in `benchmarks/longmemeval/longmemeval_s_cleaned.json`. LoCoMo is licensed CC BY-NC: download it yourself into `benchmarks/locomo/locomo10.json` and don't commit it. Put your OpenAI key in `.env` as `OPENAI_API_KEY`.

Prices below are the October 23, 2026 price card. Update them if your prices differ. The judge model must differ from the answer model.

## LongMemEval-S

```bash
LM=(
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json --model gpt-6-luna --judge-model gpt-6-astra
  --cases-per-category 10 --ingest-policy lazy --session-cue threadline-timewindow-v1
  --cue-expansion threadline-cueexpand-v1 --cue-weight 0.5 --retrieval-control threadline-verify-v1
  --catalog-depth threadline-adaptive-v1 --version-policy threadline-flat-v1 --workers 7
  --ingest-workers 1 --answer-input-per-million 0.05 --answer-output-per-million 0.25
  --judge-input-per-million 5.0 --judge-output-per-million 25.0 --price-card-date 2026-10-23
  --cap-usd 5.00 --env-file .env
)

threadline longmemeval-semantic-holdout "${LM[@]}" --estimate-only --output reports/holdout70-estimate.json
```

The estimate makes no model calls and saves its result to a separate file. The expected `prompt_hash` is `49cea6c36440d80b`. Run the paid evaluation without `--estimate-only`:

```bash
threadline longmemeval-semantic-holdout "${LM[@]}" --output reports/holdout70.json
```

This LongMemEval run used `--version-policy threadline-flat-v1`. To use resolved fact versions in a separate run, pass `--version-policy threadline-versions-v1`.

## LoCoMo

```bash
pip install -e '.[locomo]'

LC=(
  --dataset benchmarks/locomo/locomo10.json --model gpt-6-luna --judge-model gpt-6-astra
  --cases-per-category 50 --locomo-categories 1,2,3,4 --ingest-policy eager
  --session-cue threadline-timewindow-v1 --cue-expansion threadline-cueexpand-v1 --cue-weight 0.5
  --retrieval-control threadline-verify-v1 --catalog-depth threadline-adaptive-v1 --version-policy threadline-versions-v1
  --workers 7 --ingest-workers 1 --answer-input-per-million 0.05
  --answer-output-per-million 0.25 --judge-input-per-million 5.0 --judge-output-per-million 25.0
  --price-card-date 2026-10-23 --cap-usd 4.00 --env-file .env
)

threadline locomo-semantic-holdout "${LC[@]}" --estimate-only --output reports/locomo200-estimate.json
```

The expected LoCoMo `prompt_hash` is `8c77ca8fc48a8103`. Run the paid evaluation without `--estimate-only`:

```bash
threadline locomo-semantic-holdout "${LC[@]}" --output reports/locomo200.json
```

## Checkpoints and free checks

Both commands use seed `20261006` by default and checkpoint after every case. To continue a partial run, repeat the same command with the same arguments and output path, and add `--resume`. You may raise `--cap-usd`; the cost already recorded counts toward the new cap.

Run free checks before a paid evaluation:

```bash
threadline local-memory-regression --output benchmarks/local-memory-regression.json
threadline longmemeval-retrieval-audit \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --session-limits 1,4,8 \
  --output benchmarks/longmemeval/retrieval-audit.json
```

See every option with `threadline longmemeval-semantic-holdout --help` or `threadline locomo-semantic-holdout --help`. Change one flag at a time to compare mechanisms. Named flags and experimental options are documented in [configuration.md](configuration.md).

See also [results.md](results.md) and [evaluation-protocol.md](evaluation-protocol.md).
