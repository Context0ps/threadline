# Results

| Benchmark | Full history | Threadline | Answer-model input | Answer and selection input |
|---|---|---|---|---|
| LongMemEval-S, 70-question stratified holdout (October 23, 2026) | 61/70 (87.1%) | 60/70 (85.7%) | 97.15% less | 82.23% less |
| LoCoMo, 200 questions, categories 1 to 4 | 132/200 (66%) | 112/200 (56%) | 95.4% less | 30.2% less |

- On LongMemEval-S, Threadline answered one fewer question correctly than full history (three questions only Threadline got right, four only full history got right).
- On LoCoMo, Threadline currently trails full history by 10 percentage points, particularly on questions that involve lists, dates, or multiple facts.
- The input columns compare tokens sent to the answering model alone, and to that model plus the model calls that select facts. Neither includes ingestion.
- These are single runs, graded by a model judge. Threadline doesn't claim lower total cost, higher accuracy than full history, or faster responses. Building memory per question adds cost; see the [cost model](../benchmarks/longmemeval/SEMANTIC-COST-MODEL-2026-10-06.md).

Headline figure used on the README: **97.15%** fewer answer-model input tokens; **82.23%** fewer counting the fact-selection calls. Building the memory is a separate cost.

Reproduce these runs in [reproduce.md](reproduce.md). Evaluation rules live in [evaluation-protocol.md](evaluation-protocol.md).
