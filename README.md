<p align="center">
  <a href="https://context0ps.github.io/threadline-site/">
    <img src="docs/assets/brand/readme-banner.png" alt="Threadline: stop paying the token tax. Local, versioned memory for AI agents" width="100%">
  </a>
</p>

[English](README.md) | [简体中文](README.zh-CN.md) | [Website](https://context0ps.github.io/threadline-site/)

[![CI](https://github.com/Context0ps/threadline/actions/workflows/ci.yml/badge.svg)](https://github.com/Context0ps/threadline/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Your agent forgets, and replaying the whole conversation to make it remember runs up the token bill.
**Threadline gives AI agents local, versioned memory and answers from a few selected facts instead of the full history. On LongMemEval-S it came within one question of full history while sending the answering model 97% fewer input tokens.**

<sub>97.15% fewer answer-model input tokens; 82.23% fewer counting the fact-selection calls. Building the memory is a separate cost — see [Results](docs/results.md).</sub>

<!-- DEMO VIDEO: embed the recorded demo here. -->

![Threadline quickstart demo](docs/demo/quickstart.gif)

<sub>No-model quickstart: init → remember → recall → update → recall → inspect. Re-record with `vhs docs/demo/quickstart.tape`.</sub>

## Why Threadline

- 📌 **Smaller prompts every turn.** The answering model reads selected facts, not the transcript — 97.15% less answer-model input on the LongMemEval-S holdout (82.23% with selection).
- 🗂️ **Typed facts with sources.** Subject, predicate, value, confidence, and source — plus a short evidence quote when a model extracts the fact.
- 🔄 **Updates that keep history.** An update replaces the active value without deleting the old one; earlier values stay recallable.
- ⏱️ **Time-aware retrieval.** Benchmark pipelines use time-window cues and cue expansion to find the sessions that matter.
- 📏 **Measured, reproducible evaluation.** Reports record models, settings, usage, and a `prompt_hash` so configurations stay comparable.

## Quick start (60 seconds)

Requires Python 3.10+. No model calls:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e .

threadline --data-dir .threadline init customer-42
threadline --data-dir .threadline remember customer-42 "customer-42" preference "email updates" --source support-turn-1
threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"

threadline --data-dir .threadline remember customer-42 "customer-42" preference "phone updates" --operation update --source support-turn-2
threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"
threadline --data-dir .threadline inspect customer-42
```

The last recall returns `phone updates`, linked to the fact it replaced. Default `--operation assert` keeps distinct values active together.

## Results

| Benchmark | Full history | Threadline | Answer-model input |
|---|---|---|---|
| LongMemEval-S (70-q holdout) | 61/70 (87.1%) | 60/70 (85.7%) | 97.15% less |
| LoCoMo (200 q, cat. 1–4) | 132/200 (66%) | 112/200 (56%) | 95.4% less |

Single runs, model-judged; ingestion cost is not in the input columns. Full numbers and caveats: [docs/results.md](docs/results.md).

## Use with an agent

Add `threadline-mcp` as a stdio MCP server (`THREADLINE_DATA_DIR` or `.threadline` by default). Tools: `threadline_create_session`, `threadline_get_context`, `threadline_commit_state`, `threadline_remember`, `threadline_recall`, `threadline_audit`. A Codex plugin lives in [`plugins/threadline/`](plugins/threadline/). MCP and `threadline recall` use local hybrid retrieval with no model calls.

## Docs

- [Results](docs/results.md) · [Reproduce benchmarks](docs/reproduce.md) · [Configuration](docs/configuration.md)
- [Architecture](docs/architecture.md) · [Experiments & local models](docs/experiments.md) · [Evaluation protocol](docs/evaluation-protocol.md)
- [Benchmark catalog](benchmarks/README.md) · [Pre-release audit](docs/pre-release-audit.md)

## Roadmap

- Run LongMemEval-S on all 500 questions.
- Close the LoCoMo gap on list, date, and multi-fact questions.
- Expose the benchmark pipeline through the library and MCP.
- Rust memory engine (shadow mode first): [docs/roadmap-rust-v2.md](docs/roadmap-rust-v2.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `python -m unittest discover -s tests -p 'test_*.py'`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).
