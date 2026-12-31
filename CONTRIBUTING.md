# Contributing to Threadline

Thanks for helping improve Threadline. This project is a local, measured context
runtime for durable AI-agent memory. Contributions should stay auditable,
measured, and honest about what the evidence supports.

## Development setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -p 'test_*.py'
python -m py_compile src/threadline/*.py
```

Optional LoCoMo scoring dependencies:

```bash
pip install -e '.[locomo]'
```

## Tests and quality gates

Before opening a pull request, run:

```bash
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -p 'test_*.py'
python3 -m py_compile src/threadline/*.py
```

Add a test for any new invariant when you change retrieval, extraction, costs,
or benchmark behavior. Update `docs/evaluation-protocol.md` in the same change.

## Behavior changes require named opt-in flags

Every non-default behavior change must go behind a **Threadline-named** opt-in
flag (for example `threadline-verify-v1`, `threadline-versions-v1`). Record the
flag, its default, and the reason it exists in `docs/evaluation-protocol.md`.

Do not silently change library, MCP, or CLI defaults, and do not change the
registered LongMemEval / LoCoMo prompt hashes without an explicit, documented
protocol change.

## Datasets and secrets

- Never commit benchmark datasets (`locomo*.json`, `longmemeval*.json`, and
  related corpus files). LoCoMo is CC BY-NC; keep it local.
- Never commit `.env` files, API keys, tokens, or credentials.
- Do not run paid live evaluations in CI. Paid studies need an explicit budget
  cap and a report output path, and they stay out of default contributor flows.

## Pull requests

1. Open one focused PR with a clear description of what changed and how you
   tested it.
2. Prefer additive, backward-compatible output schemas.
3. Do not rewrite historical reports or fixtures to improve a headline number.
4. Sign off every commit (Developer Certificate of Origin):

```bash
git commit -s -m "Your message"
```

By using `-s`, you certify the [Developer Certificate of Origin](https://developercertificate.org/).

## Translations

The short README is translated as `README.<lang>.md` next to `README.md`.

- Keep the language switcher line at the top in sync across every README
  variant, for example: `[English](README.md) | [简体中文](README.zh-CN.md)`.
  Add later languages the same way (`README.es.md`, `README.ja.md`,
  `README.ko.md`, …).
- Translate only the short front-page README. Leave `docs/` in English unless
  a dedicated translation PR is agreed.
- Preserve commands, flags, numbers, and `prompt_hash` values exactly.
- When the English README changes structure or claims, update every
  `README.<lang>.md` in the same PR when you can, or open a follow-up labeled
  for translations.

## Code of conduct

Participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Security reports

See [SECURITY.md](SECURITY.md). Do not open public issues for vulnerabilities.
