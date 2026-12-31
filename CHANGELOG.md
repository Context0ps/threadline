# Changelog

All notable changes to Threadline are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added

- Public early-preview packaging: Apache-2.0 license, `NOTICE`, contributor
  docs (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`), issue and PR
  templates, and a GitHub Actions CI workflow for Python 3.10–3.12.
- Short README plus linked docs (`docs/results.md`, `docs/reproduce.md`,
  `docs/configuration.md`, `docs/architecture.md`, `docs/experiments.md`), a
  reproducible terminal demo (`docs/demo/`), and `README.zh-CN.md`.
- Draft Rust v2 engine roadmap (`docs/roadmap-rust-v2.md`).

### Changed

- License from MIT to Apache-2.0.
- README rewritten as a scannable front page for the public preview; detailed
  numbers, reproduce commands, and earlier experiments live under `docs/`.

### Notes

- This is an early open-source preview. Current evidence does not pass the
  documented quality-preservation gate; see `docs/evaluation-protocol.md`.
- Library, MCP, and CLI defaults are unchanged. Registered benchmark prompt
  hashes remain `49cea6c36440d80b` (LongMemEval all-on) and `8c77ca8fc48a8103`
  (LoCoMo all-on).
