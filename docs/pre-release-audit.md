# Pre-release audit (v0.1.0 public preview)

Date: 2026-12-31  
Scope: full git history of all known branches for
`Context0ps/threadline`, plus working-tree scans.  
Tools: `gitleaks` v8.21.2 (working tree + 42 commits), targeted `git log` /
`git grep` for keys, `.env`, dataset filenames, `/Users/` paths, and large
blobs. **No history rewrite was performed.**

## Summary

| Finding | Severity | Recommendation |
| --- | --- | --- |
| No API keys, tokens, or `.env` contents in history (gitleaks clean) | none | None |
| Deleted benchmark **result/checkpoint JSON** still reachable in history | medium | Prefer a fresh squashed public mirror, or `git filter-repo` before making the repo public if you want those blobs gone |
| Author emails `juan.cubeddu@gmail.com` in commit metadata | low | Expected for an identified maintainer; optional mailmap / rewrite only if privacy is a concern |
| `threadline-visual-explainer/` creative brief with older quality claims | low | Keep private or rewrite before marketing use; do not treat as product evidence |
| Committed `src/threadline.egg-info/` (MIT metadata) | low | Removed from tracking in the preview PR; covered by `.gitignore` |
| Plugin author previously `"Local developer"` | low | Updated to `Threadline Contributors` in the preview PR |
| `tests/fixtures/locomo-mini.json` | info | Tiny synthetic fixture for unit tests, not the LoCoMo corpus — OK to keep |

## Secrets

- `gitleaks detect` on the working tree: **no leaks found**.
- `gitleaks detect` over git history (42 commits): **no leaks found**.
- Targeted searches for `sk-…`, embedded `OPENAI_API_KEY=…`, `ghp_`, AWS
  access keys, and private-key PEM blocks: **no credential material**.

## Datasets and large binaries

- Full LoCoMo / LongMemEval / GAIA corpora are **not** in the current tree and
  were **not** found as committed dataset files in history.
- `.gitignore` already excludes `benchmarks/**/*.json` (except
  `benchmarks/registry.json`).
- History still contains **deleted** engineering artifacts (not third-party
  corpora), introduced then removed in `ea35670` (“Measure latency and protect
  local benchmark data”), including:
  - `benchmarks/checkpoint/semantic-holdout-70-checkpoint-2026-10-20.json`
    (~18 KB) — partial holdout checkpoint with model answers and token counts
  - `benchmarks/deterministic/results/longmemeval-s-retrieval-audit-500.json`
    (~9 KB) and sibling offline result JSONs
  - `benchmarks/local-memory-regression-2026-10-20.json`
- No blobs larger than 500 KB were found in history.
- No GIF/MP4 binaries were previously committed.

## Personal / internal material

- Commit authors include `Juan Cubeddu <juan.cubeddu@gmail.com>` /
  `cubeddu <juan.cubeddu@gmail.com>` and `Cursor Agent`.
- No `/Users/casa` or other absolute personal home paths in tracked file
  contents.
- `threadline-visual-explainer/` holds HyperFrames creative notes
  (`BRIEF.md` cites older accuracy/token figures that are **not** the current
  README evidence). Flag as internal marketing WIP.

## Recommendation for going public

1. **Safe enough for a private→public flip** if the deleted checkpoint/result
   JSON and maintainer email are acceptable to leave in history.
2. **Stronger hygiene:** publish a **fresh squashed repository** (or run
   `git filter-repo` to drop `benchmarks/checkpoint/**` and
   `benchmarks/deterministic/results/**`) so unreachable blobs cannot be
   recovered from old commits. Do this **before** tagging `v0.1.0` if you
   choose the rewrite path.
3. Do **not** rewrite history on the existing private remote after others have
   based work on it without coordinating clones.
