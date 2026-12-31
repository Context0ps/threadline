#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

output_dir="benchmarks/deterministic/results"
mkdir -p "$output_dir"

PYTHONPATH=src python3 -m threadline.cli local-memory-regression \
  --output "$output_dir/local-memory-regression.json"

PYTHONPATH=src python3 -m threadline.cli longmemeval-retrieval-audit \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --session-limits 1,4,8 \
  --output "$output_dir/longmemeval-s-retrieval-audit-500.json"
