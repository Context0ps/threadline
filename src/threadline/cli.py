"""End-user command line interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from threadline.evals import EvalCase, run_baseline_case, run_harness_case
from threadline.middleware import ContextMiddleware
from threadline.longmemeval import SmokeConfig, load_env_file, run_smoke
from threadline.memory import FactDraft, OpenAIFactExtractor, SemanticMemory
from threadline.offline_evals import (
    preference_trigger_audit, run_local_memory_regression,
    run_longmemeval_retrieval_audit, session_recall,
)
from threadline.semantic_eval import abstention_detector_audit, SemanticSmokeConfig, run_repeated_semantic_smoke, run_semantic_smoke
from threadline.models import ProviderResult, Usage
from threadline.providers import OllamaProvider, OpenAIResponsesProvider, ProviderRequestError
from threadline.reporting import semantic_cost_projection, summary
from threadline.reporting import PriceCard
from threadline.runtime import Runtime
from threadline.locomo import locomo_dataset_audit
from threadline.locomo_scoring import locomo_f1_audit, ThreadlineLoCoMoScorer
from threadline.locomo_eval import ThreadlineLoCoMoRunConfig, estimate_locomo, read_report_exclude_ids, run_locomo_semantic_holdout
from threadline.cues import threadline_cue_audit
from threadline.gather_audit import run_gather_audit


class DemoProvider:
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        return ProviderResult("ACK", Usage(input_tokens=len(system + user) // 4, output_tokens=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="threadline", description="Measured context runtime")
    parser.add_argument("--data-dir", default=".threadline")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init"); init.add_argument("session")
    inspect = sub.add_parser("inspect"); inspect.add_argument("session")
    remember = sub.add_parser("remember", help="Store an explicit typed memory fact.")
    remember.add_argument("session"); remember.add_argument("subject"); remember.add_argument("predicate"); remember.add_argument("value")
    remember.add_argument("--source", default="cli", help="Audit source label for this fact.")
    remember.add_argument("--operation", choices=("assert", "update"), default="assert", help="assert keeps distinct values; update supersedes the active value.")
    remember.add_argument("--role", choices=("user", "assistant"), default="user", help="Who stated the fact.")
    recall = sub.add_parser("recall", help="Retrieve typed memory for a query, including superseded facts when the query asks about earlier values.")
    recall.add_argument("session"); recall.add_argument("query")
    ingest = sub.add_parser("memory-ingest", help="Extract and store typed facts with an OpenAI model.")
    ingest.add_argument("session"); ingest.add_argument("text")
    ingest.add_argument("--model", required=True); ingest.add_argument("--env-file")
    ingest.add_argument("--provider", choices=("openai", "ollama"), default="openai")
    ingest.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama base URL when --provider ollama.")
    ingest.add_argument("--source", default="model-extraction", help="Audit source label for extracted facts.")
    cost_model = sub.add_parser("cost-model", help="Project measured semantic-memory lifecycle cost from a semantic smoke JSON report.")
    cost_model.add_argument("--report", required=True, type=Path)
    cost_model.add_argument("--volumes", default="1,7,15,25,100", help="Comma-separated positive answer counts.")
    sub.add_parser("demo-eval")
    live = sub.add_parser("live-eval", help="Run a real OpenAI baseline/harness comparison.")
    live.add_argument("--model", required=True, help="OpenAI model identifier to evaluate.")
    smoke = sub.add_parser("longmemeval-smoke", help="Run a budget-capped LongMemEval context-retrieval smoke.")
    smoke.add_argument("--dataset", required=True, type=Path, help="Path to longmemeval_s_cleaned.json.")
    smoke.add_argument("--model", required=True, help="OpenAI answer model identifier.")
    smoke.add_argument("--judge-model", required=True, help="OpenAI model used only for PASS/FAIL judging.")
    smoke.add_argument("--cases-per-category", type=int, default=5)
    smoke.add_argument("--cap-usd", type=float, default=7.50)
    smoke.add_argument("--selection", choices=("oracle", "lexical", "model", "model-full", "model-full-expand"), default="oracle", help="Context-packet selector; model-full-expand adds recall candidates and preserves complete selected sessions.")
    smoke.add_argument("--max-sessions", type=int, default=8, help="Maximum sessions passed to the non-oracle lexical selector.")
    smoke.add_argument("--min-expanded-sessions", type=int, default=4, help="Recall floor for model-full-expand; selected sessions are supplemented with lexical candidates.")
    smoke.add_argument("--env-file", help="Optional simple dotenv file; only OPENAI_API_KEY is loaded and never executed or printed.")
    smoke.add_argument("--output", type=Path, default=Path("longmemeval-smoke.json"))
    semantic_smoke = sub.add_parser("longmemeval-semantic-smoke", help="Evaluate incremental typed-fact memory on LongMemEval.")
    semantic_smoke.add_argument("--dataset", required=True, type=Path, help="Path to longmemeval_s_cleaned.json.")
    semantic_smoke.add_argument("--model", required=True, help="OpenAI model used for extraction and answering.")
    semantic_smoke.add_argument("--judge-model", required=True, help="OpenAI model used only for PASS/FAIL judging.")
    semantic_smoke.add_argument("--cases-per-category", type=int, default=1, help="Use one during pilots; ingestion performs one extraction call per session.")
    semantic_smoke.add_argument("--retrieval", choices=("lexical", "model"), default="lexical", help="Fact-ledger retrieval policy; model selects facts from the bounded ledger.")
    semantic_smoke.add_argument("--ingest-policy", choices=("eager", "incremental", "lazy"), default="eager", help="Ingestion mode: eager (all upfront), incremental (new chunks as they arrive), lazy (on-demand at question time).")
    semantic_smoke.add_argument("--session-ranker", choices=("overlap-v1", "bm25-v1"), default="bm25-v1", help="Named label-free session ranker used by lazy ingestion and snippets.")
    semantic_smoke.add_argument("--preference-trigger", choices=("v1", "v2"), default="v2", help="Named preference-fact quota trigger; use v1 for the pre-change ablation.")
    semantic_smoke.add_argument("--baseline-question-date", choices=("on", "off"), default="on", help="Give the full-history baseline the semantic arm's QUESTION_DATE.")
    semantic_smoke.add_argument("--abstain-detector", choices=("v1", "v2"), default="v1", help="Detector that gates abstention retry; v2 normalizes contractions and hedge markers.")
    semantic_smoke.add_argument("--answer-selector-hints", choices=("show", "hide"), default="show", help="Expose selector premise/missing hints to the answer model.")
    semantic_smoke.add_argument("--session-cue", choices=("none", "threadline-timewindow-v1"), default="none")
    semantic_smoke.add_argument("--cue-expansion", choices=("none", "threadline-cueexpand-v1"), default="none")
    semantic_smoke.add_argument("--cue-weight", type=float, default=0.5)
    semantic_smoke.add_argument("--retrieval-control", choices=("threadline-oneshot-v1", "threadline-verify-v1"), default="threadline-oneshot-v1")
    semantic_smoke.add_argument("--catalog-depth", choices=("threadline-fixed200-v1", "threadline-adaptive-v1"), default="threadline-fixed200-v1")
    semantic_smoke.add_argument("--no-prefilter", action="store_true", help="Disable BM25 prefilter before LLM selector.")
    semantic_smoke.add_argument("--no-snippet-fallback", action="store_true", help="Disable snippet fallback for weak premise.")
    semantic_smoke.add_argument("--trials", type=int, default=1, help="Repeat with sequential deterministic sample seeds.")
    semantic_smoke.add_argument("--require-independent-judge", action="store_true", help="Reject a judge model equal to the extraction/answer model.")
    semantic_smoke.add_argument("--judge-input-per-million", type=float, help="Required for an independent judge; its input USD price per million tokens.")
    semantic_smoke.add_argument("--judge-output-per-million", type=float, help="Required for an independent judge; its output USD price per million tokens.")
    semantic_smoke.add_argument("--cap-usd", type=float, default=7.50)
    semantic_smoke.add_argument("--env-file", help="Optional simple dotenv file; only OPENAI_API_KEY is loaded and never executed or printed.")
    semantic_smoke.add_argument("--output", type=Path, default=Path("longmemeval-semantic-smoke.json"))
    local_regression = sub.add_parser("local-memory-regression", help="Run deterministic, zero-provider-call memory invariants.")
    local_regression.add_argument("--output", type=Path, default=Path("local-memory-regression.json"))
    retrieval_audit = sub.add_parser("longmemeval-retrieval-audit", help="Run a zero-provider-call retrieval diagnostic over LongMemEval labels.")
    retrieval_audit.add_argument("--dataset", required=True, type=Path, help="Path to longmemeval_s_cleaned.json.")
    retrieval_audit.add_argument("--session-limits", default="1,4,8", help="Comma-separated lexical retrieval limits to audit.")
    retrieval_audit.add_argument("--max-state-chars", type=int, default=48_000)
    retrieval_audit.add_argument("--output", type=Path, default=Path("longmemeval-retrieval-audit.json"))
    recall_audit = sub.add_parser("longmemeval-session-recall", help="Run the zero-provider-call session-ranker recall diagnostic.")
    recall_audit.add_argument("--dataset", required=True, type=Path)
    recall_audit.add_argument("--ranker", required=True, choices=("overlap-v1", "bm25-v1"))
    recall_audit.add_argument("--ks", default="4,8,12", help="Comma-separated positive rank cutoffs.")
    recall_audit.add_argument("--output", required=True, type=Path)
    preference_audit = sub.add_parser("longmemeval-preference-trigger-audit", help="Run the zero-provider-call preference-trigger coverage audit.")
    preference_audit.add_argument("--dataset", required=True, type=Path)
    preference_audit.add_argument("--output", required=True, type=Path)
    abstention_audit = sub.add_parser("longmemeval-abstention-audit", help="Re-score abstention detectors over a saved report with zero provider calls.")
    abstention_audit.add_argument("--report", required=True, type=Path)
    abstention_audit.add_argument("--output", required=True, type=Path)
    holdout = sub.add_parser("longmemeval-semantic-holdout", help="Run the pre-registered 70-case, independently judged semantic-memory study.")
    holdout.add_argument("--dataset", required=True, type=Path, help="Path to longmemeval_s_cleaned.json.")
    holdout.add_argument("--model", required=True, help="OpenAI model used for extraction, selection, and answers.")
    holdout.add_argument("--judge-model", required=True, help="A model ID distinct from --model.")
    holdout.add_argument("--cases-per-category", type=int, default=10, help="Cases per category (10 for full 70-case holdout, 2 for 14-case check).")
    holdout.add_argument("--retrieval", choices=("lexical", "model"), default="model")
    holdout.add_argument("--ingest-policy", choices=("eager", "incremental", "lazy"), default="eager", help="Ingestion mode.")
    holdout.add_argument("--session-ranker", choices=("overlap-v1", "bm25-v1"), default="bm25-v1", help="Named label-free session ranker used by lazy ingestion and snippets.")
    holdout.add_argument("--preference-trigger", choices=("v1", "v2"), default="v2", help="Named preference-fact quota trigger; use v1 for the pre-change ablation.")
    holdout.add_argument("--baseline-question-date", choices=("on", "off"), default="on", help="Give the full-history baseline the semantic arm's QUESTION_DATE; off reproduces pre-change baselines.")
    holdout.add_argument("--abstain-detector", choices=("v1", "v2"), default="v1", help="Detector that gates abstention retry; v2 normalizes contractions and hedge markers.")
    holdout.add_argument("--answer-selector-hints", choices=("show", "hide"), default="show", help="Expose selector premise/missing hints to the answer model.")
    holdout.add_argument("--session-cue", choices=("none", "threadline-timewindow-v1"), default="none")
    holdout.add_argument("--cue-expansion", choices=("none", "threadline-cueexpand-v1"), default="none")
    holdout.add_argument("--cue-weight", type=float, default=0.5)
    holdout.add_argument("--retrieval-control", choices=("threadline-oneshot-v1", "threadline-verify-v1"), default="threadline-oneshot-v1")
    holdout.add_argument("--catalog-depth", choices=("threadline-fixed200-v1", "threadline-adaptive-v1"), default="threadline-fixed200-v1")
    holdout.add_argument("--version-policy", choices=("threadline-flat-v1", "threadline-versions-links-v1", "threadline-versions-v1"), default="threadline-flat-v1")
    holdout.add_argument("--answer-inference", choices=("none", "threadline-infer-v1"), default="none")
    holdout.add_argument("--entity-gather", choices=("none", "threadline-hub-gather-v1"), default="none")
    holdout.add_argument("--seed", type=int, default=20261006, help="Deterministic stratified sampling seed.")
    holdout.add_argument("--case-ids", default="", help="Optional comma-separated question IDs, filtered after the registered sample.")
    holdout.add_argument("--no-prefilter", action="store_true", help="Disable BM25 prefilter.")
    holdout.add_argument("--no-snippet-fallback", action="store_true", help="Disable snippet fallback.")
    holdout.add_argument("--no-abstain-retry", action="store_true", help="Disable abstention-consistency retry with snippet fallback.")
    holdout.add_argument("--answer-prompt", choices=["v3a", "v3b", "v3c"], default="v3b", help="Answer prompt version: v3a (strict), v3b (calibrated), or v3c (partial-evidence answering).")
    holdout.add_argument("--store-context", action="store_true", help="Store full rendered answer context text in each row (about 20k chars/row).")
    holdout.add_argument("--answer-input-per-million", required=True, type=float)
    holdout.add_argument("--answer-output-per-million", required=True, type=float)
    holdout.add_argument("--judge-input-per-million", required=True, type=float)
    holdout.add_argument("--judge-output-per-million", required=True, type=float)
    holdout.add_argument("--price-card-date", required=True, help="Date/version of the supplied price card.")
    holdout.add_argument("--cap-usd", required=True, type=float, help="Hard cap for this paid run; use a value large enough to finish all cases.")
    holdout.add_argument("--env-file", help="Optional simple dotenv file; only OPENAI_API_KEY is loaded and never executed or printed.")
    holdout.add_argument("--output", required=True, type=Path, help="New JSON report path for this paid study.")
    holdout.add_argument("--resume", action="store_true", help="Resume a compatible per-case checkpoint at --output after a transient failure or prior cap.")
    holdout.add_argument("--estimate-only", action="store_true", help="Dry-run cost estimation using dataset stats and price cards, without provider calls.")
    holdout.add_argument("--workers", type=int, default=1, help="Number of concurrent case workers (default: 1 = serial).")
    holdout.add_argument("--max-retries", type=int, default=6, help="Maximum retry attempts for provider calls (default: 6).")
    holdout.add_argument("--ingest-workers", type=int, default=1, help="Number of concurrent session workers within each case ingestion (default: 1).")
    holdout.add_argument("--max-inflight", type=int, default=16, help="Global max concurrent requests across all workers (default: 16).")
    holdout.add_argument("--threadline-ingest-schedule", choices=("threadline-serial-digest-v1", "threadline-parallel-v1", "threadline-wave-digest-v1"), default=None)
    holdout.add_argument("--threadline-ingest-fanout", choices=("session", "chunk"), default="session")
    holdout.add_argument("--threadline-extract-cache", type=Path, help="Directory for opt-in content-addressed extraction replay cache.")
    holdout.add_argument("--threadline-extract-cache-mode", choices=("off", "record", "reuse"), default="off")
    locomo = sub.add_parser("locomo-semantic-holdout", help="Evaluate build-once/query-many semantic memory on LoCoMo.")
    locomo.add_argument("--dataset", required=True, type=Path); locomo.add_argument("--model", required=True); locomo.add_argument("--judge-model", required=True)
    locomo.add_argument("--cases-per-category", type=int, default=10); locomo.add_argument("--seed", type=int, default=20261006)
    locomo.add_argument("--locomo-categories", default="1,2,3,4,5"); locomo.add_argument("--conversations", default=""); locomo.add_argument("--case-ids", default="")
    locomo.add_argument("--retrieval", choices=("lexical", "model"), default="model")
    locomo.add_argument("--ingest-policy", choices=("eager", "incremental", "lazy", "eager-warm"), default="eager")
    locomo.add_argument("--session-ranker", choices=("overlap-v1", "bm25-v1"), default="bm25-v1")
    locomo.add_argument("--preference-trigger", choices=("v1", "v2"), default="v2"); locomo.add_argument("--baseline-question-date", choices=("on", "off"), default="on")
    locomo.add_argument("--abstain-detector", choices=("v1", "v2"), default="v1"); locomo.add_argument("--answer-selector-hints", choices=("show", "hide"), default="show")
    locomo.add_argument("--answer-prompt", choices=("v3a", "v3b", "v3c"), default="v3b")
    locomo.add_argument("--session-cue", choices=("none", "threadline-timewindow-v1"), default="none")
    locomo.add_argument("--cue-expansion", choices=("none", "threadline-cueexpand-v1"), default="none"); locomo.add_argument("--cue-weight", type=float, default=0.5)
    locomo.add_argument("--retrieval-control", choices=("threadline-oneshot-v1", "threadline-verify-v1"), default="threadline-oneshot-v1")
    locomo.add_argument("--catalog-depth", choices=("threadline-fixed200-v1", "threadline-adaptive-v1"), default="threadline-fixed200-v1")
    locomo.add_argument("--version-policy", choices=("threadline-flat-v1", "threadline-versions-links-v1", "threadline-versions-v1"), default="threadline-flat-v1")
    locomo.add_argument("--answer-inference", choices=("none", "threadline-infer-v1"), default="none")
    locomo.add_argument("--entity-gather", choices=("none", "threadline-hub-gather-v1"), default="none")
    locomo.add_argument("--locomo-role-map", choices=("both-user", "a-user-b-assistant"), default="both-user")
    locomo.add_argument("--locomo-image-render", choices=("caption", "none"), default="caption")
    locomo.add_argument("--locomo-question-date", choices=("last-session", "none"), default="last-session")
    locomo.add_argument("--locomo-date-format", choices=("lme", "raw"), default="lme")
    locomo.add_argument("--f1-stemmer", choices=("porter-nltk", "none"), default="porter-nltk")
    locomo.add_argument("--memory-cache-dir", type=Path, default=Path("reports/locomo-memory-cache")); locomo.add_argument("--memory-cache", choices=("reuse", "rebuild"), default="reuse")
    locomo.add_argument("--workers", type=int, default=1); locomo.add_argument("--ingest-workers", type=int, default=1); locomo.add_argument("--max-inflight", type=int, default=16)
    locomo.add_argument("--threadline-ingest-schedule", choices=("threadline-serial-digest-v1", "threadline-parallel-v1", "threadline-wave-digest-v1"), default=None)
    locomo.add_argument("--threadline-ingest-fanout", choices=("session", "chunk"), default="session")
    locomo.add_argument("--threadline-extract-cache", type=Path); locomo.add_argument("--threadline-extract-cache-mode", choices=("off", "record", "reuse"), default="off")
    locomo.add_argument("--report-exclude-ids", type=Path, help="Optional newline-delimited IDs or report JSON whose case IDs are excluded from a secondary headline only.")
    locomo.add_argument("--answer-input-per-million", type=float, default=0.05); locomo.add_argument("--answer-output-per-million", type=float, default=0.25)
    locomo.add_argument("--judge-input-per-million", type=float, default=5.0); locomo.add_argument("--judge-output-per-million", type=float, default=25.0)
    locomo.add_argument("--price-card-date", default="2026-10-23"); locomo.add_argument("--cap-usd", type=float, default=3.0)
    locomo.add_argument("--no-prefilter", action="store_true"); locomo.add_argument("--no-snippet-fallback", action="store_true"); locomo.add_argument("--no-abstain-retry", action="store_true")
    locomo.add_argument("--store-context", action="store_true"); locomo.add_argument("--env-file"); locomo.add_argument("--output", required=True, type=Path)
    locomo.add_argument("--resume", action="store_true"); locomo.add_argument("--estimate-only", action="store_true")
    dataset_audit = sub.add_parser("locomo-dataset-audit", help="Profile a local LoCoMo dataset without provider calls.")
    dataset_audit.add_argument("--dataset", required=True, type=Path); dataset_audit.add_argument("--output", required=True, type=Path)
    f1_audit = sub.add_parser("locomo-f1-audit", help="Re-score a saved LoCoMo report without provider calls.")
    f1_audit.add_argument("--report", required=True, type=Path); f1_audit.add_argument("--output", required=True, type=Path); f1_audit.add_argument("--f1-stemmer", choices=("porter-nltk", "none"), default="porter-nltk")
    version_audit = sub.add_parser("threadline-version-audit", help="Inspect version grouping offline.")
    version_audit.add_argument("--fixture", type=Path); version_audit.add_argument("--report", type=Path); version_audit.add_argument("--output", type=Path)
    cue_audit = sub.add_parser("threadline-cue-audit", help="Audit retrieval cue evidence reach with zero provider calls.")
    cue_audit.add_argument("--benchmark", required=True, choices=("longmemeval", "locomo")); cue_audit.add_argument("--dataset", required=True, type=Path)
    cue_audit.add_argument("--output", required=True, type=Path); cue_audit.add_argument("--cases-per-category", type=int, default=10); cue_audit.add_argument("--seed", type=int, default=20261006)
    cue_audit.add_argument("--session-cue", choices=("none", "threadline-timewindow-v1"), default="threadline-timewindow-v1"); cue_audit.add_argument("--cues-file", type=Path)
    cue_audit.add_argument("--cue-weight", type=float, default=0.5); cue_audit.add_argument("--limit", type=int, default=8); cue_audit.add_argument("--session-ranker", choices=("overlap-v1", "bm25-v1"), default="bm25-v1")
    cue_audit.add_argument("--locomo-role-map", choices=("both-user", "a-user-b-assistant"), default="both-user"); cue_audit.add_argument("--locomo-image-render", choices=("caption", "none"), default="caption")
    cue_audit.add_argument("--locomo-question-date", choices=("last-session", "none"), default="last-session"); cue_audit.add_argument("--locomo-date-format", choices=("lme", "raw"), default="lme")
    gather_audit = sub.add_parser("threadline-gather-audit", help="Audit deterministic entity gathering against cached LoCoMo evidence without provider calls.")
    gather_audit.add_argument("--benchmark", required=True, choices=("locomo",))
    gather_audit.add_argument("--dataset", required=True, type=Path)
    gather_audit.add_argument("--memory-cache-dir", required=True, type=Path)
    gather_audit.add_argument("--model", default="gpt-6-luna")
    gather_audit.add_argument("--cases-per-category", type=int, default=50)
    gather_audit.add_argument("--locomo-categories", default="1,2,3,4")
    gather_audit.add_argument("--seed", type=int, default=20261006)
    gather_audit.add_argument("--ingest-workers", type=int, default=1)
    gather_audit.add_argument("--threadline-ingest-schedule", choices=("threadline-serial-digest-v1", "threadline-parallel-v1", "threadline-wave-digest-v1"), default=None)
    gather_audit.add_argument("--locomo-role-map", choices=("both-user", "a-user-b-assistant"), default="both-user")
    gather_audit.add_argument("--locomo-image-render", choices=("caption", "none"), default="caption")
    gather_audit.add_argument("--locomo-question-date", choices=("last-session", "none"), default="last-session")
    gather_audit.add_argument("--locomo-date-format", choices=("lme", "raw"), default="lme")
    gather_audit.add_argument("--output", required=True, type=Path)
    local_semantic = sub.add_parser("longmemeval-semantic-local", help="Run a local-Ollama semantic-memory development study with zero hosted API spend.")
    local_semantic.add_argument("--dataset", required=True, type=Path)
    local_semantic.add_argument("--model", required=True, help="Installed Ollama model ID, for example gemma4:latest.")
    local_semantic.add_argument("--judge-model", help="Optional installed Ollama judge model; defaults to --model and is not independent validation.")
    local_semantic.add_argument("--cases-per-category", type=int, default=1)
    local_semantic.add_argument("--retrieval", choices=("lexical", "model"), default="lexical")
    local_semantic.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    local_semantic.add_argument("--output", required=True, type=Path)
    local_semantic.add_argument("--resume", action="store_true")
    hybrid_semantic = sub.add_parser("longmemeval-semantic-hybrid", help="Run Gemma through Ollama and grade each arm with a distinct OpenAI judge.")
    hybrid_semantic.add_argument("--dataset", required=True, type=Path)
    hybrid_semantic.add_argument("--model", required=True, help="Installed Ollama answer/extraction model ID, for example gemma4:latest.")
    hybrid_semantic.add_argument("--judge-model", required=True, help="OpenAI judge model ID, for example gpt-6-astra.")
    hybrid_semantic.add_argument("--cases-per-category", type=int, default=1)
    hybrid_semantic.add_argument("--retrieval", choices=("lexical", "model"), default="lexical")
    hybrid_semantic.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    hybrid_semantic.add_argument("--judge-input-per-million", required=True, type=float, help="Judge input USD price per million tokens from a dated price card.")
    hybrid_semantic.add_argument("--judge-output-per-million", required=True, type=float, help="Judge output USD price per million tokens from a dated price card.")
    hybrid_semantic.add_argument("--price-card-date", required=True, help="Date/version of the supplied judge price card.")
    hybrid_semantic.add_argument("--cap-usd", required=True, type=float, help="Hard cap for Astra judging; local Ollama compute is not monetized.")
    hybrid_semantic.add_argument("--env-file", help="Optional simple dotenv file; only OPENAI_API_KEY is loaded and never executed or printed.")
    hybrid_semantic.add_argument("--output", required=True, type=Path)
    hybrid_semantic.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    runtime = Runtime(args.data_dir)
    if args.command == "init":
        print(json.dumps({"version": runtime.create_session(args.session)}, indent=2))
    elif args.command == "inspect":
        state, version = runtime.read(args.session)
        print(json.dumps({"version": version, "state": state, "events": runtime.events(args.session)}, indent=2))
    elif args.command == "remember":
        fact = FactDraft(args.subject, args.predicate, args.value, source_role=args.role, operation=args.operation)
        print(json.dumps({"facts": SemanticMemory(runtime).remember(args.session, [fact], source=args.source)}, indent=2))
    elif args.command == "recall":
        result = SemanticMemory(runtime).recall(args.session, args.query)
        print(json.dumps({"facts": list(result.facts), "confidence": result.confidence, "expanded": result.expanded, "strategy": result.strategy}, indent=2))
    elif args.command == "memory-ingest":
        try:
            if args.provider == "openai":
                load_env_file(args.env_file)
                provider = OpenAIResponsesProvider()
            else:
                provider = OllamaProvider(base_url=args.ollama_url)
            facts, usage = SemanticMemory(runtime).ingest(
                args.session, args.text, OpenAIFactExtractor(provider, args.model), source=args.source,
            )
        except (ValueError, ProviderRequestError) as exc:
            parser.error(str(exc))
        print(json.dumps({"facts": facts, "usage": usage.__dict__}, indent=2))
    elif args.command == "cost-model":
        try:
            volumes = tuple(int(value) for value in args.volumes.split(",") if value.strip())
            print(json.dumps(semantic_cost_projection(json.loads(args.report.read_text()), volumes=volumes), indent=2))
        except (ValueError, OSError, json.JSONDecodeError, KeyError) as exc:
            parser.error(str(exc))
    elif args.command == "longmemeval-smoke":
        load_env_file(args.env_file)
        try:
            provider = OpenAIResponsesProvider()
            report = run_smoke(
                provider, model=args.model, judge_model=args.judge_model, dataset=args.dataset,
                config=SmokeConfig(cases_per_category=args.cases_per_category, cap_usd=args.cap_usd, selection=args.selection, max_sessions=args.max_sessions, min_expanded_sessions=args.min_expanded_sessions),
                price_card=PriceCard(args.model, 0.10, 0.50, "2026-10-06"),
            )
        except (ValueError, ProviderRequestError, RuntimeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "longmemeval-semantic-smoke":
        load_env_file(args.env_file)
        try:
            config = SemanticSmokeConfig(
                session_ranker=args.session_ranker,
                preference_trigger=args.preference_trigger,
                baseline_question_date=args.baseline_question_date,
                abstain_detector=args.abstain_detector,
                answer_selector_hints=args.answer_selector_hints,
                session_cue=args.session_cue, cue_expansion=args.cue_expansion, cue_weight=args.cue_weight,
                retrieval_control=args.retrieval_control, catalog_depth=args.catalog_depth,
                cases_per_category=args.cases_per_category, cap_usd=args.cap_usd, retrieval=args.retrieval,
                require_independent_judge=args.require_independent_judge,
                ingest_policy=args.ingest_policy,
                use_prefilter=not args.no_prefilter,
                use_snippet_fallback=not args.no_snippet_fallback
            )
            if args.require_independent_judge and (args.judge_input_per_million is None or args.judge_output_per_million is None):
                parser.error("Independent judging requires --judge-input-per-million and --judge-output-per-million for accurate cost reporting.")
            judge_card = PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, "user-supplied") if args.judge_input_per_million is not None and args.judge_output_per_million is not None else None
            runner_args = {"model": args.model, "judge_model": args.judge_model, "dataset": args.dataset, "config": config, "price_card": PriceCard(args.model, 0.10, 0.50, "2026-10-06"), "judge_price_card": judge_card}
            report = run_semantic_smoke(OpenAIResponsesProvider(), **runner_args) if args.trials == 1 else run_repeated_semantic_smoke(OpenAIResponsesProvider(), **runner_args, trials=args.trials, total_cap_usd=args.cap_usd)
        except (ValueError, ProviderRequestError, RuntimeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "local-memory-regression":
        report = run_local_memory_regression()
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["token_claim"]}, indent=2))
    elif args.command == "longmemeval-retrieval-audit":
        try:
            limits = tuple(int(value) for value in args.session_limits.split(",") if value.strip())
            report = run_longmemeval_retrieval_audit(args.dataset, session_limits=limits, max_state_chars=args.max_state_chars)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "policies": {name: policy["summary"] for name, policy in report["policies"].items()}, "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "longmemeval-session-recall":
        try:
            ks = tuple(int(value) for value in args.ks.split(",") if value.strip())
            report = session_recall(args.dataset, ranker=args.ranker, ks=ks)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "longmemeval-preference-trigger-audit":
        try:
            report = preference_trigger_audit(args.dataset)
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "triggers": report["triggers"], "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "longmemeval-abstention-audit":
        try:
            report = abstention_detector_audit(args.report)
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["disclosure"]}, indent=2))
    elif args.command == "locomo-dataset-audit":
        try:
            report = locomo_dataset_audit(args.dataset)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        from threadline.locomo import LOCOMO_DATASET_SHA256
        if report["protocol"]["dataset_sha256"] != LOCOMO_DATASET_SHA256:
            print("WARNING: LoCoMo dataset SHA256 differs from the registered dataset.", file=sys.stderr)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "provider_calls": 0}, indent=2))
    elif args.command == "locomo-f1-audit":
        try:
            report = locomo_f1_audit(args.report, args.f1_stemmer)
        except (OSError, ValueError, ImportError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "provider_calls": 0}, indent=2))
    elif args.command == "threadline-version-audit":
        if bool(args.fixture) == bool(args.report):
            parser.error("Provide exactly one of --fixture or --report.")
        try:
            if args.fixture:
                fixture = json.loads(args.fixture.read_text())
                report = {"protocol": {"provider_calls": 0}, "rows": []}
                from threadline.versions import ThreadlineVersions
                if isinstance(fixture, dict) and "cases" not in fixture:
                    for label, facts in fixture.items():
                        ctx, row = ThreadlineVersions("threadline-versions-v1").apply({"facts": facts}, facts)
                        report["rows"].append({"id": label, "context": ctx, "versions": row})
                else:
                    cases = fixture if isinstance(fixture, list) else fixture.get("cases", [])
                    for case in cases:
                        ctx, row = ThreadlineVersions("threadline-versions-v1").apply(case.get("context", {"facts": case.get("facts", [])}), case.get("ledger", case.get("facts", [])))
                        report["rows"].append({"id": case.get("id"), "context": ctx, "versions": row})
                report["summary"] = {"groups": sum(len(row["versions"].get("slot_groups", [])) for row in report["rows"]),
                    "groups_by_fixture": {row["id"]: len(row["versions"].get("slot_groups", [])) for row in report["rows"]},
                    "status_flipped_ids": {row["id"]: row["versions"].get("status_flipped_ids", []) for row in report["rows"]}}
            else:
                saved = json.loads(args.report.read_text())
                from threadline.versions import ThreadlineVersions
                rows = []
                for row in saved.get("rows", []):
                    context = row.get("semantic_context_rendered")
                    if not context:
                        rows.append({"case": row.get("case"), "skipped": "no_context"})
                        continue
                    try:
                        parsed = json.loads(context)
                    except (TypeError, json.JSONDecodeError):
                        rows.append({"case": row.get("case"), "skipped": "context_not_json"}); continue
                    _, versions = ThreadlineVersions("threadline-versions-v1").apply(parsed, parsed.get("facts", []))
                    rows.append({"case": row.get("case"), "versions": versions})
                report = {"protocol": {"provider_calls": 0, "source_report": str(args.report)}, "summary": {"skipped_no_context": sum(r.get("skipped") == "no_context" for r in rows)}, "rows": rows}
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    elif args.command == "threadline-cue-audit":
        try:
            from threadline.locomo import ThreadlineLoCoMoLoader
            loader = ThreadlineLoCoMoLoader(args.locomo_role_map, args.locomo_image_render, args.locomo_question_date, args.locomo_date_format) if args.benchmark == "locomo" else None
            report = threadline_cue_audit(args.dataset, benchmark=args.benchmark, cases_per_category=args.cases_per_category,
                seed=args.seed, session_cue=args.session_cue, limit=args.limit, ranker=args.session_ranker,
                cues_file=args.cues_file, cue_weight=args.cue_weight, loader=loader)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "provider_calls": 0}, indent=2))
    elif args.command == "threadline-gather-audit":
        try:
            categories = tuple(int(value.strip()) for value in args.locomo_categories.split(",") if value.strip())
            if not categories or any(value not in (1, 2, 3, 4, 5) for value in categories) or len(set(categories)) != len(categories):
                parser.error("--locomo-categories must be a comma-separated subset of 1,2,3,4,5")
            report = run_gather_audit(dataset=args.dataset, memory_cache_dir=args.memory_cache_dir,
                model=args.model, cases_per_category=args.cases_per_category, categories=categories,
                seed=args.seed, ingest_workers=args.ingest_workers, ingest_schedule=args.threadline_ingest_schedule,
                role_map=args.locomo_role_map, image_render=args.locomo_image_render,
                question_date=args.locomo_question_date, date_format=args.locomo_date_format)
        except (OSError, ValueError, ImportError, RuntimeError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "provider_calls": 0}, indent=2))
    elif args.command == "locomo-semantic-holdout":
        categories = tuple(int(value.strip()) for value in args.locomo_categories.split(",") if value.strip())
        if not categories or any(value not in (1, 2, 3, 4, 5) for value in categories) or len(set(categories)) != len(categories):
            parser.error("--locomo-categories must be a comma-separated subset of 1,2,3,4,5")
        if args.ingest_policy not in ("eager", "eager-warm"):
            parser.error("LoCoMo v1 supports --ingest-policy eager only; see SPEC-threadline-v4 §5.4.4")
        if args.model == args.judge_model:
            parser.error("The LoCoMo holdout requires a judge model distinct from --model.")
        if args.output.exists() and not args.resume and not args.estimate_only:
            parser.error(f"Output {args.output} already exists; pass --resume or choose a new path.")
        locomo_schedule = args.threadline_ingest_schedule or (
            "threadline-serial-digest-v1" if args.ingest_workers == 1 else "threadline-parallel-v1"
        )
        if args.ingest_workers < 1:
            parser.error("--ingest-workers must be at least 1.")
        if args.threadline_ingest_fanout == "chunk" and locomo_schedule != "threadline-parallel-v1":
            parser.error("--threadline-ingest-fanout chunk requires --threadline-ingest-schedule threadline-parallel-v1.")
        if args.threadline_extract_cache_mode != "off" and args.threadline_extract_cache is None:
            parser.error("--threadline-extract-cache is required when cache mode is record or reuse.")
        if args.answer_inference != "none" and (args.answer_prompt != "v3b" or args.retrieval != "model"):
            parser.error("threadline-infer-v1 requires --answer-prompt v3b and --retrieval model.")
        if args.entity_gather != "none" and args.retrieval != "model":
            parser.error("threadline-hub-gather-v1 requires --retrieval model.")
        try:
            # The scorer is required only for an actual run; estimates never score.
            if not args.estimate_only:
                ThreadlineLoCoMoScorer(args.f1_stemmer)
            from threadline.locomo import ThreadlineLoCoMoLoader
            loader = ThreadlineLoCoMoLoader(args.locomo_role_map, args.locomo_image_render, args.locomo_question_date, args.locomo_date_format)
            if args.estimate_only:
                items = loader.load(args.dataset)
                semantic_config = SemanticSmokeConfig(retrieval=args.retrieval, ingest_policy="eager", answer_prompt=args.answer_prompt,
                    version_policy=args.version_policy, session_cue=args.session_cue, cue_expansion=args.cue_expansion, cue_weight=args.cue_weight,
                    retrieval_control=args.retrieval_control, catalog_depth=args.catalog_depth, preference_trigger=args.preference_trigger,
                    baseline_question_date=args.baseline_question_date, abstain_detector=args.abstain_detector,
                    answer_inference=args.answer_inference, entity_gather=args.entity_gather,
                    ingest_workers=args.ingest_workers, threadline_ingest_schedule=args.threadline_ingest_schedule,
                    threadline_ingest_fanout=args.threadline_ingest_fanout,
                    threadline_extract_cache=args.threadline_extract_cache,
                    threadline_extract_cache_mode=args.threadline_extract_cache_mode,
                    answer_selector_hints=args.answer_selector_hints, use_prefilter=not args.no_prefilter,
                    use_snippet_fallback=not args.no_snippet_fallback, abstain_retry=not args.no_abstain_retry)
                answer_card = PriceCard(args.model, args.answer_input_per_million, args.answer_output_per_million, args.price_card_date)
                judge_card = PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, args.price_card_date)
                estimate = estimate_locomo(items, cases_per_category=args.cases_per_category, seed=args.seed, categories=categories,
                    role_map=args.locomo_role_map, image_render=args.locomo_image_render, question_date=args.locomo_question_date,
                    date_format=args.locomo_date_format, price_card=answer_card, judge_price_card=judge_card,
                    memory_cache_dir=args.memory_cache_dir, model=args.model,
                    conversations_filter=tuple(v.strip() for v in args.conversations.split(",") if v.strip()),
                    case_ids=tuple(v.strip() for v in args.case_ids.split(",") if v.strip()), semantic_config=semantic_config)
                args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(estimate, indent=2)); print(json.dumps(estimate, indent=2)); return
            load_env_file(args.env_file)
            semantic_config = SemanticSmokeConfig(cases_per_category=args.cases_per_category, seed=args.seed, cap_usd=args.cap_usd,
                retrieval=args.retrieval, ingest_policy="eager", workers=args.workers, ingest_workers=args.ingest_workers, max_inflight=args.max_inflight,
                store_context=args.store_context, abstain_retry=not args.no_abstain_retry, answer_prompt=args.answer_prompt,
                session_ranker=args.session_ranker, preference_trigger=args.preference_trigger, baseline_question_date=args.baseline_question_date,
                abstain_detector=args.abstain_detector, answer_selector_hints=args.answer_selector_hints,
                session_cue=args.session_cue, cue_expansion=args.cue_expansion, cue_weight=args.cue_weight,
                retrieval_control=args.retrieval_control, catalog_depth=args.catalog_depth, version_policy=args.version_policy,
                answer_inference=args.answer_inference, entity_gather=args.entity_gather,
                threadline_ingest_schedule=args.threadline_ingest_schedule,
                threadline_ingest_fanout=args.threadline_ingest_fanout,
                threadline_extract_cache=args.threadline_extract_cache,
                threadline_extract_cache_mode=args.threadline_extract_cache_mode,
                use_prefilter=not args.no_prefilter, use_snippet_fallback=not args.no_snippet_fallback)
            run_config = ThreadlineLoCoMoRunConfig(semantic=semantic_config, cases_per_category=args.cases_per_category,
                seed=args.seed, categories=categories, role_map=args.locomo_role_map, image_render=args.locomo_image_render,
                question_date=args.locomo_question_date, date_format=args.locomo_date_format, f1_stemmer=args.f1_stemmer,
                memory_cache_dir=args.memory_cache_dir, memory_cache=args.memory_cache,
                conversations_filter=tuple(v.strip() for v in args.conversations.split(",") if v.strip()),
                case_ids=tuple(v.strip() for v in args.case_ids.split(",") if v.strip()), total_cap_usd=args.cap_usd, workers=args.workers,
                checkpoint_path=args.output, resume=args.resume, ingest_policy_label=args.ingest_policy,
                report_exclude_ids=read_report_exclude_ids(args.report_exclude_ids) if args.report_exclude_ids else ())
            report = run_locomo_semantic_holdout(OpenAIResponsesProvider(), model=args.model, judge_model=args.judge_model,
                dataset=args.dataset, config=run_config,
                price_card=PriceCard(args.model, args.answer_input_per_million, args.answer_output_per_million, args.price_card_date),
                judge_price_card=PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, args.price_card_date))
        except (ValueError, OSError, ImportError, ProviderRequestError, RuntimeError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "prompt_hash": report["protocol"]["prompt_hash"]}, indent=2))
    elif args.command == "longmemeval-semantic-holdout":
        if args.model == args.judge_model:
            parser.error("The holdout requires a judge model distinct from --model.")
        if args.output.exists() and not args.resume and not args.estimate_only:
            parser.error(f"Output {args.output} already exists; pass --resume to continue its compatible checkpoint or choose a new path.")
        if args.answer_inference != "none" and (args.answer_prompt != "v3b" or args.retrieval != "model"):
            parser.error("threadline-infer-v1 requires --answer-prompt v3b and --retrieval model.")
        if args.entity_gather != "none" and args.retrieval != "model":
            parser.error("threadline-hub-gather-v1 requires --retrieval model.")
        
        expected_cases = args.cases_per_category * 7  # 7 LongMemEval-S categories
        resolved_schedule = args.threadline_ingest_schedule or (
            "threadline-serial-digest-v1" if args.ingest_workers == 1 else "threadline-parallel-v1"
        )
        if args.ingest_workers < 1:
            parser.error("--ingest-workers must be at least 1.")
        if args.threadline_ingest_fanout == "chunk" and resolved_schedule != "threadline-parallel-v1":
            parser.error("--threadline-ingest-fanout chunk requires --threadline-ingest-schedule threadline-parallel-v1.")
        if args.threadline_extract_cache_mode != "off" and args.threadline_extract_cache is None:
            parser.error("--threadline-extract-cache is required when cache mode is record or reuse.")
        
        if args.estimate_only:
            # Dry-run cost estimation
            items = json.loads(args.dataset.read_text())
            from threadline.longmemeval import SmokeConfig, stratified_cases
            cases = stratified_cases(items, SmokeConfig(cases_per_category=args.cases_per_category, seed=args.seed))
            case_id_filter = tuple(value.strip() for value in args.case_ids.split(",") if value.strip())
            if case_id_filter:
                wanted, sampled = set(case_id_filter), {str(item["question_id"]) for item in cases}
                if wanted - sampled:
                    parser.error(f"--case-ids are outside the sampled cases: {', '.join(sorted(wanted - sampled))}")
                cases = [item for item in cases if str(item["question_id"]) in wanted]
            
            # Estimate based on documented formula and prior measurements
            # Prior v2: ~115k ingest input, ~133k ingest output per case
            # v3 compact: target ~115k ingest input, ~16k ingest output per case
            # Selection: ~80k input per case
            # Baseline answer: ~104k input per case
            # Semantic answer: ~12k input per case (estimated)
            # Judge: ~2k input per case * 2 arms
            
            cases_count = len(cases)
            ingest_input = cases_count * 115_000
            ingest_output = cases_count * 16_000  # Target with compact format
            selection_input = cases_count * 80_000
            baseline_answer_input = cases_count * 104_000
            semantic_answer_input = cases_count * 12_000
            judge_input = cases_count * 2_000 * 2
            
            answer_card = PriceCard(args.model, args.answer_input_per_million, args.answer_output_per_million, args.price_card_date)
            judge_card = PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, args.price_card_date)
            
            ingest_cost = (ingest_input * answer_card.input_per_million_usd / 1_000_000) + (ingest_output * answer_card.output_per_million_usd / 1_000_000)
            selection_cost = (selection_input * answer_card.input_per_million_usd / 1_000_000)
            baseline_answer_cost = (baseline_answer_input * answer_card.input_per_million_usd / 1_000_000)
            semantic_answer_cost = (semantic_answer_input * answer_card.input_per_million_usd / 1_000_000)
            judge_cost = (judge_input * judge_card.input_per_million_usd / 1_000_000)
            
            total_cost = ingest_cost + selection_cost + baseline_answer_cost + semantic_answer_cost + judge_cost
            
            # Wall time estimate: ~3.1 min/case serial, linearly faster with workers (accounting for overhead)
            serial_time_minutes = cases_count * 3.1
            parallel_efficiency = 0.85 if args.workers > 1 else 1.0
            estimated_wall_time_minutes = (serial_time_minutes / args.workers) / parallel_efficiency if args.workers > 0 else serial_time_minutes
            
            estimate = {
                "study": f"{expected_cases}-case check" if expected_cases != 70 else "70-case holdout",
                "cases": cases_count,
                "model": args.model,
                "judge_model": args.judge_model,
                "ingest_policy": args.ingest_policy,
                "session_ranker": args.session_ranker,
                "preference_trigger": args.preference_trigger,
                "baseline_question_date": args.baseline_question_date,
                "abstain_detector": args.abstain_detector,
                "answer_selector_hints": args.answer_selector_hints,
                "sampling_seed": args.seed,
                "planned_case_ids_sha256": hashlib.sha256("\n".join(item["question_id"] for item in cases).encode()).hexdigest(),
                "case_ids_filter": list(case_id_filter),
                "session_cue": args.session_cue, "cue_expansion": args.cue_expansion, "cue_weight": args.cue_weight,
                "retrieval_control": args.retrieval_control, "catalog_depth": args.catalog_depth,
                "version_policy": args.version_policy,
                "answer_inference": args.answer_inference,
                "entity_gather": args.entity_gather,
                "ingest_schedule": resolved_schedule,
                "ingest_fanout": args.threadline_ingest_fanout,
                "extract_cache_mode": args.threadline_extract_cache_mode,
                "prompt_hash": __import__("threadline.semantic_eval", fromlist=["_prompt_hash"])._prompt_hash(args.answer_prompt, args.preference_trigger, args.baseline_question_date, args.abstain_detector, args.answer_selector_hints, session_cue=args.session_cue, cue_expansion=args.cue_expansion, cue_weight=args.cue_weight, retrieval_control=args.retrieval_control, catalog_depth=args.catalog_depth, version_policy=args.version_policy, answer_inference=args.answer_inference, entity_gather=args.entity_gather),
                "estimate_note": "Mechanism costs (cue call, verify round 2, adaptive catalog) are not modeled; this is a zero-provider-call estimate.",
                "workers": args.workers,
                "price_cards": {
                    "answer": {"model": args.model, "input_per_million": args.answer_input_per_million, "output_per_million": args.answer_output_per_million},
                    "judge": {"model": args.judge_model, "input_per_million": args.judge_input_per_million, "output_per_million": args.judge_output_per_million}
                },
                "token_estimates": {
                    "ingest_input": ingest_input,
                    "ingest_output": ingest_output,
                    "selection_input": selection_input,
                    "baseline_answer_input": baseline_answer_input,
                    "semantic_answer_input": semantic_answer_input,
                    "judge_input": judge_input
                },
                "cost_breakdown_usd": {
                    "ingest": round(ingest_cost, 4),
                    "selection": round(selection_cost, 4),
                    "baseline_answer": round(baseline_answer_cost, 4),
                    "semantic_answer": round(semantic_answer_cost, 4),
                    "judge": round(judge_cost, 4),
                    "total": round(total_cost, 4)
                },
                "recommended_cap_usd": round(total_cost * 1.5, 2),
                "estimated_wall_time_minutes": round(estimated_wall_time_minutes, 1),
                "estimated_wall_time_hours": round(estimated_wall_time_minutes / 60, 2),
                "formula": "C_chunk = p_in*(T_chunk + T_digest) + p_out*(F_chunk * t_fact); estimates use prior v2 measurements (115k ingest input) and compact format target (16k ingest output); wall time based on 3.1 min/case serial with 85% parallel efficiency"
            }
            print(json.dumps(estimate, indent=2))
            return
        
        load_env_file(args.env_file)
        try:
            report = run_semantic_smoke(
                OpenAIResponsesProvider(max_retries=args.max_retries), model=args.model, judge_model=args.judge_model, dataset=args.dataset,
                config=SemanticSmokeConfig(
                    cases_per_category=args.cases_per_category, cap_usd=args.cap_usd, retrieval=args.retrieval, require_independent_judge=True,
                    ingest_policy=args.ingest_policy, use_prefilter=not args.no_prefilter, use_snippet_fallback=not args.no_snippet_fallback,
                    workers=args.workers, max_retries=args.max_retries, ingest_workers=args.ingest_workers,
                    max_inflight=args.max_inflight,
                    store_context=args.store_context, abstain_retry=not args.no_abstain_retry,
                    answer_prompt=args.answer_prompt, session_ranker=args.session_ranker,
                    preference_trigger=args.preference_trigger, seed=args.seed,
                    baseline_question_date=args.baseline_question_date,
                    abstain_detector=args.abstain_detector,
                    answer_selector_hints=args.answer_selector_hints,
                    session_cue=args.session_cue, cue_expansion=args.cue_expansion, cue_weight=args.cue_weight,
                    retrieval_control=args.retrieval_control, catalog_depth=args.catalog_depth,
                    version_policy=args.version_policy, answer_inference=args.answer_inference,
                    entity_gather=args.entity_gather,
                    threadline_ingest_schedule=args.threadline_ingest_schedule,
                    threadline_ingest_fanout=args.threadline_ingest_fanout,
                    threadline_extract_cache=args.threadline_extract_cache,
                    threadline_extract_cache_mode=args.threadline_extract_cache_mode,
                    case_ids_filter=tuple(value.strip() for value in args.case_ids.split(",") if value.strip()),
                ),
                price_card=PriceCard(args.model, args.answer_input_per_million, args.answer_output_per_million, args.price_card_date),
                judge_price_card=PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, args.price_card_date),
                checkpoint_path=args.output, resume=args.resume,
            )
        except (ValueError, ProviderRequestError, RuntimeError) as exc:
            parser.error(str(exc))
        
        # Mark study type
        if report["protocol"]["cases"] == 70:
            report["protocol"]["study"] = "70-case stratified semantic-memory holdout"
            report["protocol"]["quality_gate"] = "No more than two percentage points below full history; investigate every category regression."
        else:
            report["protocol"]["study"] = f"{report['protocol']['cases']}-case check"
            report["protocol"]["quality_gate"] = "Check run for validation; holdout quality gate applies only to 70-case runs."
        
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "protocol": report["protocol"]}, indent=2))
    elif args.command == "longmemeval-semantic-local":
        if args.cases_per_category < 1:
            parser.error("--cases-per-category must be positive.")
        if args.output.exists() and not args.resume:
            parser.error(f"Output {args.output} already exists; pass --resume or choose a new path.")
        try:
            local_card = PriceCard(args.model, 0.0, 0.0, "local-ollama-no-api-cost")
            report = run_semantic_smoke(
                OllamaProvider(base_url=args.ollama_url), model=args.model,
                judge_model=args.judge_model or args.model, dataset=args.dataset,
                config=SemanticSmokeConfig(cases_per_category=args.cases_per_category, cap_usd=1_000_000_000.0, retrieval=args.retrieval),
                price_card=local_card, judge_price_card=PriceCard(args.judge_model or args.model, 0.0, 0.0, "local-ollama-no-api-cost"),
                checkpoint_path=args.output, resume=args.resume,
            )
        except (ValueError, ProviderRequestError, RuntimeError) as exc:
            parser.error(str(exc))
        report["protocol"]["execution"] = "local-ollama"
        report["protocol"]["cost_disclosure"] = "No hosted API calls or API charges. Ollama evaluation token counts are runtime telemetry, not provider billing evidence."
        report["protocol"]["judge_disclosure"] = "The local judge is model-based; it is not independent when it matches the answer model."
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["cost_disclosure"]}, indent=2))
    elif args.command == "longmemeval-semantic-hybrid":
        if args.cases_per_category < 1:
            parser.error("--cases-per-category must be positive.")
        if args.model == args.judge_model:
            parser.error("The hybrid study requires a judge model distinct from the Ollama model.")
        if args.output.exists() and not args.resume:
            parser.error(f"Output {args.output} already exists; pass --resume or choose a new path.")
        load_env_file(args.env_file)
        try:
            report = run_semantic_smoke(
                OllamaProvider(base_url=args.ollama_url), judge_provider=OpenAIResponsesProvider(),
                model=args.model, judge_model=args.judge_model, dataset=args.dataset,
                config=SemanticSmokeConfig(
                    cases_per_category=args.cases_per_category, cap_usd=args.cap_usd,
                    retrieval=args.retrieval, require_independent_judge=True,
                ),
                price_card=PriceCard(args.model, 0.0, 0.0, "local-ollama-no-api-cost"),
                judge_price_card=PriceCard(args.judge_model, args.judge_input_per_million, args.judge_output_per_million, args.price_card_date),
                checkpoint_path=args.output, resume=args.resume,
                operator_provider_name="ollama", judge_provider_name="openai-responses",
            )
        except (ValueError, ProviderRequestError, RuntimeError) as exc:
            parser.error(str(exc))
        report["protocol"]["execution"] = "hybrid-ollama-operator-openai-judge"
        report["protocol"]["cost_disclosure"] = (
            "Gemma work runs locally through Ollama. reported_cost_usd prices only OpenAI judge usage from the supplied price card; "
            "it excludes local hardware, energy, and operator time."
        )
        report["protocol"]["judge_disclosure"] = "The OpenAI judge is a distinct provider/model from the local operator, but model judging remains an evaluation signal rather than human ground truth."
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({"output": str(args.output), "summary": report["summary"], "disclosure": report["protocol"]["cost_disclosure"]}, indent=2))
    elif args.command in {"demo-eval", "live-eval"}:
        case = EvalCase(
            "demo",
            "Answer ACK.",
            tuple(f"event {i}: " + "x" * 400 for i in range(1, 8)),
            {"working_memory": {"last": "none"}},
            lambda text: text == "ACK",
        )
        if args.command == "demo-eval":
            provider = DemoProvider()
        else:
            try:
                provider = OpenAIResponsesProvider()
            except ValueError as exc:
                parser.error(str(exc))
        model = "demo" if args.command == "demo-eval" else args.model
        try:
            baseline = run_baseline_case(provider, model, case)
            with tempfile.TemporaryDirectory() as directory:
                harness = run_harness_case(ContextMiddleware(Runtime(directory)), provider, model, case)
        except ProviderRequestError as exc:
            parser.error(str(exc))
        disclosure = (
            "Demo provider uses character estimates; use a real provider adapter for measured API usage."
            if args.command == "demo-eval"
            else "Usage values are returned by the OpenAI Responses API. Cost is not calculated without an explicit price card."
        )
        print(json.dumps({"baseline": summary(baseline), "harness": summary(harness), "disclosure": disclosure}, indent=2))


if __name__ == "__main__":
    main()
