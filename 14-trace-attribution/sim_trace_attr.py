#!/usr/bin/env python3
"""Structured Trace attribution, 4-layer root-cause isolation, critical-path & sampling simulator.

Covers:
  1. taxonomy: 4-layer root-cause attribution (Retrieval, Tool, Prompt/Context, Model) across 500 failed traces.
  2. counterfactual: Bottom-up counterfactual replay ablation quantifying pass-rate gain & cost per layer.
  3. latency_cost: Span-tree critical-path latency and dollar breakdown across 4 Agent workload patterns.
  4. sampling: Production trace storage economics & P0 defect capture across 3 sampling policies.

Pure Python 3.10+ standard library. References common/agent_specs.py for model cost/latency baselines.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS


@dataclass(frozen=True)
class TraceSpanRecord:
    trace_id: str
    true_layer: str
    retrieval_recall: float
    retrieval_stale: bool
    tool_error_code: str
    prompt_truncated: bool
    instruction_conflict: bool
    model_hallucination: bool


@dataclass(frozen=True)
class TaxonomyRow:
    layer: str
    true_count: int
    true_share_pct: float
    auto_precision_pct: float
    auto_recall_pct: float
    naive_blamed_model_pct: float


@dataclass(frozen=True)
class CounterfactualRow:
    stage: str
    model_tier: str
    pass_rate_pct: float
    delta_pass_pct: float
    cost_per_task_usd: float
    cost_per_success_usd: float


@dataclass(frozen=True)
class CriticalPathRow:
    workload: str
    turns: int
    total_latency_ms: float
    llm_pct: float
    retrieval_pct: float
    tool_io_pct: float
    queue_serial_pct: float
    cost_usd: float


@dataclass(frozen=True)
class SamplingRow:
    policy: str
    daily_traces_kept: int
    monthly_storage_gb: float
    monthly_cost_usd: float
    p0_capture_pct: float
    pii_redacted: bool


def attribute_trace_layer(rec: TraceSpanRecord) -> str:
    """Deterministic bottom-up 4-layer root-cause classifier (Retrieval -> Tool -> Prompt -> Model)."""
    if rec.retrieval_recall < 0.50 or rec.retrieval_stale:
        return "Retrieval"
    if rec.tool_error_code != "OK":
        return "Tool"
    if rec.prompt_truncated or rec.instruction_conflict:
        return "Prompt/Context"
    return "Model"


def simulate_four_layer_taxonomy(
    n_traces: int = 500,
    seed: int = 1401,
) -> list[TaxonomyRow]:
    """Generate 500 failed Agent traces and compare structured attribution vs naive log guessing."""
    rng = random.Random(seed)
    layers = ["Retrieval", "Tool", "Prompt/Context", "Model"]
    # Realistic production failure distribution: 31% Retrieval, 27% Tool, 20% Prompt/Context, 22% Model
    weights = [0.31, 0.27, 0.20, 0.22]

    records: list[TraceSpanRecord] = []
    for i in range(n_traces):
        u = rng.random()
        cum = 0.0
        true_layer = layers[-1]
        for layer, w in zip(layers, weights):
            cum += w
            if u <= cum:
                true_layer = layer
                break

        # Build Span telemetry signals with realistic small observation noise (~3-4%)
        ret_recall = 0.85
        ret_stale = False
        tool_err = "OK"
        truncated = False
        conflict = False
        halluc = False

        if true_layer == "Retrieval":
            if rng.random() < 0.96:
                ret_recall = rng.uniform(0.10, 0.45)
                ret_stale = rng.random() < 0.35
            else:
                # Edge case where recall looks borderline (0.52) so rule misses it
                ret_recall = 0.52
                halluc = True
        elif true_layer == "Tool":
            if rng.random() < 0.97:
                tool_err = rng.choice(["TIMEOUT", "SCHEMA_422", "RATE_429", "EMPTY_PAYLOAD"])
            else:
                # Silent semantic tool failure with HTTP 200
                tool_err = "OK"
                halluc = True
        elif true_layer == "Prompt/Context":
            if rng.random() < 0.94:
                truncated = rng.random() < 0.55
                conflict = not truncated or rng.random() < 0.30
            else:
                halluc = True
        else:
            halluc = True
            # Small chance of incidental noisy retrieval/truncation on a true model error
            if rng.random() < 0.04:
                truncated = True

        records.append(
            TraceSpanRecord(
                trace_id=f"tr-{i:04d}",
                true_layer=true_layer,
                retrieval_recall=ret_recall,
                retrieval_stale=ret_stale,
                tool_error_code=tool_err,
                prompt_truncated=truncated,
                instruction_conflict=conflict,
                model_hallucination=halluc,
            )
        )

    # Naive debugging without structured Span assertions frequently blames the LLM directly
    naive_blame_prob = {
        "Retrieval": 0.68,
        "Tool": 0.42,
        "Prompt/Context": 0.74,
        "Model": 0.92,
    }

    rows: list[TaxonomyRow] = []
    preds = [attribute_trace_layer(r) for r in records]
    for layer in layers:
        tp = sum(1 for r, p in zip(records, preds) if r.true_layer == layer and p == layer)
        fp = sum(1 for r, p in zip(records, preds) if r.true_layer != layer and p == layer)
        fn = sum(1 for r, p in zip(records, preds) if r.true_layer == layer and p != layer)
        true_cnt = tp + fn
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
        rec = (tp / true_cnt * 100.0) if true_cnt else 0.0
        rows.append(
            TaxonomyRow(
                layer=layer,
                true_count=true_cnt,
                true_share_pct=round(true_cnt / n_traces * 100.0, 1),
                auto_precision_pct=round(prec, 1),
                auto_recall_pct=round(rec, 1),
                naive_blamed_model_pct=round(naive_blame_prob[layer] * 100.0, 1),
            )
        )
    return rows


def simulate_counterfactual_replay(
    n_cases: int = 200,
    seed: int = 1402,
) -> list[CounterfactualRow]:
    """Bottom-up counterfactual replay ablation across Retrieval, Tool, Prompt, and Model tiers."""
    rng = random.Random(seed)

    # Each case has independent failure modes at the 4 layers; fixing a lower layer unblocks upper ones.
    cases: list[tuple[bool, bool, bool, bool, bool]] = []
    for _ in range(n_cases):
        ret_bad = rng.random() < 0.28
        tool_bad = rng.random() < 0.24
        prompt_bad = rng.random() < 0.19
        model_bal_bad = rng.random() < 0.16
        model_fro_bad = model_bal_bad and (rng.random() < 0.35)
        cases.append((ret_bad, tool_bad, prompt_bad, model_bal_bad, model_fro_bad))

    # Multi-turn average token consumption per task (4 turns, balanced vs frontier)
    def _task_cost(tier_key: str, retry_factor: float) -> float:
        tier = MODEL_TIERS[tier_key]
        turns = 4.0 * retry_factor
        # Average turn: 16,000 total input (11,500 cached), 550 output
        per_turn = tier.turn_cost_usd(16_000, 11_500, 550)
        return per_turn * turns

    stages = [
        ("0. Baseline (All Unfixed)", "balanced", False, False, False, 1.35),
        ("1. +Fix Retrieval (Recall@K)", "balanced", True, False, False, 1.25),
        ("2. +Fix Tool Schema & Retry", "balanced", True, True, False, 1.05),
        ("3. +Fix Prompt & 4-Zone Cut", "balanced", True, True, True, 0.92),
        ("4. +Upgrade Model to Frontier", "frontier", True, True, True, 0.90),
        ("X. Blind Model Upgrade Only", "frontier", False, False, False, 1.32),
    ]

    rows: list[CounterfactualRow] = []
    prev_pass = None
    baseline_pass = 0.0
    for label, tier_key, fix_ret, fix_tool, fix_prompt, retry_fac in stages:
        passed = 0
        for ret_bad, tool_bad, prompt_bad, bal_bad, fro_bad in cases:
            if (ret_bad and not fix_ret) or (tool_bad and not fix_tool) or (prompt_bad and not fix_prompt):
                continue
            mod_bad = fro_bad if tier_key == "frontier" else bal_bad
            if not mod_bad:
                passed += 1
        pass_pct = passed / n_cases * 100.0
        if prev_pass is None:
            baseline_pass = pass_pct
            delta = 0.0
        elif label.startswith("X."):
            delta = pass_pct - baseline_pass
        else:
            delta = pass_pct - prev_pass
        if not label.startswith("X."):
            prev_pass = pass_pct

        cost_task = _task_cost(tier_key, retry_fac)
        cost_succ = cost_task / (pass_pct / 100.0) if pass_pct > 0 else 0.0
        rows.append(
            CounterfactualRow(
                stage=label,
                model_tier=MODEL_TIERS[tier_key].name,
                pass_rate_pct=round(pass_pct, 1),
                delta_pass_pct=round(delta, 1),
                cost_per_task_usd=round(cost_task, 4),
                cost_per_success_usd=round(cost_succ, 4),
            )
        )
    return rows


def simulate_critical_path_breakdown() -> list[CriticalPathRow]:
    """Decompose end-to-end latency and USD cost across 4 Agent workload Span trees."""
    balanced = MODEL_TIERS["balanced"]
    frontier = MODEL_TIERS["frontier"]

    workloads = [
        # (name, tier, turns, in_tok, cached_tok, out_tok, ret_ms, tool_ms, queue_ms)
        ("Single-Turn QA", balanced, 1, 6_000, 4_500, 320, 180.0, 0.0, 45.0),
        ("Multi-Hop RAG Report", balanced, 4, 18_000, 13_000, 480, 3_600.0, 1_900.0, 520.0),
        ("Code Fix + Test Loop", frontier, 6, 28_000, 22_000, 520, 920.0, 36_000.0, 1_650.0),
        ("Serial Multi-Tool Ops", balanced, 5, 14_000, 10_000, 360, 840.0, 24_000.0, 3_400.0),
    ]

    rows: list[CriticalPathRow] = []
    for name, tier, turns, in_tok, cached_tok, out_tok, ret_ms, tool_ms, queue_ms in workloads:
        llm_ms = turns * tier.turn_latency_ms(in_tok, cached_tok, out_tok)
        total_ms = llm_ms + ret_ms + tool_ms + queue_ms
        cost = turns * tier.turn_cost_usd(in_tok, cached_tok, out_tok)
        rows.append(
            CriticalPathRow(
                workload=name,
                turns=turns,
                total_latency_ms=round(total_ms, 1),
                llm_pct=round(llm_ms / total_ms * 100.0, 1),
                retrieval_pct=round(ret_ms / total_ms * 100.0, 1),
                tool_io_pct=round(tool_ms / total_ms * 100.0, 1),
                queue_serial_pct=round(queue_ms / total_ms * 100.0, 1),
                cost_usd=round(cost, 4),
            )
        )
    return rows


def simulate_trace_sampling_economics(
    daily_sessions: int = 1_000_000,
    raw_kb_per_session: float = 84.0,
    storage_usd_per_gb_month: float = 0.45,
) -> list[SamplingRow]:
    """Compare monthly storage cost and P0 defect capture across 3 trace sampling policies."""
    # Error/slow/expensive tail accounts for 4.5% of daily sessions; P0 defects are inside that tail.
    # Compacted payload with PII redaction + blob dedup shrinks average trace from 84 KB to 28 KB.
    days = 30
    raw_gb_per_session = raw_kb_per_session / (1024.0 * 1024.0)
    compact_gb_per_session = 28.0 / (1024.0 * 1024.0)

    policies = [
        # (name, keep_ratio, gb_per_session, p0_capture, pii_redacted)
        ("100% Full Raw Dump", 1.00, raw_gb_per_session, 100.0, False),
        ("5% Random Head Sampling", 0.05, raw_gb_per_session, 5.0, False),
        ("100% Tail + 2% Stratified", 0.064, compact_gb_per_session, 100.0, True),
    ]

    rows: list[SamplingRow] = []
    for name, ratio, gb_sess, p0_cap, redacted in policies:
        kept = int(daily_sessions * ratio)
        monthly_gb = kept * days * gb_sess
        # Include ingestion + index cost multiplier (~1.8x raw object storage)
        monthly_usd = monthly_gb * storage_usd_per_gb_month * 1.8
        rows.append(
            SamplingRow(
                policy=name,
                daily_traces_kept=kept,
                monthly_storage_gb=round(monthly_gb, 1),
                monthly_cost_usd=round(monthly_usd, 1),
                p0_capture_pct=p0_cap,
                pii_redacted=redacted,
            )
        )
    return rows


def _print_taxonomy() -> None:
    print("=== Scenario 1: Four-Layer Root-Cause Attribution (500 Failed Traces) ===")
    print(
        f"{'Layer':<18} {'Count':>6} {'Share%':>8} {'AutoPrec%':>10} "
        f"{'AutoRec%':>9} {'NaiveBlameLLM%':>15}"
    )
    for r in simulate_four_layer_taxonomy():
        print(
            f"{r.layer:<18} {r.true_count:>6d} {r.true_share_pct:>7.1f}% "
            f"{r.auto_precision_pct:>9.1f}% {r.auto_recall_pct:>8.1f}% "
            f"{r.naive_blamed_model_pct:>14.1f}%"
        )
    print()


def _print_counterfactual() -> None:
    print("=== Scenario 2: Bottom-Up Counterfactual Replay Ablation (200 Cases) ===")
    print(
        f"{'Stage':<32} {'Model':<20} {'Pass%':>7} {'Delta':>7} "
        f"{'$/Task':>9} {'$/Success':>10}"
    )
    for r in simulate_counterfactual_replay():
        print(
            f"{r.stage:<32} {r.model_tier:<20} {r.pass_rate_pct:>6.1f}% "
            f"{r.delta_pass_pct:>+6.1f}% {r.cost_per_task_usd:>9.4f} "
            f"{r.cost_per_success_usd:>10.4f}"
        )
    print()


def _print_latency_cost() -> None:
    print("=== Scenario 3: Span-Tree Critical Path Latency & Cost Breakdown ===")
    print(
        f"{'Workload':<24} {'Turns':>5} {'Total(ms)':>10} {'LLM%':>7} "
        f"{'Ret%':>7} {'Tool%':>7} {'Queue%':>7} {'Cost($)':>9}"
    )
    for r in simulate_critical_path_breakdown():
        print(
            f"{r.workload:<24} {r.turns:>5d} {r.total_latency_ms:>10.1f} "
            f"{r.llm_pct:>6.1f}% {r.retrieval_pct:>6.1f}% {r.tool_io_pct:>6.1f}% "
            f"{r.queue_serial_pct:>6.1f}% {r.cost_usd:>9.4f}"
        )
    print()


def _print_sampling() -> None:
    print("=== Scenario 4: Production Trace Sampling & Storage Economics (1M Sessions/Day) ===")
    print(
        f"{'Policy':<28} {'Kept/Day':>10} {'GB/Month':>10} "
        f"{'USD/Month':>10} {'P0Cap%':>8} {'PII':>6}"
    )
    for r in simulate_trace_sampling_economics():
        pii = "Yes" if r.pii_redacted else "No"
        print(
            f"{r.policy:<28} {r.daily_traces_kept:>10,d} {r.monthly_storage_gb:>10.1f} "
            f"{r.monthly_cost_usd:>10.1f} {r.p0_capture_pct:>7.1f}% {pii:>6}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-14 Trace attribution simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "taxonomy", "counterfactual", "latency_cost", "sampling"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "taxonomy"):
        _print_taxonomy()
    if args.scenario in ("all", "counterfactual"):
        _print_counterfactual()
    if args.scenario in ("all", "latency_cost"):
        _print_latency_cost()
    if args.scenario in ("all", "sampling"):
        _print_sampling()
    return 0


if __name__ == "__main__":
    sys.exit(main())
