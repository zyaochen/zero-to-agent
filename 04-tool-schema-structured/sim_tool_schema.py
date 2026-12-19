#!/usr/bin/env python3
"""Tool schema tax, constrained decoding overhead, and validation retry amplification simulator.

Models static JSON Schema token bloat, grammar/FSM/bitmask per-token overhead across
vocabularies, truncated geometric retry amplification, and structured error repair loops.
Zero third-party dependencies.

Examples:
    python3 sim_tool_schema.py --scenario all
    python3 sim_tool_schema.py --scenario schema_tax --tier frontier
    python3 sim_tool_schema.py --scenario grammar_overhead --tier balanced
    python3 sim_tool_schema.py --scenario retry_amp --tier frontier --calls 12
    python3 sim_tool_schema.py --scenario repair_strategies --tier frontier --calls 15
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, ModelTier

# Tokens per tool schema definition under three verbosity styles.
SCHEMA_TOKENS_PER_TOOL: dict[str, int] = {
    "lean": 110,
    "standard": 240,
    "verbose": 520,
}


def estimate_tool_selection_accuracy(num_tools: int, style: str = "standard") -> float:
    """Empirical decay curve of top-1 tool selection accuracy as registered tool count grows.

    More tools increase distractor overlap; overly verbose schemas slightly dilute signal.
    """
    if num_tools <= 0:
        return 1.0
    base_decay = 0.0032 if style == "lean" else (0.0038 if style == "standard" else 0.0048)
    acc = 0.992 * math.exp(-base_decay * max(0, num_tools - 5))
    return max(0.50, min(0.995, acc))


@dataclass(frozen=True)
class SchemaTaxResult:
    """Token, cold TTFT, and 20-turn cost overhead of registering M tool schemas."""

    num_tools: int
    style: str
    schema_tokens: int
    window_pct: float
    cold_ttft_ms: float
    warm_20t_schema_usd: float
    cold_20t_schema_usd: float
    est_accuracy: float


def compute_schema_tax(
    tier: ModelTier,
    num_tools: int,
    style: str = "standard",
    turns: int = 20,
) -> SchemaTaxResult:
    """Compute exact token, TTFT, and multi-turn billing tax of M registered tools."""
    if style not in SCHEMA_TOKENS_PER_TOOL:
        raise ValueError(f"unsupported schema style: {style!r}")
    tok = num_tools * SCHEMA_TOKENS_PER_TOOL[style]
    window_pct = (tok / tier.context_limit) * 100.0
    cold_ttft = tier.ttft_base_ms + (tok / tier.prefill_tok_per_s) * 1000.0
    # Warm: turn 1 cold input, turns 2..turns cached input.
    warm_usd = (tok / 1_000_000.0) * (
        tier.input_usd_per_m + max(0, turns - 1) * tier.cached_input_usd_per_m
    )
    cold_usd = (tok / 1_000_000.0) * (turns * tier.input_usd_per_m)
    return SchemaTaxResult(
        num_tools=num_tools,
        style=style,
        schema_tokens=tok,
        window_pct=window_pct,
        cold_ttft_ms=cold_ttft,
        warm_20t_schema_usd=warm_usd,
        cold_20t_schema_usd=cold_usd,
        est_accuracy=estimate_tool_selection_accuracy(num_tools, style),
    )


@dataclass(frozen=True)
class GrammarEngineSpec:
    """Compilation and per-token bitmask overhead for one structured decoding engine."""

    name: str
    compile_base_ms: float  # Cold grammar compilation latency for flat schema
    mask_ms_per_token: float  # CPU/GPU bitmask application latency per decode step
    syntax_error_rate: float  # Residual JSON/grammar syntax error rate
    schema_error_rate: float  # Residual structural/type mismatch error rate


GRAMMAR_ENGINES: dict[str, GrammarEngineSpec] = {
    "unconstrained": GrammarEngineSpec(
        name="Unconstrained-Prompt",
        compile_base_ms=0.0,
        mask_ms_per_token=0.0,
        syntax_error_rate=0.045,
        schema_error_rate=0.085,
    ),
    "naive_regex_scan": GrammarEngineSpec(
        name="Naive-Vocab-Regex",
        compile_base_ms=8.0,
        mask_ms_per_token=14.50,
        syntax_error_rate=0.0,
        schema_error_rate=0.0,
    ),
    "precompiled_fsm": GrammarEngineSpec(
        name="Precompiled-FSM",
        compile_base_ms=260.0,
        mask_ms_per_token=0.38,
        syntax_error_rate=0.0,
        schema_error_rate=0.0,
    ),
    "pushdown_bitmask": GrammarEngineSpec(
        name="Pushdown-Bitmask",
        compile_base_ms=28.0,
        mask_ms_per_token=0.05,
        syntax_error_rate=0.0,
        schema_error_rate=0.0,
    ),
}

COMPLEXITY_MULTIPLIERS: dict[str, float] = {
    "flat_params": 1.0,
    "nested_json_3lvl": 2.4,
    "recursive_ast": 5.5,
}


@dataclass(frozen=True)
class GrammarOverheadResult:
    """Latency and throughput impact of constrained decoding on one schema complexity."""

    engine_name: str
    complexity: str
    cold_compile_ms: float
    cached_compile_ms: float
    base_tpot_ms: float
    eff_tpot_ms: float
    throughput_drop_pct: float
    syntax_pass_rate: float


def compute_grammar_overhead(
    tier: ModelTier,
    engine_key: str,
    complexity: str = "nested_json_3lvl",
) -> GrammarOverheadResult:
    """Compute effective TPOT and decode throughput degradation for a grammar engine."""
    if engine_key not in GRAMMAR_ENGINES:
        raise ValueError(f"unsupported engine: {engine_key!r}")
    if complexity not in COMPLEXITY_MULTIPLIERS:
        raise ValueError(f"unsupported complexity: {complexity!r}")
    eng = GRAMMAR_ENGINES[engine_key]
    mult = COMPLEXITY_MULTIPLIERS[complexity]
    cold_compile = eng.compile_base_ms * mult
    cached_compile = 0.0 if eng.compile_base_ms == 0.0 else min(1.5, cold_compile * 0.005)
    base_tpot = 1000.0 / tier.decode_tok_per_s
    # Bitmask lookup scales weakly with grammar stack depth on nested/recursive schemas.
    mask_overhead = eng.mask_ms_per_token * (1.0 + 0.15 * (mult - 1.0))
    eff_tpot = base_tpot + mask_overhead
    base_tps = tier.decode_tok_per_s
    eff_tps = 1000.0 / eff_tpot
    drop_pct = (1.0 - eff_tps / base_tps) * 100.0
    return GrammarOverheadResult(
        engine_name=eng.name,
        complexity=complexity,
        cold_compile_ms=cold_compile,
        cached_compile_ms=cached_compile,
        base_tpot_ms=base_tpot,
        eff_tpot_ms=eff_tpot,
        throughput_drop_pct=drop_pct,
        syntax_pass_rate=1.0 - eng.syntax_error_rate,
    )


def expected_attempts_per_call(fail_prob: float, max_retries: int) -> float:
    """Truncated geometric expectation E[A] for up to (1 + max_retries) attempts."""
    if not (0.0 <= fail_prob <= 1.0):
        raise ValueError("fail_prob must be in [0.0, 1.0]")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    max_attempts = max_retries + 1
    if fail_prob == 0.0:
        return 1.0
    if fail_prob == 1.0:
        return float(max_attempts)
    return (1.0 - fail_prob**max_attempts) / (1.0 - fail_prob)


def expected_workflow_success(fail_prob: float, max_retries: int, num_calls: int) -> float:
    """Probability that all K sequential tool calls succeed within max_retries each."""
    per_call_success = 1.0 - (fail_prob ** (max_retries + 1))
    return per_call_success**num_calls


@dataclass(frozen=True)
class RetryWorkflowResult:
    """Compound cost, turn, latency, and completion impact of tool validation retries."""

    label: str
    fail_prob: float
    expected_attempts_per_call: float
    expected_total_turns: float
    task_success_rate: float
    total_cost_usd: float
    cost_amp_factor: float
    total_latency_s: float


def simulate_retry_workflow(
    tier: ModelTier,
    num_calls: int,
    fail_prob: float,
    *,
    max_retries: int = 3,
    retry_fail_decay: float = 1.0,
    base_prefix_tokens: int = 10_000,
    output_tokens: int = 320,
    success_obs_tokens: int = 1_600,
    error_obs_tokens: int = 480,
    mask_ms_per_tok: float = 0.0,
    warm_cache: bool = True,
    label: str = "",
) -> RetryWorkflowResult:
    """Deterministic expected-value simulation of K sequential tool calls with retry bloat.

    Attempt 1 of every call always executes at weight 1.0 (paying full cold prefill on call 1);
    expected retries (E[A] - 1) execute afterwards, appending `output_tokens + error_obs_tokens`
    to the message history for all remaining calls.
    """
    p_still_failing = 1.0
    exp_attempts = 0.0
    for attempt in range(max_retries + 1):
        exp_attempts += p_still_failing
        p_cur = fail_prob * (retry_fail_decay**attempt)
        p_still_failing *= p_cur
    per_call_succ = 1.0 - p_still_failing
    task_succ = per_call_succ**num_calls

    exp_retries_per_call = max(0.0, exp_attempts - 1.0)
    total_turns = num_calls * exp_attempts

    ctx = float(base_prefix_tokens)
    prev_cached = 0.0
    total_cost = 0.0
    total_lat_ms = 0.0
    extra_decode_ms = output_tokens * mask_ms_per_tok

    for call_idx in range(1, num_calls + 1):
        # Attempt 1 always executes with full weight 1.0 (cold prefill on call 1).
        cached = 0.0 if (not warm_cache or call_idx == 1) else min(prev_cached, ctx)
        ctx_i = round(ctx)
        cached_i = round(cached)
        total_cost += tier.turn_cost_usd(ctx_i, cached_i, output_tokens)
        total_lat_ms += tier.turn_latency_ms(ctx_i, cached_i, output_tokens) + extra_decode_ms
        prev_cached = ctx + output_tokens

        # Expected retries after attempt 1 fails: each appends failed call + validation error.
        rem_retries = exp_retries_per_call
        while rem_retries > 1e-9:
            weight = min(1.0, rem_retries)
            ctx += weight * (output_tokens + error_obs_tokens)
            r_cached = 0.0 if not warm_cache else min(prev_cached, ctx)
            r_ctx_i = round(ctx)
            r_cached_i = round(r_cached)
            c = tier.turn_cost_usd(r_ctx_i, r_cached_i, output_tokens)
            lat = tier.turn_latency_ms(r_ctx_i, r_cached_i, output_tokens) + extra_decode_ms
            total_cost += weight * c
            total_lat_ms += weight * lat
            prev_cached = ctx + weight * output_tokens
            rem_retries -= weight

        # Successful tool execution latency and observation appended to history.
        total_lat_ms += 400.0
        ctx += output_tokens + success_obs_tokens

    return RetryWorkflowResult(
        label=label or f"p_f={fail_prob:.2f}",
        fail_prob=fail_prob,
        expected_attempts_per_call=exp_attempts,
        expected_total_turns=total_turns,
        task_success_rate=task_succ,
        total_cost_usd=total_cost,
        cost_amp_factor=1.0,
        total_latency_s=total_lat_ms / 1000.0,
    )


def scenario_schema_tax(tier_key: str) -> None:
    """Scenario 1: Static tool schema token tax, cold TTFT, and accuracy decay."""
    tier = MODEL_TIERS[tier_key]
    print(f"=== Scenario 1: Tool Schema Token Tax & Cold TTFT ({tier.name}, 20 Turns) ===")
    print(
        f"{'Tools':>5} {'Style':<9} {'Tokens':>8} {'Win%':>6} "
        f"{'ColdTTFT':>9} {'Warm20t':>9} {'Cold20t':>9} {'EstAcc':>7}"
    )
    for style in ("lean", "standard", "verbose"):
        for m in (5, 15, 30, 60, 120):
            if style != "standard" and m not in (15, 60):
                continue
            r = compute_schema_tax(tier, m, style=style, turns=20)
            print(
                f"{r.num_tools:>5d} {r.style:<9} {r.schema_tokens:>8,d} {r.window_pct:>5.1f}% "
                f"{r.cold_ttft_ms:>8.0f}ms ${r.warm_20t_schema_usd:>8.4f} "
                f"${r.cold_20t_schema_usd:>8.4f} {r.est_accuracy * 100:>6.1f}%"
            )
    print()


def scenario_grammar_overhead(tier_key: str) -> None:
    """Scenario 2: Constrained decoding compilation and per-token bitmask overhead."""
    tier = MODEL_TIERS[tier_key]
    print(f"=== Scenario 2: Constrained Decoding Overhead ({tier.name}, Base={tier.decode_tok_per_s:.0f} tok/s) ===")
    print(
        f"{'Engine':<22} {'Complexity':<17} {'ColdComp':>9} {'CacheComp':>10} "
        f"{'BaseTPOT':>9} {'EffTPOT':>8} {'Drop%':>7} {'SynPass':>8}"
    )
    for comp in ("flat_params", "nested_json_3lvl", "recursive_ast"):
        for eng_key in ("unconstrained", "naive_regex_scan", "precompiled_fsm", "pushdown_bitmask"):
            if comp != "nested_json_3lvl" and eng_key == "unconstrained":
                continue
            r = compute_grammar_overhead(tier, eng_key, comp)
            print(
                f"{r.engine_name:<22} {r.complexity:<17} {r.cold_compile_ms:>8.1f}ms "
                f"{r.cached_compile_ms:>9.2f}ms {r.base_tpot_ms:>8.2f}ms "
                f"{r.eff_tpot_ms:>7.2f}ms {r.throughput_drop_pct:>6.1f}% {r.syntax_pass_rate * 100:>7.1f}%"
            )
    print()


def scenario_retry_amp(tier_key: str, calls: int) -> None:
    """Scenario 3: Compound cost and reliability impact of tool validation failure rate."""
    tier = MODEL_TIERS[tier_key]
    print(f"=== Scenario 3: Tool Validation Retry Amplification ({tier.name}, {calls} Calls, max_retries=3) ===")
    print(
        f"{'FailRate':>8} {'E[Att]':>7} {'TotTurns':>9} {'TaskSucc':>9} "
        f"{'TotalUSD':>9} {'CostAmp':>8} {'Latency':>8}"
    )
    base = simulate_retry_workflow(tier, calls, 0.0, max_retries=3)
    for pf in (0.00, 0.05, 0.10, 0.20, 0.30, 0.40):
        r = simulate_retry_workflow(tier, calls, pf, max_retries=3)
        amp = r.total_cost_usd / base.total_cost_usd
        print(
            f"{pf * 100:>7.0f}% {r.expected_attempts_per_call:>7.2f} "
            f"{r.expected_total_turns:>9.2f} {r.task_success_rate * 100:>8.1f}% "
            f"${r.total_cost_usd:>8.4f} {amp:>7.2f}x {r.total_latency_s:>7.1f}s"
        )
    print()


def scenario_repair_strategies(tier_key: str, calls: int) -> None:
    """Scenario 4: Four end-to-end validation and error-feedback architectures."""
    tier = MODEL_TIERS[tier_key]
    # Assume semantic/business validation error rate p_sem = 0.06 on complex tool workflows.
    p_sem = 0.06
    un_eng = GRAMMAR_ENGINES["unconstrained"]
    p_un = 1.0 - (1.0 - un_eng.syntax_error_rate) * (1.0 - un_eng.schema_error_rate) * (1.0 - p_sem)

    configs = [
        ("Unconstrained+RawErr", p_un, 0.90, 650, 0.0),
        ("Unconstrained+FieldErr", p_un, 0.35, 220, 0.0),
        ("FSM+RawErr", p_sem, 0.85, 650, 0.45),
        ("Bitmask+FieldErr", p_sem, 0.30, 180, 0.06),
    ]
    print(f"=== Scenario 4: End-to-End Validation & Repair Architectures ({tier.name}, {calls} Calls) ===")
    print(
        f"{'Architecture':<24} {'InitFail':>9} {'E[Att]':>7} {'TaskSucc':>9} "
        f"{'TotalUSD':>9} {'VsWorst':>8} {'Latency':>8}"
    )
    results = [
        simulate_retry_workflow(
            tier,
            calls,
            pf,
            max_retries=3,
            retry_fail_decay=decay,
            error_obs_tokens=err_tok,
            mask_ms_per_tok=mask_ms,
            label=name,
        )
        for name, pf, decay, err_tok, mask_ms in configs
    ]
    worst_cost = results[0].total_cost_usd
    for r in results:
        save_pct = (1.0 - r.total_cost_usd / worst_cost) * 100.0
        print(
            f"{r.label:<24} {r.fail_prob * 100:>8.1f}% {r.expected_attempts_per_call:>7.2f} "
            f"{r.task_success_rate * 100:>8.1f}% ${r.total_cost_usd:>8.4f} "
            f"{-save_pct:>7.1f}% {r.total_latency_s:>7.1f}s"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tool schema & constrained decoding simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "schema_tax", "grammar_overhead", "retry_amp", "repair_strategies"),
        default="all",
        help="Simulation scenario to run.",
    )
    parser.add_argument(
        "--tier",
        choices=tuple(MODEL_TIERS.keys()),
        default="frontier",
        help="Model tier from common/agent_specs.py.",
    )
    parser.add_argument("--calls", type=int, default=12, help="Logical tool calls in retry scenarios.")
    args = parser.parse_args(argv)

    if args.scenario in ("all", "schema_tax"):
        scenario_schema_tax(args.tier)
    if args.scenario in ("all", "grammar_overhead"):
        scenario_grammar_overhead("balanced" if args.scenario == "all" else args.tier)
    if args.scenario in ("all", "retry_amp"):
        scenario_retry_amp(args.tier, args.calls)
    if args.scenario in ("all", "repair_strategies"):
        scenario_repair_strategies(args.tier, 15 if args.scenario == "all" else args.calls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
