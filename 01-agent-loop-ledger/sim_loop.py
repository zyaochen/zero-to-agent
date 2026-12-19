#!/usr/bin/env python3
"""Agent runtime minimal loop simulator: message state machine, cost ledger, and termination guards.

Models multi-turn Agent execution over the shared ModelTier baselines in
common/agent_specs.py. Zero third-party dependencies.

Examples:
    python3 sim_loop.py --scenario all
    python3 sim_loop.py --scenario quadratic --tier frontier
    python3 sim_loop.py --scenario tiers --turns 15
    python3 sim_loop.py --scenario termination --tier frontier
    python3 sim_loop.py --scenario cache_ttl --tier frontier --turns 20
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, ModelTier, effective_prefix_hit_ratio


class LoopState(str, Enum):
    """Finite states of the Agent runtime execution loop."""

    INIT = "INIT"
    MODEL_THINK = "MODEL_THINK"
    TOOL_DISPATCH = "TOOL_DISPATCH"
    OBSERVE = "OBSERVE"
    COMPLETED = "COMPLETED"
    HALTED_BUDGET = "HALTED_BUDGET"
    HALTED_STEPS = "HALTED_STEPS"
    HALTED_LOOP_DETECTED = "HALTED_LOOP_DETECTED"
    HALTED_TIMEOUT = "HALTED_TIMEOUT"
    HALTED_CONTEXT = "HALTED_CONTEXT"


@dataclass(frozen=True)
class LoopWorkload:
    """Per-turn token and tool latency profile of an Agent session."""

    sys_tokens: int = 2_400
    tool_schema_tokens: int = 3_600
    user_tokens: int = 600
    output_tokens_per_turn: int = 420
    tool_obs_tokens_per_turn: int = 1_800
    tool_latency_ms: float = 650.0

    @property
    def initial_input_tokens(self) -> int:
        return self.sys_tokens + self.tool_schema_tokens + self.user_tokens

    @property
    def delta_per_turn(self) -> int:
        return self.output_tokens_per_turn + self.tool_obs_tokens_per_turn


@dataclass(frozen=True)
class TurnRecord:
    """Accounting record for one model turn plus optional tool execution."""

    turn_idx: int
    input_tokens: int
    cached_tokens: int
    uncached_tokens: int
    output_tokens: int
    tool_obs_tokens: int
    model_latency_ms: float
    tool_latency_ms: float
    turn_cost_usd: float
    tool_signature: str | None


@dataclass(frozen=True)
class LoopSummary:
    """End-to-end accounting summary of an Agent loop execution."""

    tier_name: str
    cache_mode: str
    turns_executed: int
    final_state: LoopState
    cumulative_input_tokens: int
    cumulative_cached_tokens: int
    cumulative_output_tokens: int
    peak_context_tokens: int
    prefix_hit_ratio: float
    total_cost_usd: float
    model_latency_s: float
    tool_latency_s: float
    total_latency_s: float
    records: tuple[TurnRecord, ...]


def closed_form_cumulative_input(
    initial_input: int,
    delta_per_turn: int,
    turns: int,
) -> int:
    """Exact quadratic sum of cumulative input tokens across N append-only turns."""
    if turns <= 0:
        return 0
    return turns * initial_input + delta_per_turn * turns * (turns - 1) // 2


def simulate_fixed_turns(
    tier: ModelTier,
    turns: int,
    workload: LoopWorkload = LoopWorkload(),
    *,
    cache_mode: str = "warm",
    evict_every_n_turns: int = 0,
) -> LoopSummary:
    """Simulate a fixed N-turn append-only Agent loop under a caching regime.

    cache_mode:
        - "cold": zero prefix cache hits (e.g., mutated system prompt header).
        - "warm": append-only KV prefix hits; turn 1 cold, turn t>=2 caches I_{t-1} + O_{t-1}.
        - "ttl_miss": like warm, but KV cache expires every `evict_every_n_turns` turns.
    """
    if turns <= 0:
        raise ValueError("turns must be >= 1")
    if cache_mode not in {"cold", "warm", "ttl_miss"}:
        raise ValueError(f"unsupported cache_mode: {cache_mode!r}")

    records: list[TurnRecord] = []
    ctx = workload.initial_input_tokens
    prev_cached_prefix = 0
    cum_in = 0
    cum_cached = 0
    cum_out = 0
    total_cost = 0.0
    total_model_ms = 0.0
    total_tool_ms = 0.0
    peak_ctx = ctx

    for t in range(1, turns + 1):
        is_last = t == turns
        if cache_mode == "cold":
            cached = 0
        elif cache_mode == "warm":
            cached = prev_cached_prefix if t > 1 else 0
        else:
            if t == 1 or (evict_every_n_turns > 0 and (t - 1) % evict_every_n_turns == 0):
                cached = 0
            else:
                cached = prev_cached_prefix

        cached = min(cached, ctx)
        uncached = ctx - cached
        out_tok = workload.output_tokens_per_turn
        obs_tok = 0 if is_last else workload.tool_obs_tokens_per_turn
        t_lat = 0.0 if is_last else workload.tool_latency_ms

        m_lat = tier.turn_latency_ms(ctx, cached, out_tok)
        cost = tier.turn_cost_usd(ctx, cached, out_tok)

        records.append(
            TurnRecord(
                turn_idx=t,
                input_tokens=ctx,
                cached_tokens=cached,
                uncached_tokens=uncached,
                output_tokens=out_tok,
                tool_obs_tokens=obs_tok,
                model_latency_ms=m_lat,
                tool_latency_ms=t_lat,
                turn_cost_usd=cost,
                tool_signature=None if is_last else f"tool_step_{t}",
            )
        )

        cum_in += ctx
        cum_cached += cached
        cum_out += out_tok
        total_cost += cost
        total_model_ms += m_lat
        total_tool_ms += t_lat
        peak_ctx = max(peak_ctx, ctx + out_tok)

        # After turn t, the KV cache holds I_t + O_t; tool observation R_t arrives next turn.
        prev_cached_prefix = ctx + out_tok
        ctx = ctx + out_tok + obs_tok

    return LoopSummary(
        tier_name=tier.name,
        cache_mode=cache_mode,
        turns_executed=turns,
        final_state=LoopState.COMPLETED,
        cumulative_input_tokens=cum_in,
        cumulative_cached_tokens=cum_cached,
        cumulative_output_tokens=cum_out,
        peak_context_tokens=peak_ctx,
        prefix_hit_ratio=effective_prefix_hit_ratio(cum_cached, cum_in),
        total_cost_usd=total_cost,
        model_latency_s=total_model_ms / 1000.0,
        tool_latency_s=total_tool_ms / 1000.0,
        total_latency_s=(total_model_ms + total_tool_ms) / 1000.0,
        records=tuple(records),
    )


@dataclass(frozen=True)
class ScriptedStep:
    """One scripted model/tool step for deterministic state machine testing."""

    output_tokens: int
    tool_signature: str | None  # None means model emits final text and stops.
    tool_obs_tokens: int = 0
    tool_latency_ms: float = 0.0


@dataclass(frozen=True)
class TerminationPolicy:
    """Hard runtime bounds protecting the Agent loop from runaway cost or hangs."""

    max_steps: int = 20
    max_budget_usd: float = 0.50
    max_wall_s: float = 90.0
    max_consecutive_same_tool: int = 3
    context_reserve_tokens: int = 4_096


def run_state_machine(
    tier: ModelTier,
    script: list[ScriptedStep],
    policy: TerminationPolicy,
    workload: LoopWorkload = LoopWorkload(),
    *,
    warm_cache: bool = True,
) -> LoopSummary:
    """Execute the explicit Agent message state machine with multi-dimensional halt checks."""
    state = LoopState.INIT
    ctx = workload.initial_input_tokens
    prev_cached_prefix = 0
    records: list[TurnRecord] = []

    cum_in = 0
    cum_cached = 0
    cum_out = 0
    total_cost = 0.0
    total_model_ms = 0.0
    total_tool_ms = 0.0
    peak_ctx = ctx

    last_sig: str | None = None
    repeat_count = 0

    for idx, step in enumerate(script, 1):
        # Guard 1: max step limit checked before entering MODEL_THINK.
        if idx > policy.max_steps:
            state = LoopState.HALTED_STEPS
            break

        # Guard 2: context window headroom check.
        if ctx + step.output_tokens + policy.context_reserve_tokens > tier.context_limit:
            state = LoopState.HALTED_CONTEXT
            break

        state = LoopState.MODEL_THINK
        cached = min(prev_cached_prefix, ctx) if (warm_cache and idx > 1) else 0
        m_lat = tier.turn_latency_ms(ctx, cached, step.output_tokens)
        cost = tier.turn_cost_usd(ctx, cached, step.output_tokens)

        cum_in += ctx
        cum_cached += cached
        cum_out += step.output_tokens
        total_cost += cost
        total_model_ms += m_lat
        peak_ctx = max(peak_ctx, ctx + step.output_tokens)

        # Check wall-clock and budget after model inference before dispatching side-effect tool.
        if total_cost >= policy.max_budget_usd:
            records.append(
                TurnRecord(
                    turn_idx=idx,
                    input_tokens=ctx,
                    cached_tokens=cached,
                    uncached_tokens=ctx - cached,
                    output_tokens=step.output_tokens,
                    tool_obs_tokens=0,
                    model_latency_ms=m_lat,
                    tool_latency_ms=0.0,
                    turn_cost_usd=cost,
                    tool_signature=step.tool_signature,
                )
            )
            state = LoopState.HALTED_BUDGET
            break

        if (total_model_ms + total_tool_ms) / 1000.0 >= policy.max_wall_s:
            records.append(
                TurnRecord(
                    turn_idx=idx,
                    input_tokens=ctx,
                    cached_tokens=cached,
                    uncached_tokens=ctx - cached,
                    output_tokens=step.output_tokens,
                    tool_obs_tokens=0,
                    model_latency_ms=m_lat,
                    tool_latency_ms=0.0,
                    turn_cost_usd=cost,
                    tool_signature=step.tool_signature,
                )
            )
            state = LoopState.HALTED_TIMEOUT
            break

        # Final answer path: no tool call requested.
        if step.tool_signature is None:
            records.append(
                TurnRecord(
                    turn_idx=idx,
                    input_tokens=ctx,
                    cached_tokens=cached,
                    uncached_tokens=ctx - cached,
                    output_tokens=step.output_tokens,
                    tool_obs_tokens=0,
                    model_latency_ms=m_lat,
                    tool_latency_ms=0.0,
                    turn_cost_usd=cost,
                    tool_signature=None,
                )
            )
            state = LoopState.COMPLETED
            break

        # Guard 3: repetitive tool-call oscillation detector.
        if step.tool_signature == last_sig:
            repeat_count += 1
        else:
            last_sig = step.tool_signature
            repeat_count = 1

        if repeat_count >= policy.max_consecutive_same_tool:
            records.append(
                TurnRecord(
                    turn_idx=idx,
                    input_tokens=ctx,
                    cached_tokens=cached,
                    uncached_tokens=ctx - cached,
                    output_tokens=step.output_tokens,
                    tool_obs_tokens=0,
                    model_latency_ms=m_lat,
                    tool_latency_ms=0.0,
                    turn_cost_usd=cost,
                    tool_signature=step.tool_signature,
                )
            )
            state = LoopState.HALTED_LOOP_DETECTED
            break

        # TOOL_DISPATCH -> OBSERVE transition.
        state = LoopState.TOOL_DISPATCH
        total_tool_ms += step.tool_latency_ms
        records.append(
            TurnRecord(
                turn_idx=idx,
                input_tokens=ctx,
                cached_tokens=cached,
                uncached_tokens=ctx - cached,
                output_tokens=step.output_tokens,
                tool_obs_tokens=step.tool_obs_tokens,
                model_latency_ms=m_lat,
                tool_latency_ms=step.tool_latency_ms,
                turn_cost_usd=cost,
                tool_signature=step.tool_signature,
            )
        )

        if (total_model_ms + total_tool_ms) / 1000.0 >= policy.max_wall_s:
            state = LoopState.HALTED_TIMEOUT
            break

        state = LoopState.OBSERVE
        prev_cached_prefix = ctx + step.output_tokens
        ctx = ctx + step.output_tokens + step.tool_obs_tokens
    else:
        if state not in {LoopState.COMPLETED}:
            state = LoopState.HALTED_STEPS

    return LoopSummary(
        tier_name=tier.name,
        cache_mode="warm" if warm_cache else "cold",
        turns_executed=len(records),
        final_state=state,
        cumulative_input_tokens=cum_in,
        cumulative_cached_tokens=cum_cached,
        cumulative_output_tokens=cum_out,
        peak_context_tokens=peak_ctx,
        prefix_hit_ratio=effective_prefix_hit_ratio(cum_cached, cum_in),
        total_cost_usd=total_cost,
        model_latency_s=total_model_ms / 1000.0,
        tool_latency_s=total_tool_ms / 1000.0,
        total_latency_s=(total_model_ms + total_tool_ms) / 1000.0,
        records=tuple(records),
    )


def scenario_quadratic(tier_key: str) -> None:
    """Scenario 1: Quadratic input growth across N turns (cold vs warm prefix cache)."""
    tier = MODEL_TIERS[tier_key]
    workload = LoopWorkload()
    print(f"=== Scenario 1: Quadratic Context Growth & Prefix Cache Savings ({tier.name}) ===")
    print(
        f"Baseline: I_1={workload.initial_input_tokens:,} tok, "
        f"O={workload.output_tokens_per_turn:,} tok/turn, "
        f"R={workload.tool_obs_tokens_per_turn:,} tok/turn, "
        f"tool_lat={workload.tool_latency_ms:.0f} ms"
    )
    print(
        f"{'Turns':>5} {'PeakCtx':>9} {'CumInput':>11} {'HitRate':>8} "
        f"{'ColdUSD':>9} {'WarmUSD':>9} {'Save%':>7} {'ColdLat':>8} {'WarmLat':>8}"
    )
    for n in (1, 3, 5, 10, 20, 30, 40):
        cold = simulate_fixed_turns(tier, n, workload, cache_mode="cold")
        warm = simulate_fixed_turns(tier, n, workload, cache_mode="warm")
        save_pct = (1.0 - warm.total_cost_usd / cold.total_cost_usd) * 100.0
        print(
            f"{n:>5d} {warm.peak_context_tokens:>9,d} {warm.cumulative_input_tokens:>11,d} "
            f"{warm.prefix_hit_ratio * 100:>7.1f}% "
            f"${cold.total_cost_usd:>8.4f} ${warm.total_cost_usd:>8.4f} {save_pct:>6.1f}% "
            f"{cold.total_latency_s:>7.1f}s {warm.total_latency_s:>7.1f}s"
        )
    print()


def scenario_tiers(turns: int) -> None:
    """Scenario 2: Cross-tier cost and latency breakdown for a standard multi-turn task."""
    workload = LoopWorkload()
    print(f"=== Scenario 2: Model Tier Cost & Latency Breakdown ({turns}-Turn Task) ===")
    print(
        f"{'Tier':<20} {'ColdUSD':>9} {'WarmUSD':>9} {'USD/Turn':>9} "
        f"{'ModelLat':>9} {'ToolLat':>8} {'TotalLat':>9} {'Tool%':>7}"
    )
    for key in ("frontier", "balanced", "fast", "self-hosted-moe"):
        tier = MODEL_TIERS[key]
        cold = simulate_fixed_turns(tier, turns, workload, cache_mode="cold")
        warm = simulate_fixed_turns(tier, turns, workload, cache_mode="warm")
        tool_pct = (warm.tool_latency_s / warm.total_latency_s) * 100.0
        print(
            f"{tier.name:<20} ${cold.total_cost_usd:>8.4f} ${warm.total_cost_usd:>8.4f} "
            f"${warm.total_cost_usd / turns:>8.4f} {warm.model_latency_s:>8.2f}s "
            f"{warm.tool_latency_s:>7.2f}s {warm.total_latency_s:>8.2f}s {tool_pct:>6.1f}%"
        )
    print()


def scenario_termination(tier_key: str) -> None:
    """Scenario 3: Deterministic state machine termination guards vs unguarded runaway."""
    tier = MODEL_TIERS[tier_key]
    workload = LoopWorkload()
    policy = TerminationPolicy(
        max_steps=20,
        max_budget_usd=0.50,
        max_wall_s=180.0,
        max_consecutive_same_tool=3,
    )
    unguarded = TerminationPolicy(
        max_steps=40,
        max_budget_usd=100.0,
        max_wall_s=3600.0,
        max_consecutive_same_tool=100,
    )

    cases: list[tuple[str, list[ScriptedStep]]] = [
        (
            "Normal-8-Turn",
            [ScriptedStep(420, f"read_file_{i}", 1_800, 650.0) for i in range(1, 8)]
            + [ScriptedStep(520, None, 0, 0.0)],
        ),
        (
            "Repeat-Tool-Loop",
            [ScriptedStep(420, "grep_error_log", 1_800, 650.0) for _ in range(40)],
        ),
        (
            "Large-Log-Budget",
            [ScriptedStep(650, f"dump_trace_{i}", 14_000, 900.0) for i in range(1, 30)],
        ),
        (
            "Slow-Tool-Timeout",
            [ScriptedStep(420, f"ci_test_{i}", 1_500, 35_000.0) for i in range(1, 25)],
        ),
        (
            "Step-Cap-Drift",
            [ScriptedStep(320, f"explore_dir_{i}", 900, 350.0) for i in range(1, 41)],
        ),
    ]

    print(f"=== Scenario 3: State Machine Termination Guards ({tier.name}) ===")
    print(
        f"{'Case':<18} {'FinalState':<22} {'Turns':>5} {'GuardUSD':>9} "
        f"{'UnguardUSD':>11} {'AvoidUSD':>9} {'WallLat':>8}"
    )
    for name, script in cases:
        guarded = run_state_machine(tier, script, policy, workload, warm_cache=True)
        raw = run_state_machine(tier, script, unguarded, workload, warm_cache=True)
        avoid = max(0.0, raw.total_cost_usd - guarded.total_cost_usd)
        print(
            f"{name:<18} {guarded.final_state.value:<22} {guarded.turns_executed:>5d} "
            f"${guarded.total_cost_usd:>8.4f} ${raw.total_cost_usd:>10.4f} "
            f"${avoid:>8.4f} {guarded.total_latency_s:>7.1f}s"
        )
    print()


def scenario_cache_ttl(tier_key: str, turns: int) -> None:
    """Scenario 4: Impact of KV prefix cache eviction frequency on cost and latency."""
    tier = MODEL_TIERS[tier_key]
    workload = LoopWorkload()
    print(f"=== Scenario 4: Prefix Cache Eviction / TTL Penalty ({tier.name}, {turns} Turns) ===")
    print(
        f"{'EvictionPolicy':<20} {'HitRate':>8} {'UncachedTok':>12} "
        f"{'TotalUSD':>9} {'VsWarm':>8} {'ModelLat':>9}"
    )
    baseline = simulate_fixed_turns(tier, turns, workload, cache_mode="warm")
    configs = [
        ("Never (Warm)", "warm", 0),
        ("Every 10 turns", "ttl_miss", 10),
        ("Every 5 turns", "ttl_miss", 5),
        ("Every 2 turns", "ttl_miss", 2),
        ("Every turn (Cold)", "cold", 1),
    ]
    for label, mode, period in configs:
        res = simulate_fixed_turns(
            tier,
            turns,
            workload,
            cache_mode=mode,
            evict_every_n_turns=period,
        )
        uncached = res.cumulative_input_tokens - res.cumulative_cached_tokens
        ratio = res.total_cost_usd / baseline.total_cost_usd
        print(
            f"{label:<20} {res.prefix_hit_ratio * 100:>7.1f}% {uncached:>12,d} "
            f"${res.total_cost_usd:>8.4f} {ratio:>7.2f}x {res.model_latency_s:>8.2f}s"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent runtime minimal loop cost & state simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "quadratic", "tiers", "termination", "cache_ttl"),
        default="all",
        help="Simulation scenario to run.",
    )
    parser.add_argument(
        "--tier",
        choices=tuple(MODEL_TIERS.keys()),
        default="frontier",
        help="Model tier from common/agent_specs.py.",
    )
    parser.add_argument("--turns", type=int, default=15, help="Turn count for tiers/cache_ttl.")
    args = parser.parse_args(argv)

    if args.scenario in ("all", "quadratic"):
        scenario_quadratic(args.tier)
    if args.scenario in ("all", "tiers"):
        scenario_tiers(args.turns)
    if args.scenario in ("all", "termination"):
        scenario_termination(args.tier)
    if args.scenario in ("all", "cache_ttl"):
        scenario_cache_ttl(args.tier, 20 if args.scenario == "all" else args.turns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
