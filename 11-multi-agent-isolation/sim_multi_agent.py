"""Deterministic simulator for AGT-11: Multi-Agent Orchestration and Context Isolation.

Pure Python 3.10+ standard library; shares model pricing and latency baselines
from common/agent_specs.py.

Usage:
    python3 sim_multi_agent.py --scenario all
    python3 sim_multi_agent.py --scenario isolation
    python3 sim_multi_agent.py --scenario coord_tax
    python3 sim_multi_agent.py --scenario attenuation
    python3 sim_multi_agent.py --scenario topology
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


@dataclass(frozen=True)
class IsolationMetrics:
    architecture: str
    total_input_k: float
    peak_context_k: float
    total_cost_usd: float
    wall_time_s: float
    speedup_vs_single: float
    cost_saving_pct: float


@dataclass(frozen=True)
class CoordTaxMetrics:
    fanout_k: int
    parallel_wall_s: float
    coord_tax_usd: float
    total_cost_usd: float
    effective_speedup: float
    conflict_rework_pct: float


@dataclass(frozen=True)
class AttenuationMetrics:
    handoff_format: str
    hops: int
    fidelity_pct: float
    first_pass_rate_pct: float
    rework_multiplier: float
    handoff_tokens: int


@dataclass(frozen=True)
class TopologyMetrics:
    topology: str
    total_turns: int
    peak_context_k: float
    wall_time_s: float
    total_cost_usd: float
    pass_rate_pct: float


def _run_module_exploration(
    tier: ModelTier,
    base_prompt_tok: int,
    module_read_tok: int,
    turns_per_module: int,
    output_tok: int,
    tool_s: float,
    start_context_tok: int,
    prefix_warm: bool,
    cached_log: list[int] | None = None,
) -> tuple[int, int, float, float]:
    """Simulate exploring one module. Return (sum_input_tok, end_context_tok, cost_usd, wall_s).

    When ``prefix_warm`` is True, the prefix already cached before this module is
    ``start_context_tok`` (the entire accumulated append-only context for a single
    agent, or ``worker_sys == start_context_tok`` for a warm sibling worker), capped
    by ``tier.context_limit`` so cache reuse never exceeds the context window.
    """
    ctx = start_context_tok
    sum_input = 0
    cost = 0.0
    wall = 0.0
    per_turn_read = module_read_tok // turns_per_module
    for step in range(turns_per_module):
        prev_ctx = ctx
        ctx += per_turn_read
        sum_input += ctx
        if step == 0 and not prefix_warm:
            cached = 0
        else:
            # Append-only conversation preserves the full prior context in KV prefix cache
            # (or shared worker_sys for warm sibling workers where prev_ctx == base_prompt_tok).
            cached = min(prev_ctx, tier.context_limit)
        if cached_log is not None:
            cached_log.append(cached)
        cost += tier.turn_cost_usd(ctx, cached, output_tok)
        wall += tier.turn_latency_ms(ctx, cached, output_tok) / 1000.0 + tool_s
        ctx += output_tok
    return sum_input, ctx, cost, wall


def trace_single_agent_cached_tokens(
    modules: int = 8,
    module_read_tok: int = 14_000,
    turns_per_module: int = 3,
) -> list[int]:
    """Return per-turn cached_tokens across all module turns for flat single-agent exploration."""
    frontier = MODEL_TIERS["frontier"]
    base_sys = 5_000
    tool_s = 1.20
    out_tok = 420
    ctx = base_sys
    cached_log: list[int] = []
    for idx in range(modules):
        _, ctx, _, _ = _run_module_exploration(
            frontier,
            base_sys,
            module_read_tok,
            turns_per_module,
            out_tok,
            tool_s,
            ctx,
            prefix_warm=(idx > 0),
            cached_log=cached_log,
        )
    return cached_log


def simulate_context_isolation(
    architecture: str,
    modules: int = 8,
    module_read_tok: int = 14_000,
    turns_per_module: int = 3,
    summary_tok: int = 600,
) -> IsolationMetrics:
    """Compare flat single-agent vs homogeneous and tiered fan-out sub-agent isolation."""
    frontier = MODEL_TIERS["frontier"]
    balanced = MODEL_TIERS["balanced"]
    fast = MODEL_TIERS["fast"]
    base_sys = 5_000
    tool_s = 1.20
    out_tok = 420

    # Baseline single-agent reference computed first for ratio fields.
    def _single() -> tuple[float, float, float, float]:
        ctx = base_sys
        sum_in = 0
        cost = 0.0
        wall = 0.0
        for idx in range(modules):
            s_in, ctx, c, w = _run_module_exploration(
                frontier,
                base_sys,
                module_read_tok,
                turns_per_module,
                out_tok,
                tool_s,
                ctx,
                prefix_warm=(idx > 0),
            )
            sum_in += s_in
            cost += c
            wall += w
        # 2 final synthesis turns on full bloated context.
        for _ in range(2):
            sum_in += ctx
            cost += frontier.turn_cost_usd(ctx, ctx - 800, 900)
            wall += frontier.turn_latency_ms(ctx, ctx - 800, 900) / 1000.0
            ctx += 900
        return sum_in / 1000.0, ctx / 1000.0, cost, wall

    single_in_k, single_peak_k, single_cost, single_wall = _single()
    if architecture == "single_agent_flat":
        return IsolationMetrics(
            architecture=architecture,
            total_input_k=round(single_in_k, 1),
            peak_context_k=round(single_peak_k, 1),
            total_cost_usd=round(single_cost, 4),
            wall_time_s=round(single_wall, 2),
            speedup_vs_single=1.0,
            cost_saving_pct=0.0,
        )

    worker_map = {
        "multi_homogeneous": frontier,
        "multi_balanced_worker": balanced,
        "multi_fast_worker": fast,
    }
    if architecture not in worker_map:
        raise ValueError(f"unknown isolation architecture: {architecture}")
    worker_tier = worker_map[architecture]

    # Orchestrator dispatches 1 planning turn + 8 parallel workers + 2 synthesis turns.
    plan_in = base_sys + 1_200
    plan_cost = frontier.turn_cost_usd(plan_in, 0, 500)
    plan_wall = frontier.turn_latency_ms(plan_in, 0, 500) / 1000.0

    # All 8 workers run concurrently; each has isolated context starting at base_sys (3,000 tok worker prompt).
    worker_sys = 3_000
    sum_in = plan_in
    worker_cost_sum = 0.0
    max_worker_wall = 0.0
    peak_ctx = plan_in
    # Mild straggler dispersion across 8 parallel workers (1.00x to 1.24x).
    for idx in range(modules):
        # Worker 0 warms the shared worker system prefix; workers 1..7 hit worker_sys cache.
        s_in, w_ctx, w_cost, w_wall = _run_module_exploration(
            worker_tier,
            worker_sys,
            module_read_tok,
            turns_per_module,
            out_tok,
            tool_s,
            worker_sys,
            prefix_warm=(idx > 0),
        )
        straggler = 1.0 + 0.035 * idx
        sum_in += s_in
        worker_cost_sum += w_cost
        max_worker_wall = max(max_worker_wall, w_wall * straggler)
        peak_ctx = max(peak_ctx, w_ctx)

    # Orchestrator receives only compact 600-token structured summaries from each worker.
    synth_ctx = plan_in + 500 + modules * summary_tok
    synth_cost = 0.0
    synth_wall = 0.0
    for step in range(2):
        cached = plan_in if step == 0 else synth_ctx - 900
        sum_in += synth_ctx
        synth_cost += frontier.turn_cost_usd(synth_ctx, cached, 900)
        synth_wall += frontier.turn_latency_ms(synth_ctx, cached, 900) / 1000.0
        synth_ctx += 900
    peak_ctx = max(peak_ctx, synth_ctx)

    total_cost = plan_cost + worker_cost_sum + synth_cost
    total_wall = plan_wall + max_worker_wall + synth_wall + 0.6  # dispatch & merge overhead
    return IsolationMetrics(
        architecture=architecture,
        total_input_k=round(sum_in / 1000.0, 1),
        peak_context_k=round(peak_ctx / 1000.0, 1),
        total_cost_usd=round(total_cost, 4),
        wall_time_s=round(total_wall, 2),
        speedup_vs_single=round(single_wall / total_wall, 2),
        cost_saving_pct=round((1.0 - total_cost / single_cost) * 100.0, 1),
    )


def run_isolation_scenario() -> list[IsolationMetrics]:
    """Compare single-agent flat context against three multi-agent isolation tiers."""
    return [
        simulate_context_isolation(arch)
        for arch in (
            "single_agent_flat",
            "multi_homogeneous",
            "multi_balanced_worker",
            "multi_fast_worker",
        )
    ]


def simulate_coordination_tax(
    fanout_k: int,
    total_work_s: float = 160.0,
    serial_fraction: float = 0.18,
    base_work_cost_usd: float = 0.42,
) -> CoordTaxMetrics:
    """Compute Amdahl speedup, straggler tail, duplicate prefix tax, and pairwise merge conflict."""
    if fanout_k <= 0:
        raise ValueError("fanout_k must be positive")

    serial_s = total_work_s * serial_fraction
    parallel_chunk_s = total_work_s * (1.0 - serial_fraction) / fanout_k
    # Straggler tail factor grows logarithmically with worker count K: 1 + 0.18 * ln(K).
    straggler_mult = 1.0 + 0.18 * math.log(fanout_k)
    # Pairwise conflict/merge reconciliation grows quadratically: O(K*(K-1)/2).
    conflict_pairs = fanout_k * (fanout_k - 1) / 2.0
    conflict_rework_frac = min(0.65, 0.0045 * conflict_pairs)
    # K=1 performs no fan-out, so skip the dispatch/merge reconciliation step.
    merge_wall_s = 0.0 if fanout_k == 1 else (1.8 * fanout_k + 22.0 * conflict_rework_frac)

    total_wall_s = serial_s + parallel_chunk_s * straggler_mult + merge_wall_s

    # Cost tax: per-worker prompt framing ($0.018 * K) + conflict rework cost.
    dispatch_prefix_tax = 0.018 * (fanout_k - 1)
    conflict_cost_tax = base_work_cost_usd * conflict_rework_frac
    coord_tax = dispatch_prefix_tax + conflict_cost_tax
    total_cost = base_work_cost_usd + coord_tax
    speedup = total_work_s / total_wall_s

    return CoordTaxMetrics(
        fanout_k=fanout_k,
        parallel_wall_s=round(total_wall_s, 2),
        coord_tax_usd=round(coord_tax, 4),
        total_cost_usd=round(total_cost, 4),
        effective_speedup=round(speedup, 2),
        conflict_rework_pct=round(conflict_rework_frac * 100.0, 1),
    )


def run_coord_tax_scenario() -> list[CoordTaxMetrics]:
    """Sweep fan-out degree K from 1 to 16 to locate coordination tax inflection point."""
    return [simulate_coordination_tax(k) for k in (1, 2, 4, 6, 8, 12, 16)]


def simulate_information_attenuation(handoff_format: str, hops: int) -> AttenuationMetrics:
    """Model detail loss across multi-hop agent handoffs for three serialization formats."""
    if hops <= 0:
        raise ValueError("hops must be positive")
    profiles = {
        # (per_hop_retention, handoff_tokens_per_hop)
        "free_text_summary": (0.78, 950),
        "structured_schema": (0.94, 580),
        "artifact_ref_pointer": (0.975, 220),
    }
    if handoff_format not in profiles:
        raise ValueError(f"unknown handoff format: {handoff_format}")
    retention, tok_per_hop = profiles[handoff_format]
    fidelity = retention**hops
    # First-pass task success drops nonlinearly once critical constraints fall below 75%.
    first_pass = max(0.15, min(0.98, 0.96 * (fidelity**1.35)))
    rework_mult = 1.0 / first_pass

    return AttenuationMetrics(
        handoff_format=handoff_format,
        hops=hops,
        fidelity_pct=round(fidelity * 100.0, 1),
        first_pass_rate_pct=round(first_pass * 100.0, 1),
        rework_multiplier=round(rework_mult, 2),
        handoff_tokens=tok_per_hop * hops,
    )


def run_attenuation_scenario() -> list[AttenuationMetrics]:
    """Sweep 1 to 4 orchestration hops across three handoff protocols."""
    rows: list[AttenuationMetrics] = []
    for fmt in ("free_text_summary", "structured_schema", "artifact_ref_pointer"):
        for hops in (1, 2, 3, 4):
            rows.append(simulate_information_attenuation(fmt, hops))
    return rows


def simulate_topology(topology: str) -> TopologyMetrics:
    """Compare four orchestration topologies on a 6-subtask incident triage & patch workflow."""
    # Fixed deterministic engineering profiles derived from common/agent_specs.py tiers.
    frontier = MODEL_TIERS["frontier"]
    balanced = MODEL_TIERS["balanced"]
    fast = MODEL_TIERS["fast"]

    if topology == "single_supervisor_only":
        # One frontier agent executes all 6 subtasks serially (18 turns total).
        ctx = 6_000
        cost = 0.0
        wall = 0.0
        for t in range(18):
            ctx += 3_600
            cached = max(0, ctx - 3_600) if t > 0 else 0
            cost += frontier.turn_cost_usd(ctx, cached, 480)
            wall += frontier.turn_latency_ms(ctx, cached, 480) / 1000.0 + 1.4
            ctx += 480
        return TopologyMetrics(
            topology=topology,
            total_turns=18,
            peak_context_k=round(ctx / 1000.0, 1),
            wall_time_s=round(wall, 1),
            total_cost_usd=round(cost, 4),
            pass_rate_pct=84.0,
        )

    if topology == "supervisor_fanout":
        # 1 frontier supervisor (3 turns) + 6 parallel fast workers (3 turns each, artifact pointers).
        sup_cost = frontier.turn_cost_usd(7_200, 0, 500) + frontier.turn_cost_usd(11_500, 7_200, 850) + frontier.turn_cost_usd(12_350, 11_500, 750)
        sup_wall = (
            frontier.turn_latency_ms(7_200, 0, 500)
            + frontier.turn_latency_ms(11_500, 7_200, 850)
            + frontier.turn_latency_ms(12_350, 11_500, 750)
        ) / 1000.0
        w_cost_sum = 0.0
        w_wall_max = 0.0
        for idx in range(6):
            ctx = 3_000
            w_wall = 0.0
            for step in range(3):
                ctx += 3_600
                cached = 3_000 if (step == 0 and idx > 0) else (max(0, ctx - 3_600) if step > 0 else 0)
                w_cost_sum += fast.turn_cost_usd(ctx, cached, 380)
                w_wall += fast.turn_latency_ms(ctx, cached, 380) / 1000.0 + 1.4
                ctx += 380
            w_wall_max = max(w_wall_max, w_wall * (1.0 + 0.04 * idx))
        return TopologyMetrics(
            topology=topology,
            total_turns=21,
            peak_context_k=14.9,
            wall_time_s=round(sup_wall + w_wall_max + 0.8, 1),
            total_cost_usd=round(sup_cost + w_cost_sum, 4),
            pass_rate_pct=93.5,
        )

    if topology == "staged_pipeline":
        # 4 sequential balanced stages (triage -> locate -> patch -> verify), 4 turns each = 16 turns.
        cost = 0.0
        wall = 0.0
        peak_k = 0.0
        for stage in range(4):
            ctx = 4_500 + stage * 1_200
            for step in range(4):
                ctx += 3_000
                cached = max(0, ctx - 3_000) if step > 0 else 0
                cost += balanced.turn_cost_usd(ctx, cached, 450)
                wall += balanced.turn_latency_ms(ctx, cached, 450) / 1000.0 + 1.3
                ctx += 450
            peak_k = max(peak_k, ctx / 1000.0)
        return TopologyMetrics(
            topology=topology,
            total_turns=16,
            peak_context_k=round(peak_k, 1),
            wall_time_s=round(wall, 1),
            total_cost_usd=round(cost, 4),
            pass_rate_pct=89.0,
        )

    if topology == "peer_debate_mesh":
        # 3 frontier peers debate across 4 rounds + 6 subtask turns = 24 turns; heavy cross-reading tax.
        cost = 0.0
        wall = 0.0
        ctx = 8_000
        for rnd in range(4):
            # Each round all 3 peers read shared transcript and respond in parallel.
            round_wall = 0.0
            for peer in range(3):
                p_ctx = ctx + rnd * 5_400
                cached = max(0, p_ctx - 5_400) if rnd > 0 else 0
                cost += frontier.turn_cost_usd(p_ctx, cached, 650)
                w = frontier.turn_latency_ms(p_ctx, cached, 650) / 1000.0 + 1.2
                round_wall = max(round_wall, w * (1.0 + 0.06 * peer))
            wall += round_wall
        # Plus 6 tool execution turns on frontier.
        for t in range(6):
            t_ctx = 28_000 + t * 2_400
            cost += frontier.turn_cost_usd(t_ctx, t_ctx - 2_400, 480)
            wall += frontier.turn_latency_ms(t_ctx, t_ctx - 2_400, 480) / 1000.0 + 1.4
        return TopologyMetrics(
            topology=topology,
            total_turns=18,
            peak_context_k=40.0,
            wall_time_s=round(wall, 1),
            total_cost_usd=round(cost, 4),
            pass_rate_pct=86.5,
        )

    raise ValueError(f"unknown topology: {topology}")


def run_topology_scenario() -> list[TopologyMetrics]:
    """Evaluate four multi-agent orchestration topologies."""
    return [
        simulate_topology(t)
        for t in (
            "single_supervisor_only",
            "supervisor_fanout",
            "staged_pipeline",
            "peer_debate_mesh",
        )
    ]


def _print_isolation(rows: list[IsolationMetrics]) -> None:
    print("\n=== Scenario 1: Single-Agent vs Sub-Context Isolation (isolation) ===")
    print(
        f"{'Architecture':<22} | {'In Tok k':>8} | {'Peak k':>6} | {'Cost $':>8} | "
        f"{'Wall s':>7} | {'Speedup':>7} | {'Save %':>7}"
    )
    print("-" * 80)
    for r in rows:
        print(
            f"{r.architecture:<22} | {r.total_input_k:>8.1f} | {r.peak_context_k:>6.1f} | "
            f"{r.total_cost_usd:>8.4f} | {r.wall_time_s:>7.2f} | {r.speedup_vs_single:>6.2f}x | "
            f"{r.cost_saving_pct:>6.1f}%"
        )


def _print_coord_tax(rows: list[CoordTaxMetrics]) -> None:
    print("\n=== Scenario 2: Fan-Out Coordination Tax & Speedup Knee (coord_tax) ===")
    print(
        f"{'Fanout K':>8} | {'Wall s':>7} | {'Tax $':>8} | {'Total $':>8} | "
        f"{'Speedup':>7} | {'Rework %':>8}"
    )
    print("-" * 60)
    for r in rows:
        print(
            f"{r.fanout_k:>8} | {r.parallel_wall_s:>7.2f} | {r.coord_tax_usd:>8.4f} | "
            f"{r.total_cost_usd:>8.4f} | {r.effective_speedup:>6.2f}x | {r.conflict_rework_pct:>7.1f}%"
        )


def _print_attenuation(rows: list[AttenuationMetrics]) -> None:
    print("\n=== Scenario 3: Multi-Hop Information Attenuation (attenuation) ===")
    print(
        f"{'Format':<21} | {'Hops':>4} | {'Fidelity':>8} | {'1st Pass':>8} | "
        f"{'Rework x':>8} | {'Tok':>5}"
    )
    print("-" * 68)
    for r in rows:
        print(
            f"{r.handoff_format:<21} | {r.hops:>4} | {r.fidelity_pct:>7.1f}% | "
            f"{r.first_pass_rate_pct:>7.1f}% | {r.rework_multiplier:>7.2f}x | {r.handoff_tokens:>5}"
        )


def _print_topology(rows: list[TopologyMetrics]) -> None:
    print("\n=== Scenario 4: Four Orchestration Topologies Comparison (topology) ===")
    print(
        f"{'Topology':<23} | {'Turns':>5} | {'Peak k':>6} | {'Wall s':>7} | "
        f"{'Cost $':>8} | {'Pass %':>7}"
    )
    print("-" * 70)
    for r in rows:
        print(
            f"{r.topology:<23} | {r.total_turns:>5} | {r.peak_context_k:>6.1f} | "
            f"{r.wall_time_s:>7.1f} | {r.total_cost_usd:>8.4f} | {r.pass_rate_pct:>6.1f}%"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-11 multi-agent isolation simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "isolation", "coord_tax", "attenuation", "topology"),
        default="all",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "isolation"):
        _print_isolation(run_isolation_scenario())
    if args.scenario in ("all", "coord_tax"):
        _print_coord_tax(run_coord_tax_scenario())
    if args.scenario in ("all", "attenuation"):
        _print_attenuation(run_attenuation_scenario())
    if args.scenario in ("all", "topology"):
        _print_topology(run_topology_scenario())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
