#!/usr/bin/env python3
"""Context window four-zone budget and token economics simulator.

Models four-zone partitioning (Static Prefix, Semi-Static Memory, Working History,
Ephemeral Turn Tail), prompt placement cache-break penalties, cache-write surcharge
break-even turns, and single-task / monthly fleet unit economics. Zero third-party
dependencies.

Examples:
    python3 sim_context_budget.py --scenario all
    python3 sim_context_budget.py --scenario zones
    python3 sim_context_budget.py --scenario placement --tier frontier --turns 20
    python3 sim_context_budget.py --scenario breakeven --tier frontier
    python3 sim_context_budget.py --scenario unit_econ --tasks-per-day 10000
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

from common.agent_specs import MODEL_TIERS, ModelTier, effective_prefix_hit_ratio


@dataclass(frozen=True)
class FourZoneProfile:
    """Four-zone context budget allocation for an Agent workload class."""

    name: str
    context_limit: int
    z1_static: int  # System prompt + immutable tool schemas
    z2_memory: int  # Repo map, pinned workspace files, retrieved knowledge
    z4_ephemeral: int  # Current user turn + volatile clock/state tail
    output_reserve: int  # Reserved output headroom per turn
    delta_per_turn: int  # Average (assistant output + tool observation) added to Z3

    @property
    def fixed_overhead(self) -> int:
        return self.z1_static + self.z2_memory + self.z4_ephemeral + self.output_reserve

    @property
    def z3_history_runway(self) -> int:
        return max(0, self.context_limit - self.fixed_overhead)

    @property
    def max_turns_before_compact(self) -> int:
        if self.delta_per_turn <= 0:
            return 0
        return self.z3_history_runway // self.delta_per_turn

    @property
    def static_share(self) -> float:
        return (self.z1_static + self.z2_memory) / self.context_limit


PROFILES: dict[str, FourZoneProfile] = {
    "code_agent": FourZoneProfile(
        name="Code-Agent (200k)",
        context_limit=200_000,
        z1_static=8_500,
        z2_memory=24_000,
        z4_ephemeral=1_500,
        output_reserve=8_192,
        delta_per_turn=2_400,
    ),
    "sre_oncall": FourZoneProfile(
        name="SRE-Oncall (200k)",
        context_limit=200_000,
        z1_static=12_000,
        z2_memory=32_000,
        z4_ephemeral=2_000,
        output_reserve=6_000,
        delta_per_turn=3_200,
    ),
    "deep_research": FourZoneProfile(
        name="Deep-Research (200k)",
        context_limit=200_000,
        z1_static=6_000,
        z2_memory=58_000,
        z4_ephemeral=1_200,
        output_reserve=12_000,
        delta_per_turn=2_800,
    ),
    "support_router": FourZoneProfile(
        name="Support-Fast (128k)",
        context_limit=128_000,
        z1_static=9_000,
        z2_memory=18_000,
        z4_ephemeral=1_000,
        output_reserve=4_096,
        delta_per_turn=1_400,
    ),
    "bloated_mcp": FourZoneProfile(
        name="Bloated-MCP (128k)",
        context_limit=128_000,
        z1_static=46_000,
        z2_memory=38_000,
        z4_ephemeral=2_000,
        output_reserve=8_192,
        delta_per_turn=2_600,
    ),
}


@dataclass(frozen=True)
class PlacementResult:
    """Cost and cache hit outcome for one prompt layout policy over N turns."""

    policy: str
    turns: int
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    prefix_hit_ratio: float
    total_cost_usd: float
    total_latency_s: float


def simulate_placement_policy(
    tier: ModelTier,
    turns: int,
    policy: str,
    *,
    z1_static: int = 8_500,
    z2_memory: int = 24_000,
    z4_ephemeral: int = 1_500,
    output_per_turn: int = 450,
    obs_per_turn: int = 1_950,
) -> PlacementResult:
    """Simulate how zone ordering and mutability affect prefix cache hit rate and cost.

    Policies:
        - "optimal_tail": [Z1, Z2, Z3_append, Z4_tail] -> prefix hits Z1 + Z2 + prev(Z3).
        - "mid_history_edit": mutates a summary/annotation midway through Z3 every turn ->
          prefix hits Z1 + Z2 + 0.5 * prev(Z3).
        - "rag_before_history": re-ranks Z2 before Z3 every turn -> prefix hits Z1 only.
        - "volatile_z1_head": injects dynamic timestamp/UUID at byte 0 of Z1 -> 0% hit.
    """
    valid = {"optimal_tail", "mid_history_edit", "rag_before_history", "volatile_z1_head"}
    if policy not in valid:
        raise ValueError(f"unsupported placement policy: {policy!r}")

    z3_tokens = 0
    cum_in = 0
    cum_cached = 0
    cum_out = 0
    total_cost = 0.0
    total_lat_ms = 0.0

    for t in range(1, turns + 1):
        total_in = z1_static + z2_memory + z3_tokens + z4_ephemeral
        if t == 1 or policy == "volatile_z1_head":
            cached = 0
        elif policy == "optimal_tail":
            # Z1 + Z2 + previous Z3 + previous output stayed intact; only obs + Z4 are new.
            cached = z1_static + z2_memory + max(0, z3_tokens - obs_per_turn)
        elif policy == "mid_history_edit":
            cached = z1_static + z2_memory + (z3_tokens // 2)
        else:
            # rag_before_history: Z2 changed every turn, invalidating Z2 and everything after.
            cached = z1_static

        cached = min(cached, total_in)
        total_cost += tier.turn_cost_usd(total_in, cached, output_per_turn)
        total_lat_ms += tier.turn_latency_ms(total_in, cached, output_per_turn)

        cum_in += total_in
        cum_cached += cached
        cum_out += output_per_turn
        z3_tokens += output_per_turn + obs_per_turn

    return PlacementResult(
        policy=policy,
        turns=turns,
        total_input_tokens=cum_in,
        total_cached_tokens=cum_cached,
        total_output_tokens=cum_out,
        prefix_hit_ratio=effective_prefix_hit_ratio(cum_cached, cum_in),
        total_cost_usd=total_cost,
        total_latency_s=total_lat_ms / 1000.0,
    )


def cache_write_breakeven_turns(write_multiplier: float, read_multiplier: float) -> int:
    """Minimum reuse count N (including write turn 1) where caching beats cold billing.

    Cold N turns cost N * 1.0; cached N turns cost write_multiplier + (N - 1) * read_multiplier.
    Caching wins when write_multiplier + (N - 1) * read_multiplier < N.
    """
    if read_multiplier >= 1.0:
        raise ValueError("read_multiplier must be < 1.0 for caching to save money")
    if write_multiplier <= 1.0:
        return 2
    # (write_multiplier - 1) < (N - 1) * (1 - read_multiplier)
    extra_turns = math.floor((write_multiplier - 1.0) / (1.0 - read_multiplier)) + 1
    return 1 + extra_turns


def prefix_amortized_cost_usd(
    tier: ModelTier,
    prefix_tokens: int,
    reuse_turns: int,
    write_multiplier: float,
) -> tuple[float, float]:
    """Return (total_prefix_usd, amortized_usd_per_turn) for a shared prefix over K turns."""
    if reuse_turns <= 0:
        raise ValueError("reuse_turns must be >= 1")
    write_rate = tier.input_usd_per_m * write_multiplier
    read_rate = tier.cached_input_usd_per_m
    total = (prefix_tokens / 1_000_000.0) * (write_rate + (reuse_turns - 1) * read_rate)
    return total, total / reuse_turns


@dataclass(frozen=True)
class TaskEconomics:
    """Single-task and monthly fleet cost summary for one tier or routing mix."""

    label: str
    task_cost_usd: float
    task_latency_s: float
    monthly_cost_usd: float
    hit_ratio: float


def simulate_unit_economics(tasks_per_day: int = 10_000, turns: int = 14) -> list[TaskEconomics]:
    """Compare single-tier deployments against a 15/35/50 tiered router mix."""
    days_per_month = 30
    monthly_tasks = tasks_per_day * days_per_month
    results: list[TaskEconomics] = []
    per_tier: dict[str, PlacementResult] = {}

    for key in ("frontier", "balanced", "fast", "self-hosted-moe"):
        tier = MODEL_TIERS[key]
        r = simulate_placement_policy(
            tier,
            turns=turns,
            policy="optimal_tail",
            z1_static=8_500,
            z2_memory=16_000,
            z4_ephemeral=1_200,
            output_per_turn=400,
            obs_per_turn=1_600,
        )
        per_tier[key] = r
        results.append(
            TaskEconomics(
                label=tier.name,
                task_cost_usd=r.total_cost_usd,
                task_latency_s=r.total_latency_s,
                monthly_cost_usd=r.total_cost_usd * monthly_tasks,
                hit_ratio=r.prefix_hit_ratio,
            )
        )

    # Tiered Router Mix: 15% Frontier (hard), 35% Balanced (standard), 50% Fast (routine).
    weights = (("frontier", 0.15), ("balanced", 0.35), ("fast", 0.50))
    mix_cost = sum(per_tier[k].total_cost_usd * w for k, w in weights)
    mix_lat = sum(per_tier[k].total_latency_s * w for k, w in weights)
    mix_hit = sum(per_tier[k].prefix_hit_ratio * w for k, w in weights)
    results.append(
        TaskEconomics(
            label="Tiered-Mix (15/35/50)",
            task_cost_usd=mix_cost,
            task_latency_s=mix_lat,
            monthly_cost_usd=mix_cost * monthly_tasks,
            hit_ratio=mix_hit,
        )
    )
    return results


def scenario_zones() -> None:
    """Scenario 1: Four-zone context budget breakdown across five Agent profiles."""
    print("=== Scenario 1: Four-Zone Context Window Partitioning ===")
    print(
        f"{'Profile':<22} {'Window':>8} {'Z1':>7} {'Z2':>7} {'Z4+Out':>8} "
        f"{'Z3Runway':>9} {'Static%':>8} {'MaxTurns':>8}"
    )
    for prof in PROFILES.values():
        z4_out = prof.z4_ephemeral + prof.output_reserve
        print(
            f"{prof.name:<22} {prof.context_limit:>8,d} {prof.z1_static:>7,d} "
            f"{prof.z2_memory:>7,d} {z4_out:>8,d} {prof.z3_history_runway:>9,d} "
            f"{prof.static_share * 100:>7.1f}% {prof.max_turns_before_compact:>8d}"
        )
    print()


def scenario_placement(tier_key: str, turns: int) -> None:
    """Scenario 2: Prompt zone placement policies and prefix cache hit rate impact."""
    tier = MODEL_TIERS[tier_key]
    print(f"=== Scenario 2: Prompt Placement & Cache-Break Cost ({tier.name}, {turns} Turns) ===")
    print(
        f"{'Policy':<22} {'HitRate':>8} {'CumInput':>11} {'CachedTok':>11} "
        f"{'TotalUSD':>9} {'VsOpt':>7} {'Latency':>8}"
    )
    opt = simulate_placement_policy(tier, turns, "optimal_tail")
    for pol in ("optimal_tail", "mid_history_edit", "rag_before_history", "volatile_z1_head"):
        r = simulate_placement_policy(tier, turns, pol)
        mult = r.total_cost_usd / opt.total_cost_usd
        print(
            f"{pol:<22} {r.prefix_hit_ratio * 100:>7.1f}% {r.total_input_tokens:>11,d} "
            f"{r.total_cached_tokens:>11,d} ${r.total_cost_usd:>8.4f} "
            f"{mult:>6.2f}x {r.total_latency_s:>7.1f}s"
        )
    print()


def scenario_breakeven(tier_key: str) -> None:
    """Scenario 3: Cache write surcharge break-even turns for a 32.5k shared prefix."""
    tier = MODEL_TIERS[tier_key]
    prefix_tok = 32_500
    read_mult = tier.cached_input_usd_per_m / tier.input_usd_per_m
    print(
        f"=== Scenario 3: Prefix Cache Write Surcharge Break-Even "
        f"({tier.name}, Prefix={prefix_tok:,} tok) ==="
    )
    regimes = (
        ("No-Write-Fee (1.00x)", 1.00),
        ("TTL-5m-Write (1.25x)", 1.25),
        ("TTL-1h-Write (2.00x)", 2.00),
    )
    for name, w_mult in regimes:
        n_star = cache_write_breakeven_turns(w_mult, read_mult)
        print(f"  {name}: break-even at N >= {n_star} turns (read discount = {read_mult:.2f}x)")
    print(
        f"{'ReuseK':>6} {'Cold/Turn':>11} {'Write1.00x':>11} "
        f"{'Write1.25x':>11} {'Write2.00x':>11} {'Save(1.25x)':>12}"
    )
    cold_per_turn = (prefix_tok / 1_000_000.0) * tier.input_usd_per_m
    for k in (1, 2, 3, 5, 10, 20):
        _, a100 = prefix_amortized_cost_usd(tier, prefix_tok, k, 1.00)
        _, a125 = prefix_amortized_cost_usd(tier, prefix_tok, k, 1.25)
        _, a200 = prefix_amortized_cost_usd(tier, prefix_tok, k, 2.00)
        save_pct = (1.0 - a125 / cold_per_turn) * 100.0
        print(
            f"{k:>6d} ${cold_per_turn:>10.5f} ${a100:>10.5f} "
            f"${a125:>10.5f} ${a200:>10.5f} {save_pct:>11.1f}%"
        )
    print()


def scenario_unit_econ(tasks_per_day: int) -> None:
    """Scenario 4: Single-task unit economics & monthly fleet bill."""
    print(
        f"=== Scenario 4: Single-Task & Monthly Fleet Economics "
        f"({tasks_per_day:,} Tasks/Day, 14 Turns) ==="
    )
    print(
        f"{'Deployment':<24} {'HitRate':>8} {'USD/Task':>10} "
        f"{'Lat/Task':>9} {'MonthlyUSD':>13} {'VsFrontier':>11}"
    )
    rows = simulate_unit_economics(tasks_per_day=tasks_per_day, turns=14)
    frontier_monthly = rows[0].monthly_cost_usd
    for row in rows:
        vs = (1.0 - row.monthly_cost_usd / frontier_monthly) * 100.0
        print(
            f"{row.label:<24} {row.hit_ratio * 100:>7.1f}% ${row.task_cost_usd:>9.4f} "
            f"{row.task_latency_s:>8.1f}s ${row.monthly_cost_usd:>12,.2f} {vs:>10.1f}%"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Four-zone context budget & token economics simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "zones", "placement", "breakeven", "unit_econ"),
        default="all",
        help="Simulation scenario to run.",
    )
    parser.add_argument(
        "--tier",
        choices=tuple(MODEL_TIERS.keys()),
        default="frontier",
        help="Model tier from common/agent_specs.py.",
    )
    parser.add_argument("--turns", type=int, default=20, help="Turn count for placement scenario.")
    parser.add_argument(
        "--tasks-per-day",
        type=int,
        default=10_000,
        help="Daily task volume for fleet unit economics.",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "zones"):
        scenario_zones()
    if args.scenario in ("all", "placement"):
        scenario_placement(args.tier, args.turns)
    if args.scenario in ("all", "breakeven"):
        scenario_breakeven(args.tier)
    if args.scenario in ("all", "unit_econ"):
        scenario_unit_economics_flag = args.tasks_per_day
        scenario_unit_econ(scenario_unit_economics_flag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
