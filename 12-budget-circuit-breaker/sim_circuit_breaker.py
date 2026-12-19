"""Deterministic simulator for AGT-12: Loop Detection and Budget Circuit Breaker State Machine.

Pure Python 3.10+ standard library; shares model pricing and latency baselines
from common/agent_specs.py.

Usage:
    python3 sim_circuit_breaker.py --scenario all
    python3 sim_circuit_breaker.py --scenario loop_detect
    python3 sim_circuit_breaker.py --scenario budget_caps
    python3 sim_circuit_breaker.py --scenario state_machine
    python3 sim_circuit_breaker.py --scenario tenant_burst
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS


@dataclass(frozen=True)
class StepTrace:
    step: int
    tool: str
    args_norm: str
    obs_hash: str
    progress_delta: int  # >0 means failing tests decreased or new verified evidence found


@dataclass(frozen=True)
class LoopDetectMetrics:
    detector: str
    exact_detect_step: int
    pingpong_detect_step: int
    drift_detect_step: int
    normal_false_trip: bool
    avg_wasted_usd: float


@dataclass(frozen=True)
class BudgetCapMetrics:
    policy: str
    normal_done_pct: float
    complex_done_pct: float
    runaway_cost_share_pct: float
    mean_cost_usd: float
    p99_cost_usd: float


@dataclass(frozen=True)
class StateMachineMetrics:
    strategy: str
    trials: int
    self_recovered_pct: float
    clean_handoff_pct: float
    mean_cost_usd: float
    max_cost_usd: float


@dataclass(frozen=True)
class TenantBurstMetrics:
    guard_layer: str
    concurrent_agents: int
    total_spend_usd: float
    trip_time_s: float
    blocked_calls: int
    healthy_tenant_impact_pct: float


def _hash_str(val: str) -> str:
    return hashlib.sha256(val.encode()).hexdigest()[:12]


def build_synthetic_trace(kind: str, max_steps: int = 50) -> list[StepTrace]:
    """Generate deterministic agent execution traces for four behavioral patterns."""
    traces: list[StepTrace] = []
    if kind == "exact_repeat":
        for s in range(1, max_steps + 1):
            if s <= 3:
                traces.append(StepTrace(s, "read_file", f"src/m{s}.py", _hash_str(f"ok-{s}"), 1))
            else:
                traces.append(StepTrace(s, "read_file", "src/missing.py", _hash_str("FileNotFound"), 0))
        return traces

    if kind == "ping_pong_cycle":
        for s in range(1, max_steps + 1):
            if s <= 3:
                traces.append(StepTrace(s, "grep", f"sym_{s}", _hash_str(f"hit-{s}"), 1))
            elif s % 2 == 0:
                traces.append(StepTrace(s, "edit_file", "patch_v1", _hash_str("err_syntax"), 0))
            else:
                traces.append(StepTrace(s, "edit_file", "revert_v0", _hash_str("err_test_fail"), 0))
        return traces

    if kind == "semantic_drift_spin":
        # Parameters change slightly each step (different query wording), but output state never advances.
        for s in range(1, max_steps + 1):
            if s <= 4:
                traces.append(StepTrace(s, "search", f"init_{s}", _hash_str(f"doc-{s}"), 1))
            else:
                traces.append(
                    StepTrace(s, "search", f"retry_query_v{s}", _hash_str("same_empty_result"), 0)
                )
        return traces

    if kind == "normal_deep_work":
        # 18-step legitimate deep debugging task: repeats tool names (pytest/edit_file) with genuine progress.
        for s in range(1, 19):
            tool = "pytest" if s % 3 == 0 else "edit_file"
            # Progress happens at least once every 3 steps as failing tests drop.
            prog = 1 if (s % 3 == 0 or s <= 2) else 0
            traces.append(StepTrace(s, tool, f"change_{s}", _hash_str(f"state_{s}"), prog))
        return traces

    raise ValueError(f"unknown trace kind: {kind}")


def run_loop_detector(detector: str, trace: list[StepTrace]) -> int:
    """Return the step number at which detector trips, or len(trace) if never tripped."""
    if detector == "none":
        return len(trace)

    seen_exact: dict[tuple[str, str], int] = {}
    recent_actions: list[tuple[str, str]] = []
    no_progress_streak = 0
    same_obs_streak = 0
    last_obs = ""

    for item in trace:
        action = (item.tool, item.args_norm)
        seen_exact[action] = seen_exact.get(action, 0) + 1
        recent_actions.append(action)

        if detector == "exact_hash":
            if seen_exact[action] >= 3:
                return item.step
            continue

        if detector == "window_cycle":
            if seen_exact[action] >= 3:
                return item.step
            # Detect A-B-A-B (period 2) or A-B-C-A-B-C (period 3) cycles.
            n = len(recent_actions)
            if n >= 4 and recent_actions[-4:-2] == recent_actions[-2:]:
                return item.step
            if n >= 6 and recent_actions[-6:-3] == recent_actions[-3:]:
                return item.step
            continue

        if detector == "hybrid_progress_guard":
            if seen_exact[action] >= 3:
                return item.step
            n = len(recent_actions)
            if n >= 4 and recent_actions[-4:-2] == recent_actions[-2:]:
                return item.step
            if n >= 6 and recent_actions[-6:-3] == recent_actions[-3:]:
                return item.step
            if item.progress_delta > 0:
                no_progress_streak = 0
            else:
                no_progress_streak += 1
            if item.obs_hash == last_obs:
                same_obs_streak += 1
            else:
                same_obs_streak = 1
                last_obs = item.obs_hash
            # Trip if 4 consecutive zero-progress steps with repeating error/empty observation,
            # or 6 consecutive zero-progress steps regardless of query rephrasing.
            if (same_obs_streak >= 4 and no_progress_streak >= 4) or no_progress_streak >= 6:
                return item.step
            continue

        raise ValueError(f"unknown detector: {detector}")

    return len(trace)


def _trace_cost_usd(steps: int, tier_key: str = "frontier") -> float:
    tier = MODEL_TIERS[tier_key]
    total = 0.0
    ctx = 6_000
    for s in range(1, steps + 1):
        cached = max(0, ctx - 1_500) if s > 1 else 0
        total += tier.turn_cost_usd(ctx, cached, 420)
        ctx += 1_500
    return total


def run_loop_detect_scenario() -> list[LoopDetectMetrics]:
    """Compare four loop detectors across three failure patterns and one normal deep task."""
    exact_t = build_synthetic_trace("exact_repeat", 50)
    pp_t = build_synthetic_trace("ping_pong_cycle", 50)
    drift_t = build_synthetic_trace("semantic_drift_spin", 50)
    normal_t = build_synthetic_trace("normal_deep_work", 18)

    # First step where true loop actually begins (for computing wasted spend).
    useful_steps = {"exact": 3, "pp": 3, "drift": 4}
    out: list[LoopDetectMetrics] = []
    for det in ("none", "exact_hash", "window_cycle", "hybrid_progress_guard"):
        s_ex = run_loop_detector(det, exact_t)
        s_pp = run_loop_detector(det, pp_t)
        s_dr = run_loop_detector(det, drift_t)
        s_norm = run_loop_detector(det, normal_t)
        false_trip = s_norm < len(normal_t)

        wasted = (
            (_trace_cost_usd(s_ex) - _trace_cost_usd(useful_steps["exact"]))
            + (_trace_cost_usd(s_pp) - _trace_cost_usd(useful_steps["pp"]))
            + (_trace_cost_usd(s_dr) - _trace_cost_usd(useful_steps["drift"]))
        ) / 3.0
        out.append(
            LoopDetectMetrics(
                detector=det,
                exact_detect_step=s_ex,
                pingpong_detect_step=s_pp,
                drift_detect_step=s_dr,
                normal_false_trip=false_trip,
                avg_wasted_usd=round(max(0.0, wasted), 4),
            )
        )
    return out


def simulate_budget_caps(policy: str, tasks: int = 200, seed: int = 77) -> BudgetCapMetrics:
    """Evaluate budget cap policies across 200 mixed tasks (80% normal, 15% complex, 5% runaway)."""
    if policy not in ("unbounded_80", "step_only_20", "tight_cap_015", "tiered_soft_hard"):
        raise ValueError(f"unknown budget policy: {policy}")

    rng = random.Random(seed)
    frontier = MODEL_TIERS["frontier"]
    balanced = MODEL_TIERS["balanced"]

    normal_total = 0
    normal_done = 0
    complex_total = 0
    complex_done = 0
    runaway_spend = 0.0
    total_spend = 0.0
    costs: list[float] = []

    for i in range(tasks):
        if i < 160:
            kind = "normal"
            need_steps = rng.randint(4, 15)
            normal_total += 1
        elif i < 190:
            kind = "complex"
            need_steps = rng.randint(17, 26)
            complex_total += 1
        else:
            kind = "runaway"
            need_steps = 80

        if policy == "unbounded_80":
            max_steps, max_usd, degrade_step = 80, 999.0, 999
            loop_cap = 80
        elif policy == "step_only_20":
            max_steps, max_usd, degrade_step = 20, 999.0, 999
            loop_cap = 20
        elif policy == "tight_cap_015":
            max_steps, max_usd, degrade_step = 15, 0.15, 999
            loop_cap = 15
        else:
            # Tiered soft warning at step 18 (degrade non-critical exploration to balanced),
            # hard cap at 30 steps or $0.60, plus hybrid loop detector cutting runaways around step 9.
            max_steps, max_usd, degrade_step = 30, 0.60, 18
            loop_cap = 9

        ctx = 6_000
        spend = 0.0
        completed = False
        effective_limit = min(max_steps, loop_cap if kind == "runaway" else max_steps)
        prev_tier = None

        for s in range(1, effective_limit + 1):
            tier = balanced if s >= degrade_step else frontier
            # Switching models (frontier -> balanced) invalidates KV prefix cache: cold prefill on first turn.
            if s == 1 or tier is not prev_tier:
                cached = 0
            else:
                cached = max(0, ctx - 1_400)
            step_usd = tier.turn_cost_usd(ctx, cached, 420)
            if spend + step_usd > max_usd:
                break
            spend += step_usd
            ctx += 1_400
            prev_tier = tier
            if kind != "runaway" and s >= need_steps:
                completed = True
                break

        costs.append(spend)
        total_spend += spend
        if kind == "runaway":
            runaway_spend += spend
        elif kind == "normal" and completed:
            normal_done += 1
        elif kind == "complex" and completed:
            complex_done += 1

    costs.sort()
    p99 = costs[int(0.99 * len(costs)) - 1]
    return BudgetCapMetrics(
        policy=policy,
        normal_done_pct=round(normal_done / normal_total * 100.0, 1),
        complex_done_pct=round(complex_done / complex_total * 100.0, 1),
        runaway_cost_share_pct=round(runaway_spend / total_spend * 100.0, 1),
        mean_cost_usd=round(total_spend / tasks, 4),
        p99_cost_usd=round(p99, 4),
    )


def run_budget_caps_scenario() -> list[BudgetCapMetrics]:
    """Compare four budget cap configurations across 200 mixed tasks."""
    return [
        simulate_budget_caps(p)
        for p in ("unbounded_80", "step_only_20", "tight_cap_015", "tiered_soft_hard")
    ]


def simulate_state_machine(strategy: str, trials: int = 200, seed: int = 123) -> StateMachineMetrics:
    """Compare hard-kill vs 5-state circuit breaker (WARN_INJECT -> DEGRADE -> TRIPPED) on stalled runs.

    Simulated cohort: 200 runs that enter a stall at step 6:
    - 65% are recoverable pseudo-loops (model gets unstuck if given reflection warning + tool ban)
    - 35% are true unrecoverable loops (upstream bug or impossible spec)
    """
    if strategy not in ("no_breaker", "immediate_hard_kill", "five_state_breaker"):
        raise ValueError(f"unknown state machine strategy: {strategy}")

    rng = random.Random(seed)
    balanced = MODEL_TIERS["balanced"]
    recovered = 0
    clean_handoff = 0
    costs: list[float] = []

    for _ in range(trials):
        is_recoverable = rng.random() < 0.65
        if strategy == "no_breaker":
            # Runs straight to 45 steps before timeout/abort; no clean handoff.
            cost = _trace_cost_usd(45, "frontier")
            costs.append(cost)
            continue

        if strategy == "immediate_hard_kill":
            # Hard kills at step 8 without warning injection; 0% self-recovery, 100% clean handoff.
            cost = _trace_cost_usd(8, "frontier")
            costs.append(cost)
            clean_handoff += 1
            continue

        # five_state_breaker:
        # Steps 1..7 NORMAL (frontier); step 8 enters WARN_INJECT (reflection prompt + block repeating tool).
        # Switching from frontier -> balanced at step 9 cannot reuse frontier KV cache (cached=0 cold prefill);
        # subsequent balanced turns reuse balanced's own prefix cache.
        # Recoverable runs break free in 2 balanced steps (step 9..10) and finish cleanly.
        # Unrecoverable runs take DEGRADE_TIER (step 9) + HALF_OPEN_VERIFY (step 10), then execute one
        # explicit TRIPPED_HANDOFF structured summary turn on balanced (step 11, priced via turn_cost_usd).
        base_cost = _trace_cost_usd(8, "frontier")
        ctx = 6_000 + 8 * 1_500
        if is_recoverable:
            extra = 0.0
            for idx in range(2):
                cached = 0 if idx == 0 else max(0, ctx - 1_500)
                extra += balanced.turn_cost_usd(ctx, cached, 420)
                ctx += 1_500
            costs.append(base_cost + extra)
            recovered += 1
            clean_handoff += 1
        else:
            extra = 0.0
            for idx in range(2):
                cached = 0 if idx == 0 else max(0, ctx - 1_200)
                extra += balanced.turn_cost_usd(ctx, cached, 320)
                ctx += 1_200
            # Explicit step 11 TRIPPED_HANDOFF structured state summary turn on balanced.
            handoff_cost = balanced.turn_cost_usd(ctx, max(0, ctx - 1_200), 320)
            costs.append(base_cost + extra + handoff_cost)
            clean_handoff += 1

    return StateMachineMetrics(
        strategy=strategy,
        trials=trials,
        self_recovered_pct=round(recovered / trials * 100.0, 1),
        clean_handoff_pct=round(clean_handoff / trials * 100.0, 1),
        mean_cost_usd=round(math.fsum(costs) / trials, 4),
        max_cost_usd=round(max(costs), 4),
    )


def run_state_machine_scenario() -> list[StateMachineMetrics]:
    """Compare no-breaker, immediate hard kill, and five-state circuit breaker."""
    return [
        simulate_state_machine(s)
        for s in ("no_breaker", "immediate_hard_kill", "five_state_breaker")
    ]


def simulate_tenant_burst(guard_layer: str, concurrent_agents: int = 50) -> TenantBurstMetrics:
    """Model a 10-minute upstream 500 storm hitting 50 concurrent agents of one noisy tenant.

    Each retry turn runs on frontier with 18k input tokens (6k cached prefix, 12k uncached retry
    context/error payload) and 480 output tokens every 4 seconds. Window: 600s.
    """
    frontier = MODEL_TIERS["frontier"]
    cost_per_call = frontier.turn_cost_usd(18_000, 6_000, 480)
    calls_per_sec = concurrent_agents / 4.0  # 12.5 calls/s across 50 agents
    window_s = 600.0
    total_possible_calls = int(calls_per_sec * window_s)  # 7,500 calls

    if guard_layer == "per_task_only":
        # Each of 50 tasks burns up to its $0.60 cap, then spawns fresh retries every 60s (10 waves).
        allowed = 50 * 13 * 10  # 6,500 calls
        return TenantBurstMetrics(
            guard_layer=guard_layer,
            concurrent_agents=concurrent_agents,
            total_spend_usd=round(allowed * cost_per_call, 2),
            trip_time_s=600.0,
            blocked_calls=total_possible_calls - allowed,
            healthy_tenant_impact_pct=38.0,  # Shared RPM quota exhausted
        )

    if guard_layer == "global_kill_switch":
        # Global $25/min breaker trips after 45s, stopping bleed but also halting healthy tenants.
        allowed = int(calls_per_sec * 45.0)
        return TenantBurstMetrics(
            guard_layer=guard_layer,
            concurrent_agents=concurrent_agents,
            total_spend_usd=round(allowed * cost_per_call, 2),
            trip_time_s=45.0,
            blocked_calls=total_possible_calls - allowed,
            healthy_tenant_impact_pct=100.0,
        )

    if guard_layer == "tenant_bucket_plus_breaker":
        # Per-tenant sliding-window breaker ($12/min + 5xx error-rate trip >40% in 15s) isolates tenant in 18s.
        allowed = int(calls_per_sec * 18.0)
        return TenantBurstMetrics(
            guard_layer=guard_layer,
            concurrent_agents=concurrent_agents,
            total_spend_usd=round(allowed * cost_per_call, 2),
            trip_time_s=18.0,
            blocked_calls=total_possible_calls - allowed,
            healthy_tenant_impact_pct=0.0,
        )

    raise ValueError(f"unknown guard layer: {guard_layer}")


def run_tenant_burst_scenario() -> list[TenantBurstMetrics]:
    """Compare three multi-tenant burst defense layers during an upstream 500 retry storm."""
    return [
        simulate_tenant_burst(g)
        for g in ("per_task_only", "global_kill_switch", "tenant_bucket_plus_breaker")
    ]


def _print_loop_detect(rows: list[LoopDetectMetrics]) -> None:
    print("\n=== Scenario 1: Loop Detection Algorithms Benchmark (loop_detect) ===")
    print(
        f"{'Detector':<22} | {'Exact':>5} | {'PingPong':>8} | {'Drift':>5} | "
        f"{'Norm FP':<7} | {'Wasted $':>8}"
    )
    print("-" * 68)
    for r in rows:
        print(
            f"{r.detector:<22} | {r.exact_detect_step:>5} | {r.pingpong_detect_step:>8} | "
            f"{r.drift_detect_step:>5} | {r.normal_false_trip!s:<7} | {r.avg_wasted_usd:>8.4f}"
        )


def _print_budget_caps(rows: list[BudgetCapMetrics]) -> None:
    print("\n=== Scenario 2: Four-Dimension Budget Caps (budget_caps) ===")
    print(
        f"{'Policy':<18} | {'Norm %':>7} | {'Comp %':>7} | {'Runaway %':>9} | "
        f"{'Mean $':>8} | {'P99 $':>8}"
    )
    print("-" * 70)
    for r in rows:
        print(
            f"{r.policy:<18} | {r.normal_done_pct:>6.1f}% | {r.complex_done_pct:>6.1f}% | "
            f"{r.runaway_cost_share_pct:>8.1f}% | {r.mean_cost_usd:>8.4f} | {r.p99_cost_usd:>8.4f}"
        )


def _print_state_machine(rows: list[StateMachineMetrics]) -> None:
    print("\n=== Scenario 3: Five-State Circuit Breaker Recovery (state_machine) ===")
    print(
        f"{'Strategy':<20} | {'Trials':>6} | {'Recov %':>7} | {'Handoff %':>9} | "
        f"{'Mean $':>8} | {'Max $':>8}"
    )
    print("-" * 70)
    for r in rows:
        print(
            f"{r.strategy:<20} | {r.trials:>6} | {r.self_recovered_pct:>6.1f}% | "
            f"{r.clean_handoff_pct:>8.1f}% | {r.mean_cost_usd:>8.4f} | {r.max_cost_usd:>8.4f}"
        )


def _print_tenant_burst(rows: list[TenantBurstMetrics]) -> None:
    print("\n=== Scenario 4: Multi-Tenant Burst Storm Defense (tenant_burst) ===")
    print(
        f"{'Guard Layer':<27} | {'Agents':>6} | {'Spend $':>8} | {'Trip s':>6} | "
        f"{'Blocked':>7} | {'Blast %':>7}"
    )
    print("-" * 74)
    for r in rows:
        print(
            f"{r.guard_layer:<27} | {r.concurrent_agents:>6} | {r.total_spend_usd:>8.2f} | "
            f"{r.trip_time_s:>6.1f} | {r.blocked_calls:>7} | {r.healthy_tenant_impact_pct:>6.1f}%"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-12 loop and budget circuit breaker simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "loop_detect", "budget_caps", "state_machine", "tenant_burst"),
        default="all",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "loop_detect"):
        _print_loop_detect(run_loop_detect_scenario())
    if args.scenario in ("all", "budget_caps"):
        _print_budget_caps(run_budget_caps_scenario())
    if args.scenario in ("all", "state_machine"):
        _print_state_machine(run_state_machine_scenario())
    if args.scenario in ("all", "tenant_burst"):
        _print_tenant_burst(run_tenant_burst_scenario())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
