#!/usr/bin/env python3
"""Asynchronous long-task scheduling, event-stream notifications, backpressure, and timeout simulator.

Covers:
  1. polling: Sync blocking vs fixed polling vs exponential backoff vs event-driven (SSE/webhook).
  2. backpressure: Unbounded FIFO vs bounded drop-tail vs dual-lane priority + adaptive backpressure.
  3. timeout: Coarse global TTL vs aggressive hard kill vs 3-tier timeout (step + heartbeat + global).
  4. recovery: No checkpoint vs stage checkpoint + lease takeover vs idempotent event-log replay.

Pure Python 3.10+ standard library. References common/agent_specs.py for model billing baselines.
"""

from __future__ import annotations

import argparse
import heapq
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
class PollingRow:
    strategy: str
    poll_turns: int
    wasted_tokens: int
    detect_delay_s: float
    main_slot_hold_s: float
    balanced_cost_usd: float
    frontier_cost_usd: float


@dataclass(frozen=True)
class BackpressureRow:
    policy: str
    arrival_per_min: float
    completed: int
    rejected_pct: float
    short_p50_s: float
    short_p99_s: float
    overall_p99_s: float
    max_queue_depth: int


@dataclass(frozen=True)
class TimeoutRow:
    policy: str
    total_tasks: int
    false_kill_pct: float
    deadlock_mttd_s: float
    wasted_compute_pct: float
    zombie_leak_pct: float


@dataclass(frozen=True)
class RecoveryRow:
    strategy: str
    crash_at_s: int
    recovery_time_s: float
    duplicate_side_effects: int
    rework_tokens: int
    rework_cost_usd: float


def simulate_polling_strategies(
    task_duration_s: int = 300,
    base_context_tokens: int = 12_000,
) -> list[PollingRow]:
    """Compare 4 notification strategies for a 300s background build/test Agent task."""
    balanced = MODEL_TIERS["balanced"]
    frontier = MODEL_TIERS["frontier"]

    # Each poll turn appends a tool call + status reply (~320 tokens) and decodes ~80 tokens.
    # Prefix cache hits on the prior prefix, but uncached delta + cached reads still accumulate.
    def _eval_turns(
        turns: int,
        include_final_summary: bool = True,
    ) -> tuple[int, float, float]:
        wasted = 0
        cost_bal = 0.0
        cost_fro = 0.0
        ctx = base_context_tokens
        for _ in range(turns):
            poll_delta = 320
            out_tok = 80
            total_in = ctx + poll_delta
            cached = ctx
            cost_bal += balanced.turn_cost_usd(total_in, cached, out_tok)
            cost_fro += frontier.turn_cost_usd(total_in, cached, out_tok)
            wasted += poll_delta + out_tok
            ctx += poll_delta + out_tok
        if include_final_summary:
            # Final completion callback consumes 1 summary turn (not wasted)
            cost_bal += balanced.turn_cost_usd(ctx + 480, ctx, 180)
            cost_fro += frontier.turn_cost_usd(ctx + 480, ctx, 180)
        return wasted, cost_bal, cost_fro

    # 1. Sync blocking: 0 poll turns, holds main worker slot full 300s, 0s detect delay.
    sync_wasted, sync_bal, sync_fro = _eval_turns(0, include_final_summary=True)

    # 2. Fixed 5s polling: 60 polls across 300s, average detection delay 2.5s.
    fixed_5_turns = task_duration_s // 5
    f5_wasted, f5_bal, f5_fro = _eval_turns(fixed_5_turns, include_final_summary=True)

    # 3. Fixed 30s polling: 10 polls across 300s, average detection delay 15.0s.
    fixed_30_turns = task_duration_s // 30
    f30_wasted, f30_bal, f30_fro = _eval_turns(fixed_30_turns, include_final_summary=True)

    # 4. Exponential backoff (5, 10, 20, 40, 60, 60, 60, 60): sum reaches 315s in 8 polls.
    intervals = [5, 10, 20, 40, 60]
    elapsed = 0
    exp_turns = 0
    idx = 0
    last_iv = 5
    while elapsed < task_duration_s:
        last_iv = intervals[min(idx, len(intervals) - 1)]
        elapsed += last_iv
        exp_turns += 1
        idx += 1
    exp_wasted, exp_bal, exp_fro = _eval_turns(exp_turns, include_final_summary=True)
    exp_detect = round(last_iv / 2.0, 1)

    # 5. Event-driven SSE/Webhook push: 0 poll turns, 0.4s callback delivery, 0.8s submit slot hold.
    sse_wasted = 0
    sse_bal = balanced.turn_cost_usd(base_context_tokens + 480, base_context_tokens, 180)
    sse_fro = frontier.turn_cost_usd(base_context_tokens + 480, base_context_tokens, 180)

    return [
        PollingRow(
            strategy="Sync Blocking Wait",
            poll_turns=0,
            wasted_tokens=sync_wasted,
            detect_delay_s=0.1,
            main_slot_hold_s=float(task_duration_s),
            balanced_cost_usd=round(sync_bal, 4),
            frontier_cost_usd=round(sync_fro, 4),
        ),
        PollingRow(
            strategy="Fixed Poll (5s)",
            poll_turns=fixed_5_turns,
            wasted_tokens=f5_wasted,
            detect_delay_s=2.5,
            main_slot_hold_s=12.0,
            balanced_cost_usd=round(f5_bal, 4),
            frontier_cost_usd=round(f5_fro, 4),
        ),
        PollingRow(
            strategy="Fixed Poll (30s)",
            poll_turns=fixed_30_turns,
            wasted_tokens=f30_wasted,
            detect_delay_s=15.0,
            main_slot_hold_s=2.5,
            balanced_cost_usd=round(f30_bal, 4),
            frontier_cost_usd=round(f30_fro, 4),
        ),
        PollingRow(
            strategy="Exp Backoff (5-60s)",
            poll_turns=exp_turns,
            wasted_tokens=exp_wasted,
            detect_delay_s=exp_detect,
            main_slot_hold_s=2.0,
            balanced_cost_usd=round(exp_bal, 4),
            frontier_cost_usd=round(exp_fro, 4),
        ),
        PollingRow(
            strategy="Event Stream (SSE)",
            poll_turns=0,
            wasted_tokens=sse_wasted,
            detect_delay_s=0.4,
            main_slot_hold_s=0.8,
            balanced_cost_usd=round(sse_bal, 4),
            frontier_cost_usd=round(sse_fro, 4),
        ),
    ]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = min(len(sorted_vals) - 1, int(math.ceil(pct * len(sorted_vals)) - 1))
    return sorted_vals[max(0, pos)]


def _run_single_queue_policy(
    arrivals: list[tuple[float, bool, float]],
    workers: int,
    label: str,
    rate: float,
    max_q: int | None,
    dual_lane: bool,
) -> BackpressureRow:
    """Run one discrete-event queuing policy over a fixed arrival stream."""
    fast_workers = 3 if dual_lane else 0
    shared_workers = workers - fast_workers
    fast_free = [0.0] * fast_workers
    shared_free = [0.0] * shared_workers
    heapq.heapify(fast_free)
    heapq.heapify(shared_free)

    q_short: list[tuple[float, float]] = []
    q_heavy: list[tuple[float, float]] = []
    q_fifo: list[tuple[float, bool, float]] = []

    short_waits: list[float] = []
    all_waits: list[float] = []
    rejected = 0
    max_depth = 0

    def _drain_until(now: float) -> None:
        if dual_lane:
            while q_short and fast_free[0] <= now:
                free_t = heapq.heappop(fast_free)
                arr_t, dur = q_short.pop(0)
                start_t = max(arr_t, free_t)
                wait = start_t - arr_t
                short_waits.append(wait)
                all_waits.append(wait)
                heapq.heappush(fast_free, start_t + dur)
            while (q_short or q_heavy) and shared_free[0] <= now:
                free_t = heapq.heappop(shared_free)
                if q_short and (not q_heavy or q_short[0][0] <= free_t):
                    arr_t, dur = q_short.pop(0)
                    start_t = max(arr_t, free_t)
                    wait = start_t - arr_t
                    short_waits.append(wait)
                    all_waits.append(wait)
                    heapq.heappush(shared_free, start_t + dur)
                else:
                    arr_t, dur = q_heavy.pop(0)
                    start_t = max(arr_t, free_t)
                    wait = start_t - arr_t
                    all_waits.append(wait)
                    heapq.heappush(shared_free, start_t + dur)
        else:
            while q_fifo and shared_free[0] <= now:
                free_t = heapq.heappop(shared_free)
                arr_t, is_s, dur = q_fifo.pop(0)
                start_t = max(arr_t, free_t)
                wait = start_t - arr_t
                if is_s:
                    short_waits.append(wait)
                all_waits.append(wait)
                heapq.heappush(shared_free, start_t + dur)

    for arr_t, is_short, dur in arrivals:
        _drain_until(arr_t)
        cur_depth = (len(q_short) + len(q_heavy)) if dual_lane else len(q_fifo)
        if max_q is not None and cur_depth >= max_q:
            if dual_lane and is_short and q_heavy:
                q_heavy.pop()
                rejected += 1
            else:
                rejected += 1
                continue
        if dual_lane:
            if is_short:
                q_short.append((arr_t, dur))
            else:
                q_heavy.append((arr_t, dur))
            max_depth = max(max_depth, len(q_short) + len(q_heavy))
        else:
            q_fifo.append((arr_t, is_short, dur))
            max_depth = max(max_depth, len(q_fifo))
        _drain_until(arr_t)

    _drain_until(1e9)
    short_waits.sort()
    all_waits.sort()
    total = len(arrivals)
    return BackpressureRow(
        policy=label,
        arrival_per_min=rate,
        completed=len(all_waits),
        rejected_pct=round(rejected / total * 100.0, 1) if total else 0.0,
        short_p50_s=round(_percentile(short_waits, 0.50), 1),
        short_p99_s=round(_percentile(short_waits, 0.99), 1),
        overall_p99_s=round(_percentile(all_waits, 0.99), 1),
        max_queue_depth=max_depth,
    )


def simulate_queue_backpressure(
    workers: int = 8,
    horizon_s: float = 1800.0,
    seed: int = 1302,
) -> list[BackpressureRow]:
    """Discrete-event simulation of 3 queuing policies under mixed short + heavy tasks."""
    # Workload mix: 70% short tasks (~12s), 30% heavy build/eval tasks (~90s).
    # Mean service time = 0.7*12 + 0.3*90 = 35.4s.
    # 8 workers capacity = 8 * 60 / 35.4 = 13.56 tasks/min.
    rates = [8.0, 12.0, 16.0]
    policies = [
        ("Unbounded FIFO", None, False),
        ("Bounded Drop-Tail (Q=24)", 24, False),
        ("Dual-Lane Priority (Q=24)", 24, True),
    ]
    rows: list[BackpressureRow] = []

    for rate in rates:
        rng = random.Random(seed + int(rate * 100))
        arrivals: list[tuple[float, bool, float]] = []
        t = 0.0
        lam = rate / 60.0
        while t < horizon_s:
            t += rng.expovariate(lam)
            if t >= horizon_s:
                break
            is_short = rng.random() < 0.70
            dur = rng.gauss(12.0, 2.5) if is_short else rng.gauss(90.0, 18.0)
            dur = max(3.0, dur)
            arrivals.append((t, is_short, dur))

        for label, max_q, dual_lane in policies:
            rows.append(
                _run_single_queue_policy(arrivals, workers, label, rate, max_q, dual_lane)
            )

    return rows


def simulate_timeout_governance(
    n_tasks: int = 200,
    seed: int = 1303,
) -> list[TimeoutRow]:
    """Compare 3 timeout designs across normal, slow-progress, deadlock, and throttled tasks."""
    rng = random.Random(seed)
    # Task profiles:
    # 60% normal (20-120s, heartbeat every 4s)
    # 20% valid long build (150-360s, heartbeat every 8s)
    # 12% silent deadlock (hangs at 15-80s, heartbeat stops completely)
    # 8% transient upstream stall (one 55s step stall, then recovers if retried)
    tasks: list[tuple[str, float, float, float]] = []
    for _ in range(n_tasks):
        u = rng.random()
        if u < 0.60:
            dur = rng.uniform(20.0, 120.0)
            tasks.append(("normal", dur, 4.0, 0.0))
        elif u < 0.80:
            dur = rng.uniform(150.0, 360.0)
            tasks.append(("long_valid", dur, 8.0, 0.0))
        elif u < 0.92:
            hang_at = rng.uniform(15.0, 80.0)
            tasks.append(("deadlock", hang_at, 9999.0, hang_at))
        else:
            dur = rng.uniform(90.0, 180.0)
            tasks.append(("step_stall", dur, 55.0, 0.0))

    policies = [
        ("Coarse Global (600s)", 600.0, None, None, False),
        ("Aggressive Hard (60s)", 60.0, None, None, False),
        ("3-Tier (Step45/HB15/TTL420)", 420.0, 15.0, 45.0, True),
    ]
    rows: list[TimeoutRow] = []

    for label, global_ttl, hb_ttl, step_ttl, graceful_cancel in policies:
        valid_total = 0
        false_kills = 0
        deadlock_detects: list[float] = []
        useful_s = 0.0
        wasted_s = 0.0
        zombies = 0

        for kind, dur, hb_gap, hang_at in tasks:
            if kind in ("normal", "long_valid"):
                valid_total += 1
                if dur > global_ttl:
                    false_kills += 1
                    wasted_s += global_ttl
                    if not graceful_cancel:
                        zombies += 1
                else:
                    useful_s += dur
            elif kind == "deadlock":
                if hb_ttl is not None:
                    detect = hb_ttl
                    # Graceful SIGTERM + 10s SIGKILL cleans up process group
                    wasted_s += hang_at + detect + (2.0 if graceful_cancel else 0.0)
                    deadlock_detects.append(detect)
                else:
                    detect = max(0.0, global_ttl - hang_at)
                    wasted_s += global_ttl
                    deadlock_detects.append(detect)
                    zombies += 1
            else:
                # step_stall: a single tool step stalls for 55s
                valid_total += 1
                if step_ttl is not None:
                    # Step timeout triggers retry of that step (recovers in +12s) without killing task
                    useful_s += dur
                    wasted_s += step_ttl
                elif dur + 55.0 > global_ttl:
                    false_kills += 1
                    wasted_s += global_ttl
                    zombies += 1
                else:
                    useful_s += dur
                    wasted_s += 55.0

        total_compute = useful_s + wasted_s
        rows.append(
            TimeoutRow(
                policy=label,
                total_tasks=n_tasks,
                false_kill_pct=round(false_kills / valid_total * 100.0, 1),
                deadlock_mttd_s=round(sum(deadlock_detects) / len(deadlock_detects), 1),
                wasted_compute_pct=round(wasted_s / total_compute * 100.0, 1),
                zombie_leak_pct=round(zombies / n_tasks * 100.0, 1),
            )
        )

    return rows


def simulate_crash_recovery(
    crash_at_s: int = 180,
) -> list[RecoveryRow]:
    """Compare crash recovery cost and side-effect safety when a worker dies at t=180s."""
    # Task has 4 stages: [0-60s fetch/plan, 60-140s build, 140-220s integration test, 220-300s deploy/report]
    # Stage 1 & 2 each trigger 1 external side effect (PR comment + artifact upload).
    # Worker dies at t=180s (halfway through Stage 3).
    balanced = MODEL_TIERS["balanced"]

    # 1. No checkpoint: wait 600s global timeout or 60s health probe, redo all 180s + 2 duplicate side effects
    no_ckpt_tok = 42_000
    no_ckpt_cost = balanced.turn_cost_usd(no_ckpt_tok, 8_000, 3_600)

    # 2. Stage checkpoint + 15s lease expiry: resume at Stage 3 (t=140s), redo 40s, 1 duplicate side effect if non-idempotent
    stage_tok = 11_500
    stage_cost = balanced.turn_cost_usd(stage_tok, 8_000, 950)

    # 3. Event-log replay + idempotency key + 15s lease: resume from exact last event at t=172s, 0 duplicate side effects
    idem_tok = 3_200
    idem_cost = balanced.turn_cost_usd(idem_tok, 2_600, 280)

    return [
        RecoveryRow(
            strategy="No Checkpoint (Full Rerun)",
            crash_at_s=crash_at_s,
            recovery_time_s=240.0,  # 60s detect + 180s redo
            duplicate_side_effects=2,
            rework_tokens=no_ckpt_tok,
            rework_cost_usd=round(no_ckpt_cost, 4),
        ),
        RecoveryRow(
            strategy="Stage Checkpoint + Lease",
            crash_at_s=crash_at_s,
            recovery_time_s=55.0,  # 15s lease + 40s redo stage 3
            duplicate_side_effects=1,
            rework_tokens=stage_tok,
            rework_cost_usd=round(stage_cost, 4),
        ),
        RecoveryRow(
            strategy="Event Log + Idempotency Key",
            crash_at_s=crash_at_s,
            recovery_time_s=23.0,  # 15s lease + 8s replay tail
            duplicate_side_effects=0,
            rework_tokens=idem_tok,
            rework_cost_usd=round(idem_cost, 4),
        ),
    ]


def _print_polling() -> None:
    print("=== Scenario 1: Notification & Polling Overhead (300s Background Task) ===")
    print(
        f"{'Strategy':<24} {'Polls':>6} {'WastedTok':>10} {'Detect(s)':>10} "
        f"{'SlotHold(s)':>12} {'Bal($)':>9} {'Fro($)':>9}"
    )
    for r in simulate_polling_strategies():
        print(
            f"{r.strategy:<24} {r.poll_turns:>6d} {r.wasted_tokens:>10,d} "
            f"{r.detect_delay_s:>10.1f} {r.main_slot_hold_s:>12.1f} "
            f"{r.balanced_cost_usd:>9.4f} {r.frontier_cost_usd:>9.4f}"
        )
    print()


def _print_backpressure() -> None:
    print("=== Scenario 2: Queue Backpressure & Dual-Lane Isolation (8 Workers, 30m Window) ===")
    print(
        f"{'Policy':<28} {'Rate/m':>7} {'Done':>6} {'Rej%':>6} "
        f"{'ShortP50':>9} {'ShortP99':>9} {'AllP99':>9} {'MaxQ':>6}"
    )
    for r in simulate_queue_backpressure():
        print(
            f"{r.policy:<28} {r.arrival_per_min:>7.1f} {r.completed:>6d} {r.rejected_pct:>5.1f}% "
            f"{r.short_p50_s:>8.1f}s {r.short_p99_s:>8.1f}s {r.overall_p99_s:>8.1f}s "
            f"{r.max_queue_depth:>6d}"
        )
    print()


def _print_timeout() -> None:
    print("=== Scenario 3: Three-Tier Timeout & Heartbeat Lease (200 Mixed Tasks) ===")
    print(
        f"{'Policy':<30} {'FalseKill%':>11} {'DeadlockMTTD':>13} "
        f"{'WastedComp%':>12} {'ZombieLeak%':>12}"
    )
    for r in simulate_timeout_governance():
        print(
            f"{r.policy:<30} {r.false_kill_pct:>10.1f}% {r.deadlock_mttd_s:>12.1f}s "
            f"{r.wasted_compute_pct:>11.1f}% {r.zombie_leak_pct:>11.1f}%"
        )
    print()


def _print_recovery() -> None:
    print("=== Scenario 4: Worker Crash Recovery at t=180s ===")
    print(
        f"{'Strategy':<30} {'Recov(s)':>9} {'DupEffects':>11} "
        f"{'ReworkTok':>10} {'Cost($)':>9}"
    )
    for r in simulate_crash_recovery():
        print(
            f"{r.strategy:<30} {r.recovery_time_s:>9.1f} {r.duplicate_side_effects:>11d} "
            f"{r.rework_tokens:>10,d} {r.rework_cost_usd:>9.4f}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-13 async long-task scheduling simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "polling", "backpressure", "timeout", "recovery"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "polling"):
        _print_polling()
    if args.scenario in ("all", "backpressure"):
        _print_backpressure()
    if args.scenario in ("all", "timeout"):
        _print_timeout()
    if args.scenario in ("all", "recovery"):
        _print_recovery()
    return 0


if __name__ == "__main__":
    sys.exit(main())
