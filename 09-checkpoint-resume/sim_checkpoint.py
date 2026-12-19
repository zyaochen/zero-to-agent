"""Deterministic simulator for AGT-09: Checkpoint, Event Log Replay, and Process Handover.

Pure Python 3.10+ standard library; shares model pricing and latency baselines
from common/agent_specs.py.

Usage:
    python3 sim_checkpoint.py --scenario all
    python3 sim_checkpoint.py --scenario storage
    python3 sim_checkpoint.py --scenario crash_cost
    python3 sim_checkpoint.py --scenario idempotency
    python3 sim_checkpoint.py --scenario handover
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, ModelTier


@dataclass(frozen=True)
class StorageMetrics:
    strategy: str
    turns: int
    total_written_mb: float
    peak_write_kb: float
    max_replay_steps: int
    cold_recovery_ms: float


@dataclass(frozen=True)
class CrashCostMetrics:
    tier: str
    policy: str
    total_cost_usd: float
    wasted_cost_usd: float
    total_wall_s: float
    recovery_overhead_s: float
    reexecuted_tools: int


@dataclass(frozen=True)
class IdempotencyMetrics:
    policy: str
    trials: int
    duplicate_side_effects: int
    non_idempotent_corruptions: int
    phantom_state_rate_pct: float
    safe_recovery_rate_pct: float


@dataclass(frozen=True)
class HandoverMetrics:
    pause_s: float
    mode: str
    takeover_triggered: bool
    mttr_s: float
    stale_writes_committed: int
    split_brain_prevented: bool


def simulate_storage_strategy(
    strategy: str,
    turns: int,
    base_kb: float = 24.0,
    delta_kb: float = 7.2,
    snap_compress: float = 0.75,
) -> StorageMetrics:
    """Compute write amplification and cold recovery latency for persistence strategies."""
    if turns <= 0:
        raise ValueError("turns must be positive")

    total_written_kb = 0.0
    peak_write_kb = 0.0
    last_snap_kb = 0.0
    last_snap_turn = 0

    if strategy == "full_snapshot":
        snap_interval = 1
        append_events = False
    elif strategy == "pure_event_log":
        snap_interval = 0
        append_events = True
    elif strategy == "hybrid_k10":
        snap_interval = 10
        append_events = True
    elif strategy == "hybrid_k25":
        snap_interval = 25
        append_events = True
    else:
        raise ValueError(f"unknown storage strategy: {strategy}")

    for t in range(1, turns + 1):
        state_kb = base_kb + t * delta_kb
        step_write = 0.0
        if append_events:
            step_write += delta_kb * 1.05
        if snap_interval > 0 and (t % snap_interval == 0):
            snap_kb = state_kb * snap_compress
            step_write += snap_kb
            last_snap_kb = snap_kb
            last_snap_turn = t
        total_written_kb += step_write
        peak_write_kb = max(peak_write_kb, step_write)

    # Worst-case recovery occurs right before the next snapshot boundary.
    if snap_interval == 0:
        max_replay_steps = turns
        snap_load_ms = 0.0
    elif snap_interval == 1:
        max_replay_steps = 0
        snap_load_ms = 12.0 + 0.04 * last_snap_kb
    else:
        max_replay_steps = min(turns, snap_interval - 1)
        snap_load_ms = (
            12.0 + 0.04 * last_snap_kb if last_snap_turn > 0 else 0.0
        )

    replay_ms = max_replay_steps * 1.8
    cold_recovery_ms = snap_load_ms + replay_ms

    return StorageMetrics(
        strategy=strategy,
        turns=turns,
        total_written_mb=round(total_written_kb / 1024.0, 2),
        peak_write_kb=round(peak_write_kb, 1),
        max_replay_steps=max_replay_steps,
        cold_recovery_ms=round(cold_recovery_ms, 1),
    )


def run_storage_scenario() -> list[StorageMetrics]:
    """Compare full snapshot, pure event log, and hybrid checkpoints across horizons."""
    results: list[StorageMetrics] = []
    for turns in (20, 50, 100, 200):
        for strategy in ("full_snapshot", "pure_event_log", "hybrid_k10", "hybrid_k25"):
            results.append(simulate_storage_strategy(strategy=strategy, turns=turns))
    return results


def _run_turns_cost_and_wall(
    tier: ModelTier,
    start_turn: int,
    end_turn: int,
    base_tokens: int,
    delta_tokens: int,
    output_tokens: int,
    tool_s: float,
    first_turn_cold: bool,
) -> tuple[float, float]:
    """Return (cost_usd, wall_s) for turns [start_turn, end_turn] inclusive."""
    total_cost = 0.0
    total_wall = 0.0
    for t in range(start_turn, end_turn + 1):
        prompt_tok = base_tokens + (t - 1) * delta_tokens
        if t == start_turn and first_turn_cold:
            cached = 0
        else:
            cached = max(0, prompt_tok - delta_tokens)
        total_cost += tier.turn_cost_usd(prompt_tok, cached, output_tokens)
        llm_s = tier.turn_latency_ms(prompt_tok, cached, output_tokens) / 1000.0
        total_wall += llm_s + tool_s
    return total_cost, total_wall


def simulate_crash_recovery(
    tier_key: str,
    policy: str,
    total_turns: int = 60,
    crash_turn: int = 40,
    base_tokens: int = 6_000,
    delta_tokens: int = 1_800,
    output_tokens: int = 450,
    tool_s: float = 1.60,
) -> CrashCostMetrics:
    """Calculate total and wasted cost/wall time when an agent crashes at crash_turn."""
    tier = MODEL_TIERS[tier_key]
    # Cost & wall time already spent before the crash (turns 1..crash_turn).
    pre_cost, pre_wall = _run_turns_cost_and_wall(
        tier, 1, crash_turn, base_tokens, delta_tokens, output_tokens, tool_s, first_turn_cold=True
    )
    # Ideal remaining turns (crash_turn+1..total_turns) with warm KV cache.
    ideal_rem_cost, ideal_rem_wall = _run_turns_cost_and_wall(
        tier,
        crash_turn + 1,
        total_turns,
        base_tokens,
        delta_tokens,
        output_tokens,
        tool_s,
        first_turn_cold=False,
    )
    ideal_total_cost = pre_cost + ideal_rem_cost
    ideal_total_wall = pre_wall + ideal_rem_wall

    if policy == "restart_zero":
        # Restart everything from turn 1.
        rerun_cost, rerun_wall = _run_turns_cost_and_wall(
            tier, 1, total_turns, base_tokens, delta_tokens, output_tokens, tool_s, first_turn_cold=True
        )
        total_cost = pre_cost + rerun_cost
        total_wall = pre_wall + rerun_wall + 2.0
        reexecuted_tools = crash_turn
    elif policy == "log_no_tool_cache":
        # Replay skips LLM decoding for 1..crash_turn, but must re-run all external tools.
        replay_tool_wall = crash_turn * tool_s + 0.5
        rem_cost, rem_wall = _run_turns_cost_and_wall(
            tier,
            crash_turn + 1,
            total_turns,
            base_tokens,
            delta_tokens,
            output_tokens,
            tool_s,
            first_turn_cold=True,
        )
        total_cost = pre_cost + rem_cost
        total_wall = pre_wall + replay_tool_wall + rem_wall
        reexecuted_tools = crash_turn
    elif policy == "resume_cold_kv":
        # Checkpoint + tool result cache loaded in 0.05s, but KV prefix cache expired.
        rem_cost, rem_wall = _run_turns_cost_and_wall(
            tier,
            crash_turn + 1,
            total_turns,
            base_tokens,
            delta_tokens,
            output_tokens,
            tool_s,
            first_turn_cold=True,
        )
        total_cost = pre_cost + rem_cost
        total_wall = pre_wall + 0.05 + rem_wall
        reexecuted_tools = 0
    elif policy == "resume_warm_kv":
        # Checkpoint loaded within prefix TTL; zero duplicate tools and minimal prefill.
        total_cost = ideal_total_cost
        total_wall = ideal_total_wall + 0.05
        reexecuted_tools = 0
    else:
        raise ValueError(f"unknown crash recovery policy: {policy}")

    return CrashCostMetrics(
        tier=tier_key,
        policy=policy,
        total_cost_usd=round(total_cost, 4),
        wasted_cost_usd=round(max(0.0, total_cost - ideal_total_cost), 4),
        total_wall_s=round(total_wall, 2),
        recovery_overhead_s=round(max(0.0, total_wall - ideal_total_wall), 2),
        reexecuted_tools=reexecuted_tools,
    )


def run_crash_cost_scenario() -> list[CrashCostMetrics]:
    """Evaluate crash recovery overhead across two model tiers and four policies."""
    results: list[CrashCostMetrics] = []
    for tier_key in ("frontier", "balanced"):
        for policy in ("restart_zero", "log_no_tool_cache", "resume_cold_kv", "resume_warm_kv"):
            results.append(simulate_crash_recovery(tier_key=tier_key, policy=policy))
    return results


def make_idempotency_key(run_id: str, step: int, tool_name: str, args_digest: str) -> str:
    """Deterministic SHA-256 idempotency token for an external tool invocation."""
    payload = f"{run_id}:{step}:{tool_name}:{args_digest}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def simulate_idempotency(
    policy: str,
    trials: int = 200,
    seed: int = 42,
) -> IdempotencyMetrics:
    """Monte Carlo audit of duplicate side effects under crash/timeout/split-brain faults.

    Each 30-step trajectory contains:
    - 14 read-only calls (index 0..13)
    - 10 idempotent writes (index 14..23)
    - 6 non-idempotent external mutations (index 24..29)
    """
    if policy not in ("naive_retry", "memory_dedup", "wal_intent_token"):
        raise ValueError(f"unknown idempotency policy: {policy}")

    rng = random.Random(seed)
    step_kinds = ["read"] * 14 + ["idempotent_write"] * 10 + ["non_idempotent_write"] * 6

    dup_side_effects = 0
    non_idem_corruptions = 0
    phantom_runs = 0
    safe_runs = 0

    for trial in range(trials):
        run_id = f"run-{trial:04d}"
        mem_cache: set[str] = set()
        wal_committed: set[str] = set()
        remote_idem_store: set[str] = set()
        run_had_corruption = False
        run_had_phantom = False

        for step_idx, kind in enumerate(step_kinds):
            key = make_idempotency_key(run_id, step_idx, f"tool_{kind}", f"arg_{step_idx}")
            fault_roll = rng.random()
            # Fault types:
            # [0.00, 0.04): crash after remote execution before local state save
            # [0.04, 0.07): network timeout after remote execution
            # [0.07, 0.08): overlapping split-brain retry from standby worker
            if fault_roll >= 0.08:
                wal_committed.add(key)
                mem_cache.add(key)
                continue

            is_crash = fault_roll < 0.04
            is_timeout = 0.04 <= fault_roll < 0.07
            is_split = fault_roll >= 0.07

            # First execution succeeded remotely.
            remote_idem_store.add(key)
            if is_timeout:
                mem_cache.add(key)

            # Recovery attempt happens after fault.
            if is_crash:
                mem_cache.clear()  # Process crash wipes in-memory deduplication table.

            if policy == "naive_retry":
                # Always re-executes without checking remote idempotency token.
                if kind != "read":
                    dup_side_effects += 1
                if kind == "non_idempotent_write":
                    non_idem_corruptions += 1
                    run_had_corruption = True
                if is_split or (is_crash and kind != "read"):
                    run_had_phantom = True
            elif policy == "memory_dedup":
                # Protects in-process timeouts; fails on crash or standby split-brain.
                if key not in mem_cache or is_split:
                    if kind != "read":
                        dup_side_effects += 1
                    if kind == "non_idempotent_write":
                        non_idem_corruptions += 1
                        run_had_corruption = True
                    if is_split or (is_crash and kind != "read"):
                        run_had_phantom = True
                else:
                    wal_committed.add(key)
            else:
                # wal_intent_token: pre-write intent + deterministic key + fencing token.
                # Remote gateway replays cached result on matching idempotency key.
                if key in remote_idem_store:
                    wal_committed.add(key)
                else:
                    remote_idem_store.add(key)
                    wal_committed.add(key)

        if run_had_phantom:
            phantom_runs += 1
        if not run_had_corruption and not run_had_phantom:
            safe_runs += 1

    return IdempotencyMetrics(
        policy=policy,
        trials=trials,
        duplicate_side_effects=dup_side_effects,
        non_idempotent_corruptions=non_idem_corruptions,
        phantom_state_rate_pct=round(phantom_runs / trials * 100.0, 2),
        safe_recovery_rate_pct=round(safe_runs / trials * 100.0, 2),
    )


def run_idempotency_scenario() -> list[IdempotencyMetrics]:
    """Compare three retry and deduplication architectures under injected faults."""
    return [
        simulate_idempotency(policy)
        for policy in ("naive_retry", "memory_dedup", "wal_intent_token")
    ]


def simulate_handover(
    pause_s: float,
    mode: str,
    lease_ttl_s: float = 15.0,
    heartbeat_s: float = 5.0,
    scan_s: float = 3.0,
    load_s: float = 0.08,
) -> HandoverMetrics:
    """Model worker lease expiration, standby takeover latency, and stale write fencing."""
    if mode not in ("no_fencing", "epoch_fencing"):
        raise ValueError(f"unknown handover mode: {mode}")

    # Assume last heartbeat succeeded right before the pause started.
    takeover_triggered = pause_s > lease_ttl_s
    if not takeover_triggered:
        # Original worker resumes before lease expiry; no standby takeover needed.
        return HandoverMetrics(
            pause_s=pause_s,
            mode=mode,
            takeover_triggered=False,
            mttr_s=round(pause_s, 2),
            stale_writes_committed=0,
            split_brain_prevented=True,
        )

    # Standby detects expiry on next scan tick after lease_ttl_s + load checkpoint.
    mttr_s = lease_ttl_s + scan_s + load_s
    # When the paused worker wakes up after pause_s, it tries to flush 2 buffered events.
    if mode == "no_fencing":
        stale_writes = 2
        prevented = False
    else:
        # Monotonic epoch fence rejects stale epoch writes at storage CAS boundary.
        stale_writes = 0
        prevented = True

    return HandoverMetrics(
        pause_s=pause_s,
        mode=mode,
        takeover_triggered=True,
        mttr_s=round(mttr_s, 2),
        stale_writes_committed=stale_writes,
        split_brain_prevented=prevented,
    )


def run_handover_scenario() -> list[HandoverMetrics]:
    """Evaluate process takeover behavior across pause durations with/without epoch fencing."""
    results: list[HandoverMetrics] = []
    for pause_s in (2.0, 8.0, 18.0, 35.0):
        for mode in ("no_fencing", "epoch_fencing"):
            results.append(simulate_handover(pause_s=pause_s, mode=mode))
    return results


def _print_storage(rows: list[StorageMetrics]) -> None:
    print("\n=== Scenario 1: Persistence Storage & Cold Recovery (storage) ===")
    print(
        f"{'Turns':>5} | {'Strategy':<15} | {'Total MB':>8} | {'Peak KiB':>8} | "
        f"{'Max Replay':>10} | {'Recover ms':>10}"
    )
    print("-" * 70)
    for r in rows:
        print(
            f"{r.turns:>5} | {r.strategy:<15} | {r.total_written_mb:>8.2f} | "
            f"{r.peak_write_kb:>8.1f} | {r.max_replay_steps:>10} | {r.cold_recovery_ms:>10.1f}"
        )


def _print_crash_cost(rows: list[CrashCostMetrics]) -> None:
    print("\n=== Scenario 2: Turn-40 Crash Recovery Cost & Latency (crash_cost) ===")
    print(
        f"{'Tier':<10} | {'Policy':<18} | {'Total $':>8} | {'Wasted $':>8} | "
        f"{'Wall s':>8} | {'Extra s':>8} | {'Re-Tools':>8}"
    )
    print("-" * 82)
    for r in rows:
        print(
            f"{r.tier:<10} | {r.policy:<18} | {r.total_cost_usd:>8.4f} | "
            f"{r.wasted_cost_usd:>8.4f} | {r.total_wall_s:>8.2f} | "
            f"{r.recovery_overhead_s:>8.2f} | {r.reexecuted_tools:>8}"
        )


def _print_idempotency(rows: list[IdempotencyMetrics]) -> None:
    print("\n=== Scenario 3: Side-Effect Idempotency Audit (idempotency) ===")
    print(
        f"{'Policy':<18} | {'Trials':>6} | {'Dup Effects':>11} | {'Corruptions':>11} | "
        f"{'Phantom %':>9} | {'Safe Rec %':>10}"
    )
    print("-" * 80)
    for r in rows:
        print(
            f"{r.policy:<18} | {r.trials:>6} | {r.duplicate_side_effects:>11} | "
            f"{r.non_idempotent_corruptions:>11} | {r.phantom_state_rate_pct:>8.2f}% | "
            f"{r.safe_recovery_rate_pct:>9.2f}%"
        )


def _print_handover(rows: list[HandoverMetrics]) -> None:
    print("\n=== Scenario 4: Lease Handover & Epoch Fencing (handover) ===")
    print(
        f"{'Pause s':>7} | {'Mode':<14} | {'Takeover':<8} | {'MTTR s':>7} | "
        f"{'Stale Writes':>12} | {'Safe':<5}"
    )
    print("-" * 68)
    for r in rows:
        print(
            f"{r.pause_s:>7.1f} | {r.mode:<14} | {r.takeover_triggered!s:<8} | "
            f"{r.mttr_s:>7.2f} | {r.stale_writes_committed:>12} | "
            f"{r.split_brain_prevented!s:<5}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-09 checkpoint and resume simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "storage", "crash_cost", "idempotency", "handover"),
        default="all",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "storage"):
        _print_storage(run_storage_scenario())
    if args.scenario in ("all", "crash_cost"):
        _print_crash_cost(run_crash_cost_scenario())
    if args.scenario in ("all", "idempotency"):
        _print_idempotency(run_idempotency_scenario())
    if args.scenario in ("all", "handover"):
        _print_handover(run_handover_scenario())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
