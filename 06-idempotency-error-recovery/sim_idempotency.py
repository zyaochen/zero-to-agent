#!/usr/bin/env python3
"""Idempotent tool invocation and error-recovery state machine simulator (AGT-06).

Pure Python 3.10+ standard library. Uses shared model tier pricing from
``common/agent_specs.py`` so retry overhead and LLM self-repair costs align
with the rest of zero-to-agent.

Scenarios:
  dedup          Duplicate side effects under timeout-after-commit & idempotency ledgers
  backoff        Retry storm amplification across 4 backoff & retry-budget policies
  saga           Multi-step write-chain rollback, Saga compensation, and dirty-state residue
  error-routing  Raw traceback to LLM vs typed error-recovery state machine cost
  all            Run all four scenarios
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
class DedupRow:
    """Duplicate execution and state corruption metrics under ambiguous timeouts."""

    policy: str
    ambig_timeout_pct: float
    total_requests: int
    effective_success_pct: float
    duplicate_execs: int
    duplicate_rate_pct: float
    conflict_caught: int


@dataclass(frozen=True)
class BackoffRow:
    """Retry storm peak amplification and recovery metrics during a 5s downstream outage."""

    policy: str
    peak_rps: float
    peak_amplification: float
    recovery_time_s: float
    goodput_pct: float
    wasted_retries: int


@dataclass(frozen=True)
class SagaRow:
    """Outcome distribution across 5,000 multi-step write tool chains."""

    strategy: str
    clean_commit_pct: float
    clean_rollback_pct: float
    dirty_residue_pct: float
    dlq_reconcile_pct: float
    avg_steps_executed: float


@dataclass(frozen=True)
class ErrorRoutingRow:
    """LLM self-repair turns, token waste, and loop rate per 1,000 tool failures."""

    handler: str
    avg_llm_repair_turns: float
    resolution_rate_pct: float
    infinite_loop_pct: float
    repair_cost_per_1k_usd: float
    avg_recovery_ms: float


class IdempotencyLedger:
    """Atomic in-memory reference model of a server-side idempotency ledger."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], tuple[str, str, dict[str, object]]] = {}

    @staticmethod
    def payload_digest(payload: str) -> str:
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def execute(
        self,
        tenant_id: str,
        idempotency_key: str,
        payload: str,
        effect_fn: object,
    ) -> tuple[str, dict[str, object]]:
        """Return (status, result): EXECUTED, REPLAYED, or CONFLICT."""
        key = (tenant_id, idempotency_key)
        digest = self.payload_digest(payload)
        existing = self._records.get(key)
        if existing is not None:
            saved_digest, state, saved_res = existing
            if saved_digest != digest:
                return ("CONFLICT", {"error": "payload_hash_mismatch"})
            if state == "COMMITTED":
                return ("REPLAYED", saved_res)
        # Execute side effect exactly once and commit atomically.
        res = effect_fn() if callable(effect_fn) else {"ok": True}
        self._records[key] = (digest, "COMMITTED", res)
        return ("EXECUTED", res)


def simulate_dedup(
    requests: int = 10_000,
    max_retries: int = 3,
    seed: int = 202606,
) -> list[DedupRow]:
    """Scenario 1: Measure duplicate side effects under timeout-after-commit failures."""
    # Pre-commit transport drop: 4%; post-commit ambiguous timeout: swept at 2% and 5%.
    pre_drop = 0.04
    worker_crash_on_retry = 0.12
    payload_mutation_prob = 0.015

    configs = [
        ("无幂等键盲目重试 (p_ambig=2%)", "none", 0.02),
        ("无幂等键盲目重试 (p_ambig=5%)", "none", 0.05),
        ("仅客户端内存缓存 (p_ambig=5%)", "client_mem", 0.05),
        ("服务端原子幂等账本 (p_ambig=5%)", "server_ledger", 0.05),
    ]

    rows: list[DedupRow] = []
    for label, mode, p_ambig in configs:
        rng = random.Random(seed)
        succeeded = 0
        duplicates = 0
        conflicts = 0

        for idx in range(requests):
            ledger = IdempotencyLedger() if mode == "server_ledger" else None
            client_seen = False
            server_exec_count = 0
            acked = False
            base_payload = f"charge:order-{idx}:amount=199"

            max_attempts = max_retries + 1  # 1 initial attempt + max_retries retries
            for attempt in range(max_attempts):
                if acked:
                    break
                # On retries, LLM sometimes subtly mutates arguments if not locked by runtime.
                mutated = attempt > 0 and rng.random() < payload_mutation_prob
                payload = base_payload + ":retry_drift" if mutated else base_payload

                if mode == "client_mem" and client_seen and rng.random() >= worker_crash_on_retry:
                    acked = True
                    break

                # Simulate pre-commit transport error (safe to retry, no side effect yet).
                if rng.random() < pre_drop:
                    continue

                if mode == "server_ledger" and ledger is not None:
                    tx_id = f"tx-{idx}"

                    def _do_effect(tx: str = tx_id) -> dict[str, object]:
                        nonlocal server_exec_count
                        server_exec_count += 1
                        return {"tx": tx, "ok": True}

                    status, _ = ledger.execute("tenant-a", f"idem-{idx}", payload, _do_effect)
                    if status == "CONFLICT":
                        conflicts += 1
                        break
                else:
                    server_exec_count += 1

                # Side effect committed on server; now check if response timed out in transit.
                if rng.random() < p_ambig:
                    if mode == "client_mem":
                        # Client never received ack so client cache cannot mark committed;
                        # only partial local state may exist, simulating crash/timeout gap.
                        client_seen = False
                    continue

                acked = True
                client_seen = True

            if server_exec_count >= 1:
                succeeded += 1
            if server_exec_count > 1:
                duplicates += server_exec_count - 1

        rows.append(
            DedupRow(
                policy=label,
                ambig_timeout_pct=p_ambig * 100.0,
                total_requests=requests,
                effective_success_pct=(succeeded / requests) * 100.0,
                duplicate_execs=duplicates,
                duplicate_rate_pct=(duplicates / requests) * 100.0,
                conflict_caught=conflicts,
            )
        )
    return rows


def simulate_backoff(
    base_rps: float = 40.0,
    capacity_rps: float = 55.0,
    outage_start_s: int = 5,
    outage_end_s: int = 10,
    horizon_s: int = 35,
    max_retries: int = 4,
    seed: int = 202606,
) -> list[BackoffRow]:
    """Scenario 2: Discrete 1-second bucket retry storm simulation over a 5s outage."""
    policies = [
        ("立即重试 (Immediate)", "immediate"),
        ("固定间隔 2s (Fixed-2s)", "fixed"),
        ("指数退避无抖动 (Exp-NoJitter)", "exp_no_jitter"),
        ("全抖动 + 20%预算 (FullJitter+Budget)", "full_jitter_budget"),
    ]

    results: list[BackoffRow] = []
    for label, mode in policies:
        rng = random.Random(seed)
        # Queue of scheduled retries per second bucket: list of attempt indices.
        retry_buckets: dict[int, list[int]] = {s: [] for s in range(horizon_s + 20)}
        peak_rps = 0.0
        total_fresh = 0
        total_success = 0
        wasted_retries = 0
        recovery_s = float(horizon_s - outage_end_s)
        recovered = False

        for sec in range(horizon_s):
            fresh = int(base_rps)
            total_fresh += fresh
            scheduled_retries = retry_buckets.get(sec, [])

            if mode == "full_jitter_budget":
                # Cap retry volume to 20% of fresh traffic so downstream can drain cleanly.
                budget_cap = max(1, int(fresh * 0.20))
                admitted_retries = scheduled_retries[:budget_cap]
                wasted_retries += max(0, len(scheduled_retries) - budget_cap)
            else:
                admitted_retries = scheduled_retries

            total_load = fresh + len(admitted_retries)
            peak_rps = max(peak_rps, float(total_load))

            is_down = outage_start_s <= sec < outage_end_s
            if is_down:
                served = 0
            else:
                # When load exceeds capacity by >1.8x, overload degradation drops effective throughput.
                if total_load > capacity_rps * 1.8:
                    eff_cap = int(capacity_rps * 0.55)
                elif total_load > capacity_rps:
                    eff_cap = int(capacity_rps * 0.85)
                else:
                    eff_cap = int(capacity_rps)
                served = min(total_load, eff_cap)

            total_success += min(fresh, served) if total_load > 0 else 0
            # Approximate fraction of requests that fail this second.
            fail_ratio = 1.0 - (served / total_load) if total_load > 0 else 0.0

            if sec >= outage_end_s and not recovered and total_load <= capacity_rps and fail_ratio <= 0.02:
                recovery_s = float(sec - outage_end_s)
                recovered = True

            # Build list of failed attempts to reschedule.
            failed_fresh = round(fresh * fail_ratio)
            failed_retries = [a for a in admitted_retries if rng.random() < fail_ratio]
            wasted_retries += len(failed_retries)

            next_attempts = [1] * failed_fresh + [a + 1 for a in failed_retries if a < max_retries]
            for att in next_attempts:
                if mode == "immediate":
                    delay = 1
                elif mode == "fixed":
                    delay = 2
                elif mode == "exp_no_jitter":
                    delay = min(16, 2 ** (att - 1))
                else:
                    cap = min(16, 2**att)
                    delay = max(1, rng.randint(1, cap))
                target_sec = sec + delay
                if target_sec in retry_buckets:
                    retry_buckets[target_sec].append(att)

        # Goodput relative to non-outage fresh requests.
        deliverable_fresh = int(base_rps * (horizon_s - (outage_end_s - outage_start_s)))
        goodput = min(100.0, (total_success / max(1, deliverable_fresh)) * 100.0)
        results.append(
            BackoffRow(
                policy=label,
                peak_rps=peak_rps,
                peak_amplification=peak_rps / base_rps,
                recovery_time_s=recovery_s,
                goodput_pct=goodput,
                wasted_retries=wasted_retries,
            )
        )
    return results


def simulate_saga(
    workflows: int = 5_000,
    max_comp_attempts: int = 3,
    seed: int = 202606,
) -> list[SagaRow]:
    """Scenario 3: Simulate 5-step tool chain rollback & Saga compensation reliability."""
    # Steps: 0=Reserve(L1), 1=CreateOrder(L2), 2=Charge(L2), 3=Provision(L2), 4=SendEmail(L3)
    step_fail_probs = (0.015, 0.025, 0.045, 0.050, 0.010)
    comp_fail_prob = 0.14  # Compensation call transient failure probability during incident.

    strategies = [
        ("无回滚机制 (No-Rollback)", "none"),
        ("单次逆序补偿 (Best-Effort)", "best_effort"),
        ("持久化Saga + 死信对账 (Saga+DLQ)", "saga_dlq"),
    ]

    rows: list[SagaRow] = []
    for label, mode in strategies:
        rng = random.Random(seed)
        clean_commit = 0
        clean_rollback = 0
        dirty_residue = 0
        dlq_reconciled = 0
        total_steps = 0

        for _ in range(workflows):
            committed: list[int] = []
            failed_at = -1
            for step_idx, p_fail in enumerate(step_fail_probs):
                total_steps += 1
                if rng.random() < p_fail:
                    failed_at = step_idx
                    break
                committed.append(step_idx)

            if failed_at == -1:
                clean_commit += 1
                continue

            if not committed:
                # Failed on step 0 before any side effect was committed.
                clean_rollback += 1
                continue

            if mode == "none":
                dirty_residue += 1
            elif mode == "best_effort":
                # Reverse compensate each committed step once.
                all_comp_ok = True
                for _ in reversed(committed):
                    total_steps += 1
                    if rng.random() < comp_fail_prob:
                        all_comp_ok = False
                if all_comp_ok:
                    clean_rollback += 1
                else:
                    dirty_residue += 1
            else:
                # Saga + persistent outbox (max_comp_attempts total = 1 initial + max_comp_attempts-1 retries) + DLQ.
                # Note L3 (step 4) is placed last as pivot/commit-barrier so it never runs before failure.
                needed_dlq = False
                for _ in reversed(committed):
                    comp_ok = False
                    for _ in range(max_comp_attempts):
                        total_steps += 1
                        if rng.random() >= comp_fail_prob:
                            comp_ok = True
                            break
                    if not comp_ok:
                        needed_dlq = True
                if needed_dlq:
                    dlq_reconciled += 1
                else:
                    clean_rollback += 1

        rows.append(
            SagaRow(
                strategy=label,
                clean_commit_pct=(clean_commit / workflows) * 100.0,
                clean_rollback_pct=(clean_rollback / workflows) * 100.0,
                dirty_residue_pct=(dirty_residue / workflows) * 100.0,
                dlq_reconcile_pct=(dlq_reconciled / workflows) * 100.0,
                avg_steps_executed=total_steps / workflows,
            )
        )
    return rows


def simulate_error_routing(
    tier_name: str = "frontier",
    failed_calls: int = 1_000,
) -> list[ErrorRoutingRow]:
    """Scenario 4: Compare raw traceback passed to LLM vs typed error state machine."""
    tier: ModelTier = MODEL_TIERS[tier_name]
    # Failure mix across 1,000 tool failures:
    # 45% Transient-Transport (503/timeout)
    # 30% Validation-Schema (missing field / enum mismatch)
    # 15% Semantic-Precondition (stale version / resource conflict)
    # 10% Fatal-Auth-Quota (401/403/budget exhausted)
    mix = {
        "transient": int(failed_calls * 0.45),
        "validation": int(failed_calls * 0.30),
        "semantic": int(failed_calls * 0.15),
        "fatal": int(failed_calls * 0.10),
    }

    context_prefix = 18_000
    raw_trace_tokens = 1_400
    compact_error_tokens = 140
    out_tok = 320

    # Handler 1: Raw traceback dumped directly into LLM messages.
    raw_specs = {
        # (avg_turns, resolved_rate, loop_rate, avg_ms)
        "transient": (2.6, 0.78, 0.14, 5_400.0),
        "validation": (2.2, 0.84, 0.10, 4_200.0),
        "semantic": (3.4, 0.62, 0.24, 6_800.0),
        "fatal": (3.8, 0.00, 0.68, 7_500.0),
    }
    # Handler 2: Typed error state machine (runtime absorbs transient & fail-fasts fatal).
    typed_specs = {
        "transient": (0.0, 0.96, 0.00, 820.0),
        "validation": (1.1, 0.95, 0.01, 2_150.0),
        "semantic": (1.8, 0.88, 0.03, 3_600.0),
        "fatal": (0.0, 0.00, 0.00, 45.0),
    }

    results: list[ErrorRoutingRow] = []
    for label, specs, err_tok in (
        ("原始异常栈直灌 LLM (Raw-Traceback)", raw_specs, raw_trace_tokens),
        ("分层错误状态机分流 (Typed-StateMachine)", typed_specs, compact_error_tokens),
    ):
        total_turns = 0.0
        total_resolved = 0.0
        total_loops = 0.0
        total_cost = 0.0
        total_ms = 0.0
        recoverable_calls = failed_calls - mix["fatal"]

        for cat, count in mix.items():
            turns, res_rate, loop_rate, ms = specs[cat]
            total_turns += count * turns
            if cat != "fatal":
                total_resolved += count * res_rate
            total_loops += count * loop_rate
            total_ms += count * ms
            if turns > 0.0:
                per_turn_usd = tier.turn_cost_usd(
                    total_input_tokens=context_prefix + err_tok,
                    cached_tokens=context_prefix,
                    output_tokens=out_tok,
                )
                total_cost += count * turns * per_turn_usd

        results.append(
            ErrorRoutingRow(
                handler=label,
                avg_llm_repair_turns=total_turns / failed_calls,
                resolution_rate_pct=(total_resolved / max(1, recoverable_calls)) * 100.0,
                infinite_loop_pct=(total_loops / failed_calls) * 100.0,
                repair_cost_per_1k_usd=total_cost,
                avg_recovery_ms=total_ms / failed_calls,
            )
        )
    return results


def print_dedup(rows: list[DedupRow]) -> None:
    print("=== 场景 1：提交后超时场景下的重复副作用与幂等账本对比（10,000 次写调用，最多重试 3 次） ===")
    header = (
        f"{'幂等策略':<34}  {'有效成功率':>9}  {'重复执行数':>9}  {'重复副作用率':>11}  {'参数冲突拦截':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.policy:<34}  {r.effective_success_pct:>8.2f}%  {r.duplicate_execs:>9d}"
            f"  {r.duplicate_rate_pct:>10.2f}%  {r.conflict_caught:>11d}"
        )


def print_backoff(rows: list[BackoffRow]) -> None:
    print("\n=== 场景 2：下游 5 秒中断后的重试风暴与退避预算对比（基准 40 RPS，上限 55 RPS） ===")
    header = (
        f"{'退避策略':<38}  {'峰值RPS':>8}  {'放大倍数':>8}  {'恢复耗时(s)':>11}  {'有效吞吐':>8}  {'无效重试':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.policy:<38}  {r.peak_rps:>8.1f}  {r.peak_amplification:>7.2f}x"
            f"  {r.recovery_time_s:>11.1f}  {r.goodput_pct:>7.1f}%  {r.wasted_retries:>8d}"
        )


def print_saga(rows: list[SagaRow]) -> None:
    print("\n=== 场景 3：5 步写操作工具链回滚与 Saga 补偿账本（5,000 次工作流） ===")
    header = (
        f"{'回滚策略':<34}  {'完整提交':>8}  {'干净回滚':>8}  {'脏状态残留':>9}  {'死信对账':>8}  {'均值步数':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.strategy:<34}  {r.clean_commit_pct:>7.2f}%  {r.clean_rollback_pct:>7.2f}%"
            f"  {r.dirty_residue_pct:>8.2f}%  {r.dlq_reconcile_pct:>7.2f}%  {r.avg_steps_executed:>8.2f}"
        )


def print_error_routing(rows: list[ErrorRoutingRow]) -> None:
    print("\n=== 场景 4：1,000 次工具故障下的错误路由与 LLM 自愈成本对比（Frontier 档） ===")
    header = (
        f"{'错误处理方式':<38}  {'均值修复轮':>9}  {'可恢复解决率':>11}  {'死循环率':>8}  {'千次成本($)':>11}  {'均值耗时(ms)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.handler:<38}  {r.avg_llm_repair_turns:>9.2f}  {r.resolution_rate_pct:>10.1f}%"
            f"  {r.infinite_loop_pct:>7.1f}%  {r.repair_cost_per_1k_usd:>11.2f}  {r.avg_recovery_ms:>11.1f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Idempotent tool invocation and error-recovery simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "dedup", "backoff", "saga", "error-routing"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "dedup"):
        print_dedup(simulate_dedup())
    if args.scenario in ("all", "backoff"):
        print_backoff(simulate_backoff())
    if args.scenario in ("all", "saga"):
        print_saga(simulate_saga())
    if args.scenario in ("all", "error-routing"):
        print_error_routing(simulate_error_routing())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
