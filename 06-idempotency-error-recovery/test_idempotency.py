"""Unit tests for AGT-06 idempotent tool invocation and error-recovery simulator."""

from __future__ import annotations

import unittest

from sim_idempotency import (
    IdempotencyLedger,
    main,
    simulate_backoff,
    simulate_dedup,
    simulate_error_routing,
    simulate_saga,
)


class TestIdempotency(unittest.TestCase):
    def test_ledger_executes_once_and_replays_identical_payload(self) -> None:
        ledger = IdempotencyLedger()
        calls = 0

        def _effect() -> dict[str, object]:
            nonlocal calls
            calls += 1
            return {"order_id": "ord-1"}

        st1, res1 = ledger.execute("t1", "k1", "amount=100", _effect)
        st2, res2 = ledger.execute("t1", "k1", "amount=100", _effect)
        self.assertEqual(st1, "EXECUTED")
        self.assertEqual(st2, "REPLAYED")
        self.assertEqual(res1, res2)
        self.assertEqual(calls, 1)

    def test_ledger_rejects_same_key_with_mutated_payload(self) -> None:
        ledger = IdempotencyLedger()
        ledger.execute("t1", "k2", "amount=100", lambda: {"ok": True})
        status, res = ledger.execute("t1", "k2", "amount=999", lambda: {"ok": True})
        self.assertEqual(status, "CONFLICT")
        self.assertEqual(res["error"], "payload_hash_mismatch")

    def test_ledger_scopes_keys_by_tenant(self) -> None:
        ledger = IdempotencyLedger()
        st_a, _ = ledger.execute("tenant-a", "shared-key", "x=1", lambda: {"a": 1})
        st_b, _ = ledger.execute("tenant-b", "shared-key", "x=1", lambda: {"b": 2})
        self.assertEqual(st_a, "EXECUTED")
        self.assertEqual(st_b, "EXECUTED")

    def test_server_ledger_eliminates_duplicate_side_effects(self) -> None:
        rows = {r.policy: r for r in simulate_dedup(requests=4_000)}
        blind5 = rows["无幂等键盲目重试 (p_ambig=5%)"]
        ledger5 = rows["服务端原子幂等账本 (p_ambig=5%)"]

        self.assertGreater(blind5.duplicate_execs, 100)
        self.assertEqual(ledger5.duplicate_execs, 0)
        self.assertEqual(ledger5.duplicate_rate_pct, 0.0)
        self.assertGreater(ledger5.conflict_caught, 0)

    def test_higher_ambiguous_timeout_raises_blind_duplicate_rate(self) -> None:
        rows = {r.policy: r for r in simulate_dedup(requests=5_000)}
        blind2 = rows["无幂等键盲目重试 (p_ambig=2%)"]
        blind5 = rows["无幂等键盲目重试 (p_ambig=5%)"]
        self.assertGreater(blind5.duplicate_rate_pct, blind2.duplicate_rate_pct * 2.0)

    def test_full_jitter_with_budget_caps_retry_storm_amplification(self) -> None:
        rows = {r.policy: r for r in simulate_backoff()}
        imm = rows["立即重试 (Immediate)"]
        budget = rows["全抖动 + 20%预算 (FullJitter+Budget)"]

        self.assertGreater(imm.peak_amplification, 3.0)
        self.assertLessEqual(budget.peak_amplification, 1.25)
        self.assertLess(budget.recovery_time_s, imm.recovery_time_s)
        self.assertGreater(budget.goodput_pct, imm.goodput_pct)

    def test_backoff_deterministic_under_fixed_seed(self) -> None:
        self.assertEqual(simulate_backoff(seed=99), simulate_backoff(seed=99))

    def test_saga_with_dlq_eliminates_dirty_state_residue(self) -> None:
        rows = {r.strategy: r for r in simulate_saga(workflows=3_000)}
        no_rb = rows["无回滚机制 (No-Rollback)"]
        best_eff = rows["单次逆序补偿 (Best-Effort)"]
        saga_dlq = rows["持久化Saga + 死信对账 (Saga+DLQ)"]

        self.assertGreater(no_rb.dirty_residue_pct, 10.0)
        self.assertLess(best_eff.dirty_residue_pct, no_rb.dirty_residue_pct)
        self.assertEqual(saga_dlq.dirty_residue_pct, 0.0)
        self.assertGreater(saga_dlq.clean_rollback_pct, best_eff.clean_rollback_pct)

    def test_saga_probabilities_sum_to_100(self) -> None:
        for row in simulate_saga(workflows=2_000):
            total = (
                row.clean_commit_pct
                + row.clean_rollback_pct
                + row.dirty_residue_pct
                + row.dlq_reconcile_pct
            )
            self.assertAlmostEqual(total, 100.0, places=4)

    def test_typed_error_routing_cuts_turns_cost_and_loops(self) -> None:
        rows = {r.handler: r for r in simulate_error_routing()}
        raw = rows["原始异常栈直灌 LLM (Raw-Traceback)"]
        typed = rows["分层错误状态机分流 (Typed-StateMachine)"]

        self.assertLess(typed.avg_llm_repair_turns, raw.avg_llm_repair_turns * 0.35)
        self.assertLess(typed.repair_cost_per_1k_usd, raw.repair_cost_per_1k_usd * 0.30)
        self.assertLess(typed.infinite_loop_pct, raw.infinite_loop_pct * 0.10)
        self.assertGreater(typed.resolution_rate_pct, raw.resolution_rate_pct)

    def test_error_routing_scales_with_model_tier(self) -> None:
        frontier = simulate_error_routing(tier_name="frontier")
        fast = simulate_error_routing(tier_name="fast")
        self.assertLess(fast[0].repair_cost_per_1k_usd, frontier[0].repair_cost_per_1k_usd)

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(main(["--scenario", "saga"]), 0)
        self.assertEqual(main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
