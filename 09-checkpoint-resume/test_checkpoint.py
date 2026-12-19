"""Unit tests for AGT-09 checkpoint and deterministic resume simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_checkpoint as sim


class TestCheckpointSimulator(unittest.TestCase):
    def test_hybrid_reduces_write_amplification_dramatically(self) -> None:
        full = sim.simulate_storage_strategy("full_snapshot", turns=200)
        hybrid10 = sim.simulate_storage_strategy("hybrid_k10", turns=200)
        hybrid25 = sim.simulate_storage_strategy("hybrid_k25", turns=200)
        self.assertLess(hybrid10.total_written_mb, full.total_written_mb * 0.15)
        self.assertLess(hybrid25.total_written_mb, hybrid10.total_written_mb)

    def test_pure_event_log_replay_grows_linearly_while_hybrid_caps_it(self) -> None:
        log200 = sim.simulate_storage_strategy("pure_event_log", turns=200)
        hybrid10 = sim.simulate_storage_strategy("hybrid_k10", turns=200)
        self.assertEqual(log200.max_replay_steps, 200)
        self.assertEqual(hybrid10.max_replay_steps, 9)
        self.assertLess(hybrid10.cold_recovery_ms, log200.cold_recovery_ms)

    def test_storage_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            sim.simulate_storage_strategy("full_snapshot", turns=0)
        with self.assertRaises(ValueError):
            sim.simulate_storage_strategy("unknown", turns=10)

    def test_warm_resume_eliminates_wasted_cost_and_tool_reexec(self) -> None:
        restart = sim.simulate_crash_recovery("frontier", "restart_zero")
        warm = sim.simulate_crash_recovery("frontier", "resume_warm_kv")
        self.assertEqual(warm.wasted_cost_usd, 0.0)
        self.assertEqual(warm.reexecuted_tools, 0)
        self.assertGreater(restart.wasted_cost_usd, 0.5)
        self.assertEqual(restart.reexecuted_tools, 40)

    def test_cold_kv_resume_cheaper_than_restart_but_pays_prefill(self) -> None:
        restart = sim.simulate_crash_recovery("frontier", "restart_zero")
        cold = sim.simulate_crash_recovery("frontier", "resume_cold_kv")
        warm = sim.simulate_crash_recovery("frontier", "resume_warm_kv")
        self.assertGreater(cold.wasted_cost_usd, warm.wasted_cost_usd)
        self.assertLess(cold.wasted_cost_usd, restart.wasted_cost_usd * 0.25)

    def test_log_without_tool_cache_pays_tool_replay_wall_time(self) -> None:
        no_cache = sim.simulate_crash_recovery("balanced", "log_no_tool_cache")
        cold = sim.simulate_crash_recovery("balanced", "resume_cold_kv")
        self.assertEqual(no_cache.reexecuted_tools, 40)
        self.assertGreater(no_cache.recovery_overhead_s, cold.recovery_overhead_s + 50.0)

    def test_idempotency_key_is_deterministic_and_unique(self) -> None:
        k1 = sim.make_idempotency_key("run-1", 5, "charge", "abc")
        k2 = sim.make_idempotency_key("run-1", 5, "charge", "abc")
        k3 = sim.make_idempotency_key("run-1", 6, "charge", "abc")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertEqual(len(k1), 24)

    def test_wal_intent_token_achieves_zero_corruptions(self) -> None:
        naive = sim.simulate_idempotency("naive_retry")
        mem = sim.simulate_idempotency("memory_dedup")
        wal = sim.simulate_idempotency("wal_intent_token")
        self.assertGreater(naive.non_idempotent_corruptions, 50)
        self.assertLess(mem.non_idempotent_corruptions, naive.non_idempotent_corruptions)
        self.assertGreater(mem.non_idempotent_corruptions, 20)
        self.assertEqual(wal.non_idempotent_corruptions, 0)
        self.assertEqual(wal.duplicate_side_effects, 0)
        self.assertEqual(wal.safe_recovery_rate_pct, 100.0)

    def test_handover_short_pause_does_not_trigger_takeover(self) -> None:
        r = sim.simulate_handover(pause_s=8.0, mode="epoch_fencing")
        self.assertFalse(r.takeover_triggered)
        self.assertEqual(r.stale_writes_committed, 0)
        self.assertTrue(r.split_brain_prevented)

    def test_handover_long_pause_requires_epoch_fencing(self) -> None:
        unsafe = sim.simulate_handover(pause_s=35.0, mode="no_fencing")
        safe = sim.simulate_handover(pause_s=35.0, mode="epoch_fencing")
        self.assertTrue(unsafe.takeover_triggered)
        self.assertGreater(unsafe.stale_writes_committed, 0)
        self.assertFalse(unsafe.split_brain_prevented)
        self.assertEqual(safe.stale_writes_committed, 0)
        self.assertTrue(safe.split_brain_prevented)
        self.assertLess(safe.mttr_s, 20.0)

    def test_all_scenario_runners_return_expected_counts(self) -> None:
        self.assertEqual(len(sim.run_storage_scenario()), 16)
        self.assertEqual(len(sim.run_crash_cost_scenario()), 8)
        self.assertEqual(len(sim.run_idempotency_scenario()), 3)
        self.assertEqual(len(sim.run_handover_scenario()), 8)

    def test_cli_smoke_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_checkpoint.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1:", proc.stdout)
        self.assertIn("Scenario 4:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
