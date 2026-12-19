"""Unit tests for AGT-13 asynchronous long-task scheduling simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_async_tasks import (
    simulate_crash_recovery,
    simulate_polling_strategies,
    simulate_queue_backpressure,
    simulate_timeout_governance,
)


class TestAsyncTasks(unittest.TestCase):
    def test_polling_event_stream_zero_wasted_tokens(self) -> None:
        rows = simulate_polling_strategies()
        self.assertEqual(len(rows), 5)
        fixed_5 = rows[1]
        sse = rows[-1]
        self.assertEqual(sse.poll_turns, 0)
        self.assertEqual(sse.wasted_tokens, 0)
        self.assertGreater(fixed_5.wasted_tokens, 20_000)
        self.assertLess(sse.frontier_cost_usd, fixed_5.frontier_cost_usd * 0.15)

    def test_polling_sync_holds_full_slot(self) -> None:
        rows = simulate_polling_strategies(task_duration_s=300)
        self.assertEqual(rows[0].main_slot_hold_s, 300.0)
        self.assertLess(rows[-1].main_slot_hold_s, 2.0)

    def test_polling_exp_backoff_reduces_polls_vs_fixed(self) -> None:
        rows = simulate_polling_strategies()
        fixed_5 = rows[1]
        exp = rows[3]
        self.assertLess(exp.poll_turns, fixed_5.poll_turns)
        self.assertLess(exp.balanced_cost_usd, fixed_5.balanced_cost_usd)

    def test_backpressure_overload_bounds_queue_and_protects_short_lane(self) -> None:
        rows = simulate_queue_backpressure()
        self.assertEqual(len(rows), 9)
        overload = [r for r in rows if r.arrival_per_min == 16.0]
        unbounded, bounded, dual = overload
        self.assertGreater(unbounded.max_queue_depth, 24)
        self.assertLessEqual(bounded.max_queue_depth, 24)
        self.assertLessEqual(dual.max_queue_depth, 24)
        self.assertLess(dual.short_p99_s, unbounded.short_p99_s * 0.2)
        self.assertLess(dual.short_p99_s, bounded.short_p99_s * 0.3)

    def test_backpressure_light_load_near_zero_rejections(self) -> None:
        rows = simulate_queue_backpressure()
        light = [r for r in rows if r.arrival_per_min == 8.0]
        for r in light:
            self.assertEqual(r.rejected_pct, 0.0)

    def test_backpressure_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_queue_backpressure(seed=42),
            simulate_queue_backpressure(seed=42),
        )

    def test_timeout_three_tier_beats_coarse_and_aggressive(self) -> None:
        rows = simulate_timeout_governance()
        self.assertEqual(len(rows), 3)
        coarse, aggressive, three_tier = rows
        self.assertEqual(three_tier.false_kill_pct, 0.0)
        self.assertGreater(aggressive.false_kill_pct, 25.0)
        self.assertLess(three_tier.deadlock_mttd_s, coarse.deadlock_mttd_s * 0.1)
        self.assertEqual(three_tier.zombie_leak_pct, 0.0)

    def test_timeout_three_tier_lowers_wasted_compute(self) -> None:
        rows = simulate_timeout_governance()
        coarse, _, three_tier = rows
        self.assertLess(three_tier.wasted_compute_pct, coarse.wasted_compute_pct)

    def test_timeout_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_timeout_governance(seed=99),
            simulate_timeout_governance(seed=99),
        )

    def test_recovery_idempotent_event_log_zero_duplicates(self) -> None:
        rows = simulate_crash_recovery()
        self.assertEqual(len(rows), 3)
        full, stage, idem = rows
        self.assertEqual(idem.duplicate_side_effects, 0)
        self.assertGreater(full.duplicate_side_effects, 0)
        self.assertLess(idem.recovery_time_s, stage.recovery_time_s)
        self.assertLess(idem.rework_cost_usd, full.rework_cost_usd * 0.2)

    def test_cli_runs_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_async_tasks.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
