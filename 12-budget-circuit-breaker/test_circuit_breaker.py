"""Unit tests for AGT-12 loop detection and budget circuit breaker simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_circuit_breaker as sim


class TestCircuitBreakerSimulator(unittest.TestCase):
    def test_hybrid_guard_catches_all_three_loop_types_with_zero_fp(self) -> None:
        rows = {r.detector: r for r in sim.run_loop_detect_scenario()}
        hybrid = rows["hybrid_progress_guard"]
        self.assertLessEqual(hybrid.exact_detect_step, 6)
        self.assertLessEqual(hybrid.pingpong_detect_step, 8)
        self.assertLessEqual(hybrid.drift_detect_step, 10)
        self.assertFalse(hybrid.normal_false_trip)

    def test_exact_hash_misses_semantic_drift_and_is_slower_on_pingpong(self) -> None:
        rows = {r.detector: r for r in sim.run_loop_detect_scenario()}
        exact = rows["exact_hash"]
        hybrid = rows["hybrid_progress_guard"]
        self.assertEqual(exact.drift_detect_step, 50)
        self.assertLess(hybrid.avg_wasted_usd, exact.avg_wasted_usd * 0.4)

    def test_window_cycle_catches_pingpong_earlier_than_exact_hash(self) -> None:
        rows = {r.detector: r for r in sim.run_loop_detect_scenario()}
        self.assertLess(rows["window_cycle"].pingpong_detect_step, rows["exact_hash"].pingpong_detect_step)
        self.assertEqual(rows["window_cycle"].drift_detect_step, 50)

    def test_unbounded_runaways_consume_over_35_percent_of_total_bill(self) -> None:
        unbounded = sim.simulate_budget_caps("unbounded_80")
        tiered = sim.simulate_budget_caps("tiered_soft_hard")
        self.assertGreater(unbounded.runaway_cost_share_pct, 35.0)
        self.assertLess(tiered.runaway_cost_share_pct, 8.0)
        self.assertLess(tiered.p99_cost_usd, unbounded.p99_cost_usd * 0.3)

    def test_tight_cap_kills_complex_tasks_while_tiered_preserves_them(self) -> None:
        tight = sim.simulate_budget_caps("tight_cap_015")
        tiered = sim.simulate_budget_caps("tiered_soft_hard")
        self.assertLess(tight.complex_done_pct, 30.0)
        self.assertEqual(tiered.normal_done_pct, 100.0)
        self.assertGreaterEqual(tiered.complex_done_pct, 90.0)

    def test_five_state_breaker_recovers_pseudo_loops_at_low_cost(self) -> None:
        no_brk = sim.simulate_state_machine("no_breaker")
        hard = sim.simulate_state_machine("immediate_hard_kill")
        five = sim.simulate_state_machine("five_state_breaker")
        self.assertEqual(hard.self_recovered_pct, 0.0)
        self.assertGreater(five.self_recovered_pct, 55.0)
        self.assertEqual(five.clean_handoff_pct, 100.0)
        self.assertLess(five.mean_cost_usd, no_brk.mean_cost_usd * 0.2)

    def test_tenant_bucket_isolates_storm_with_zero_blast_radius(self) -> None:
        rows = {r.guard_layer: r for r in sim.run_tenant_burst_scenario()}
        per_task = rows["per_task_only"]
        global_sw = rows["global_kill_switch"]
        tenant_b = rows["tenant_bucket_plus_breaker"]
        self.assertGreater(per_task.total_spend_usd, 200.0)
        self.assertEqual(global_sw.healthy_tenant_impact_pct, 100.0)
        self.assertEqual(tenant_b.healthy_tenant_impact_pct, 0.0)
        self.assertLess(tenant_b.total_spend_usd, 15.0)
        self.assertLess(tenant_b.trip_time_s, 20.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            sim.build_synthetic_trace("unknown")
        with self.assertRaises(ValueError):
            sim.simulate_budget_caps("unknown")
        with self.assertRaises(ValueError):
            sim.simulate_state_machine("unknown")
        with self.assertRaises(ValueError):
            sim.simulate_tenant_burst("unknown")

    def test_all_scenario_runners_return_expected_counts(self) -> None:
        self.assertEqual(len(sim.run_loop_detect_scenario()), 4)
        self.assertEqual(len(sim.run_budget_caps_scenario()), 4)
        self.assertEqual(len(sim.run_state_machine_scenario()), 3)
        self.assertEqual(len(sim.run_tenant_burst_scenario()), 3)

    def test_cli_smoke_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_circuit_breaker.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1:", proc.stdout)
        self.assertIn("Scenario 4:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
