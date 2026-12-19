"""Unit tests for AGT-15 offline and online Eval harness simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_eval_harness import (
    simulate_canary_rollout,
    simulate_grader_calibration,
    simulate_pass_at_k_vs_pow_k,
    simulate_sample_size_power,
    unbiased_pass_at_k,
)


class TestEvalHarness(unittest.TestCase):
    def test_unbiased_pass_at_k_exact_identities(self) -> None:
        self.assertAlmostEqual(unbiased_pass_at_k(10, 5, 1), 0.5)
        self.assertAlmostEqual(unbiased_pass_at_k(10, 10, 5), 1.0)
        self.assertAlmostEqual(unbiased_pass_at_k(10, 0, 5), 0.0)
        self.assertAlmostEqual(unbiased_pass_at_k(10, 6, 5), 1.0)

    def test_unbiased_pass_at_k_rejects_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            unbiased_pass_at_k(5, 2, 6)
        with self.assertRaises(ValueError):
            unbiased_pass_at_k(0, 0, 1)

    def test_pass_k_divergence_at_p70_k5(self) -> None:
        rows = simulate_pass_at_k_vs_pow_k()
        self.assertEqual(len(rows), 12)
        p70_k5 = next(r for r in rows if r.single_pass_p == 0.70 and r.k == 5)
        self.assertGreater(p70_k5.pass_at_k_pct, 99.0)
        self.assertLess(p70_k5.pass_pow_k_pct, 20.0)
        self.assertGreater(p70_k5.gap_pct, 80.0)

    def test_pass_k_cost_scales_linearly_with_k(self) -> None:
        rows = simulate_pass_at_k_vs_pow_k()
        p85_k1 = next(r for r in rows if r.single_pass_p == 0.85 and r.k == 1)
        p85_k5 = next(r for r in rows if r.single_pass_p == 0.85 and r.k == 5)
        self.assertAlmostEqual(p85_k5.balanced_cost_usd, p85_k1.balanced_cost_usd * 5.0, delta=0.0005)

    def test_grader_hybrid_high_kappa_and_low_cost(self) -> None:
        rows = simulate_grader_calibration()
        self.assertEqual(len(rows), 3)
        human, single_llm, hybrid = rows
        self.assertGreater(hybrid.cohen_kappa, single_llm.cohen_kappa + 0.10)
        self.assertLess(hybrid.false_pass_pct, single_llm.false_pass_pct * 0.4)
        self.assertLess(hybrid.cost_per_300_usd, human.cost_per_300_usd * 0.10)

    def test_grader_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_grader_calibration(seed=55),
            simulate_grader_calibration(seed=55),
        )

    def test_power_monotonic_with_sample_size_and_paired_beats_unpaired(self) -> None:
        rows = simulate_sample_size_power()
        self.assertEqual(len(rows), 4)
        for i in range(1, len(rows)):
            self.assertLess(rows[i].ci95_halfwidth_pct, rows[i - 1].ci95_halfwidth_pct)
            self.assertGreater(rows[i].paired_power_3pt_pct, rows[i - 1].paired_power_3pt_pct)
        for r in rows:
            self.assertGreater(r.paired_power_3pt_pct, r.unpaired_power_3pt_pct)

    def test_power_n30_underpowered_for_3pp_effect(self) -> None:
        rows = simulate_sample_size_power()
        n30 = rows[0]
        n300 = rows[2]
        n1000 = rows[3]
        self.assertLess(n30.paired_power_3pt_pct, 25.0)
        self.assertGreater(n300.paired_power_5pt_pct, 60.0)
        self.assertGreater(n1000.paired_power_5pt_pct, 95.0)

    def test_canary_rolls_back_regressing_candidate_and_ships_clean(self) -> None:
        rows = simulate_canary_rollout()
        self.assertEqual(len(rows), 6)
        cand_a = [r for r in rows if r.candidate.startswith("cand-A")]
        cand_b = [r for r in rows if r.candidate.startswith("cand-B")]
        self.assertEqual(cand_a[-1].decision, "ROLLBACK")
        self.assertEqual(cand_b[-1].decision, "SHIPPED")
        self.assertLess(cand_b[-1].cost_per_task_usd, cand_a[-1].cost_per_task_usd)

    def test_canary_all_shipped_stages_within_slo(self) -> None:
        rows = simulate_canary_rollout()
        for r in rows:
            if r.decision in ("PROMOTE", "SHIPPED"):
                self.assertGreaterEqual(r.pass_rate_pct, 77.5)
                self.assertLessEqual(r.p99_latency_s, 11.0)
                self.assertLessEqual(r.cost_per_task_usd, 0.0460)
                self.assertLessEqual(r.tool_error_pct, 2.5)

    def test_cli_runs_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_eval_harness.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
