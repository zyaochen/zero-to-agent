"""Unit tests for AGT-16 production gateway, SLO, quota, and 12-item launch checklist simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_prod_slo import (
    LAUNCH_CHECKLIST,
    evaluate_launch_checklist,
    simulate_gateway_routing,
    simulate_multimodel_failover,
    simulate_tenant_quota_isolation,
)


class TestProdGatewaySLO(unittest.TestCase):
    def test_routing_semantic_affinity_cuts_cost_over_55_pct(self) -> None:
        rows = simulate_gateway_routing()
        self.assertEqual(len(rows), 4)
        all_fro, rr, semantic, moe = rows
        self.assertLess(semantic.avg_cost_per_task_usd, all_fro.avg_cost_per_task_usd * 0.45)
        self.assertGreater(semantic.cache_hit_pct, rr.cache_hit_pct + 50.0)
        self.assertLess(semantic.avg_cost_per_task_usd, rr.avg_cost_per_task_usd)
        self.assertLess(moe.avg_cost_per_task_usd, semantic.avg_cost_per_task_usd)

    def test_routing_monthly_scales_linearly(self) -> None:
        r1 = simulate_gateway_routing(monthly_tasks=500_000)
        r2 = simulate_gateway_routing(monthly_tasks=1_000_000)
        self.assertAlmostEqual(r2[2].monthly_cost_1m_usd, r1[2].monthly_cost_1m_usd * 2.0, delta=5.0)

    def test_failover_three_tier_holds_99_9_slo(self) -> None:
        rows = simulate_multimodel_failover()
        self.assertEqual(len(rows), 3)
        direct, dual, three_tier = rows
        self.assertLess(direct.availability_pct, 96.0)
        self.assertGreaterEqual(three_tier.availability_pct, 99.90)
        self.assertLess(three_tier.p99_latency_s, direct.p99_latency_s * 0.5)
        self.assertLess(three_tier.error_budget_burn_x, dual.error_budget_burn_x)

    def test_failover_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_multimodel_failover(seed=88),
            simulate_multimodel_failover(seed=88),
        )

    def test_quota_isolation_protects_p0_and_caps_noisy_neighbor(self) -> None:
        rows = simulate_tenant_quota_isolation()
        self.assertEqual(len(rows), 8)
        shared_p0 = next(r for r in rows if r.mode == "Shared Pool" and r.tenant == "core-prod")
        shared_noisy = next(r for r in rows if r.mode == "Shared Pool" and r.tenant == "runaway-bot")
        iso_p0 = next(r for r in rows if r.mode == "3-Axis Quota" and r.tenant == "core-prod")
        iso_noisy = next(r for r in rows if r.mode == "3-Axis Quota" and r.tenant == "runaway-bot")

        self.assertLess(shared_p0.served_pct, 80.0)
        self.assertTrue(shared_noisy.budget_breached)
        self.assertEqual(iso_p0.served_pct, 100.0)
        self.assertLess(iso_p0.p99_wait_ms, shared_p0.p99_wait_ms * 0.15)
        self.assertFalse(iso_noisy.budget_breached)
        self.assertLess(iso_noisy.served_pct, 30.0)

    def test_checklist_has_exact_12_unique_items_across_4_domains(self) -> None:
        self.assertEqual(len(LAUNCH_CHECKLIST), 12)
        codes = [g.code for g in LAUNCH_CHECKLIST]
        self.assertEqual(codes, [f"G{i:02d}" for i in range(1, 13)])
        domains = {g.domain for g in LAUNCH_CHECKLIST}
        self.assertEqual(domains, {"Gateway", "Context", "Runtime", "Governance"})

    def test_checklist_severities_and_thresholds_non_empty(self) -> None:
        for item in LAUNCH_CHECKLIST:
            self.assertIn(item.severity, ("P0", "P1"))
            self.assertTrue(item.title)
            self.assertTrue(item.threshold)

    def test_release_audit_only_clean_build_gets_go(self) -> None:
        rows = evaluate_launch_checklist()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].verdict, "NO-GO")
        self.assertEqual(rows[1].verdict, "NO-GO")
        self.assertEqual(rows[2].verdict, "GO")
        self.assertEqual(rows[2].passed_items, 12)
        self.assertEqual(rows[2].p0_blockers, 0)
        self.assertGreaterEqual(rows[2].availability_pct, 99.90)

    def test_release_audit_rto_and_cache_improve(self) -> None:
        rows = evaluate_launch_checklist()
        self.assertGreater(rows[0].rollback_rto_min, rows[2].rollback_rto_min)
        self.assertGreater(rows[2].cache_hit_pct, rows[0].cache_hit_pct)

    def test_cli_runs_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_prod_slo.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
