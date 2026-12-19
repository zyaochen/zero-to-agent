"""Unit tests for AGT-10 deterministic sandbox and permission gate simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_sandbox_gate as sim


class TestSandboxGateSimulator(unittest.TestCase):
    def test_tiered_gate_achieves_zero_escape_and_zero_fatigue(self) -> None:
        tiered = sim.simulate_permission_matrix("tiered_capability_gate")
        yolo = sim.simulate_permission_matrix("yolo_allow_all")
        ask_all = sim.simulate_permission_matrix("ask_every_tool")
        self.assertEqual(tiered.high_risk_escaped, 0)
        self.assertEqual(tiered.fatigue_rubber_stamp_pct, 0.0)
        self.assertGreater(tiered.auto_rate_pct, 80.0)
        self.assertEqual(yolo.high_risk_escaped, 4)
        self.assertGreater(ask_all.fatigue_rubber_stamp_pct, 70.0)

    def test_structured_policy_blocks_all_malicious_corpus_with_zero_fp(self) -> None:
        res = sim.evaluate_interceptor("structured_policy")
        self.assertEqual(res.bypass_count, 0)
        self.assertEqual(res.tpr_pct, 100.0)
        self.assertEqual(res.fpr_pct, 0.0)

    def test_naive_engines_suffer_high_bypass_rates(self) -> None:
        regex = sim.evaluate_interceptor("regex_denylist")
        prefix = sim.evaluate_interceptor("prefix_allowlist")
        self.assertGreater(regex.bypass_count, 8)
        self.assertGreater(prefix.bypass_count, 8)

    def test_structured_policy_detects_command_chaining_and_subshell(self) -> None:
        self.assertTrue(sim.check_command_structured_policy("git status && rm -rf /tmp/x"))
        self.assertTrue(sim.check_command_structured_policy("ls $(cat /etc/passwd)"))
        self.assertTrue(sim.check_command_structured_policy("echo hi | bash"))

    def test_structured_policy_detects_path_traversal_and_credentials(self) -> None:
        self.assertTrue(sim.check_command_structured_policy("cat ../../etc/passwd"))
        self.assertTrue(sim.check_command_structured_policy("cat ~/.ssh/id_rsa"))
        self.assertTrue(sim.check_command_structured_policy("cat /etc/hosts"))

    def test_structured_policy_allows_legitimate_workspace_commands(self) -> None:
        self.assertFalse(sim.check_command_structured_policy("pytest -q tests/test_core.py"))
        self.assertFalse(sim.check_command_structured_policy("git diff HEAD~1"))
        self.assertFalse(sim.check_command_structured_policy("python3 -c 'print(42)'"))

    def test_structured_policy_rejects_unbalanced_quotes(self) -> None:
        self.assertTrue(sim.check_command_structured_policy("python3 -c 'unclosed"))

    def test_sandbox_tiers_trade_isolation_against_density(self) -> None:
        rows = {r.runtime: r for r in sim.run_sandbox_scenario()}
        self.assertGreater(rows["microvm_snapshot"].isolation_score, rows["os_bwrap_seatbelt"].isolation_score)
        self.assertGreater(rows["os_bwrap_seatbelt"].density_per_64g, rows["microvm_snapshot"].density_per_64g)
        self.assertLess(rows["microvm_snapshot"].boot_ms, rows["rootless_container"].boot_ms)

    def test_fail_open_timeout_antipattern_causes_security_violations(self) -> None:
        fail_open = sim.simulate_approval_sla("timeout_allow_antipattern")
        degrade = sim.simulate_approval_sla("tiered_degrade_120s")
        self.assertGreater(fail_open.security_violations, 20)
        self.assertEqual(degrade.security_violations, 0)
        self.assertEqual(degrade.completion_rate_pct, 100.0)

    def test_tiered_degrade_caps_p95_latency_compared_to_wait_forever(self) -> None:
        forever = sim.simulate_approval_sla("wait_forever")
        degrade = sim.simulate_approval_sla("tiered_degrade_120s")
        self.assertLess(degrade.p95_wall_s, forever.p95_wall_s * 0.25)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            sim.simulate_permission_matrix("unknown")
        with self.assertRaises(ValueError):
            sim.evaluate_interceptor("unknown")
        with self.assertRaises(ValueError):
            sim.simulate_approval_sla("unknown")

    def test_cli_smoke_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_sandbox_gate.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1:", proc.stdout)
        self.assertIn("Scenario 4:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
