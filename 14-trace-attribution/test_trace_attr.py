"""Unit tests for AGT-14 Trace attribution and 4-layer root-cause simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_trace_attr import (
    TraceSpanRecord,
    attribute_trace_layer,
    simulate_counterfactual_replay,
    simulate_critical_path_breakdown,
    simulate_four_layer_taxonomy,
    simulate_trace_sampling_economics,
)


class TestTraceAttribution(unittest.TestCase):
    def test_attribute_trace_layer_bottom_up_precedence(self) -> None:
        rec = TraceSpanRecord(
            trace_id="t1",
            true_layer="Retrieval",
            retrieval_recall=0.20,
            retrieval_stale=True,
            tool_error_code="TIMEOUT",
            prompt_truncated=True,
            instruction_conflict=True,
            model_hallucination=True,
        )
        self.assertEqual(attribute_trace_layer(rec), "Retrieval")

    def test_attribute_trace_layer_tool_prompt_model(self) -> None:
        tool_rec = TraceSpanRecord("t2", "Tool", 0.90, False, "SCHEMA_422", True, False, True)
        prompt_rec = TraceSpanRecord("t3", "Prompt/Context", 0.90, False, "OK", True, False, True)
        model_rec = TraceSpanRecord("t4", "Model", 0.90, False, "OK", False, False, True)
        self.assertEqual(attribute_trace_layer(tool_rec), "Tool")
        self.assertEqual(attribute_trace_layer(prompt_rec), "Prompt/Context")
        self.assertEqual(attribute_trace_layer(model_rec), "Model")

    def test_taxonomy_counts_sum_to_500_and_non_model_dominates(self) -> None:
        rows = simulate_four_layer_taxonomy(n_traces=500)
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r.true_count for r in rows), 500)
        model_row = next(r for r in rows if r.layer == "Model")
        self.assertLess(model_row.true_share_pct, 30.0)
        for r in rows:
            self.assertGreater(r.auto_precision_pct, 80.0)
            self.assertGreater(r.auto_recall_pct, 85.0)

    def test_taxonomy_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_four_layer_taxonomy(seed=10),
            simulate_four_layer_taxonomy(seed=10),
        )

    def test_counterfactual_monotonic_gain_and_beats_blind_upgrade(self) -> None:
        rows = simulate_counterfactual_replay()
        self.assertEqual(len(rows), 6)
        sequential = rows[:5]
        for i in range(1, len(sequential)):
            self.assertGreater(sequential[i].pass_rate_pct, sequential[i - 1].pass_rate_pct)
        fix_all_balanced = rows[3]
        blind_frontier = rows[5]
        self.assertGreater(fix_all_balanced.pass_rate_pct, blind_frontier.pass_rate_pct + 25.0)
        self.assertLess(fix_all_balanced.cost_per_success_usd, blind_frontier.cost_per_success_usd * 0.25)

    def test_counterfactual_deterministic_seed(self) -> None:
        self.assertEqual(
            simulate_counterfactual_replay(seed=22),
            simulate_counterfactual_replay(seed=22),
        )

    def test_critical_path_shares_sum_to_100(self) -> None:
        rows = simulate_critical_path_breakdown()
        self.assertEqual(len(rows), 4)
        for r in rows:
            total_pct = r.llm_pct + r.retrieval_pct + r.tool_io_pct + r.queue_serial_pct
            self.assertAlmostEqual(total_pct, 100.0, delta=0.3)
            self.assertGreater(r.cost_usd, 0.0)

    def test_critical_path_tool_heavy_workloads_not_llm_bound(self) -> None:
        rows = simulate_critical_path_breakdown()
        code_loop = rows[2]
        serial_ops = rows[3]
        self.assertLess(code_loop.llm_pct, 75.0)
        self.assertGreater(code_loop.tool_io_pct, 25.0)
        self.assertGreater(serial_ops.tool_io_pct, serial_ops.llm_pct)

    def test_sampling_tail_keeps_full_p0_capture_at_fraction_of_cost(self) -> None:
        rows = simulate_trace_sampling_economics()
        self.assertEqual(len(rows), 3)
        full, head, tail = rows
        self.assertEqual(tail.p0_capture_pct, 100.0)
        self.assertLess(head.p0_capture_pct, 10.0)
        self.assertLess(tail.monthly_cost_usd, full.monthly_cost_usd * 0.05)
        self.assertTrue(tail.pii_redacted)
        self.assertFalse(full.pii_redacted)

    def test_sampling_scales_linearly_with_sessions(self) -> None:
        low = simulate_trace_sampling_economics(daily_sessions=500_000)
        high = simulate_trace_sampling_economics(daily_sessions=1_000_000)
        self.assertAlmostEqual(high[2].monthly_storage_gb, low[2].monthly_storage_gb * 2.0, delta=0.2)

    def test_cli_runs_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_trace_attr.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
