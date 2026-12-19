"""Unit tests for 04-tool-schema-structured/sim_tool_schema.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim_tool_schema import (
    compute_grammar_overhead,
    compute_schema_tax,
    estimate_tool_selection_accuracy,
    expected_attempts_per_call,
    expected_workflow_success,
    simulate_retry_workflow,
)

from common.agent_specs import MODEL_TIERS


class TestToolSchemaStructured(unittest.TestCase):
    def test_schema_tax_scales_linearly_with_tool_count(self) -> None:
        tier = MODEL_TIERS["frontier"]
        r15 = compute_schema_tax(tier, 15, style="standard", turns=20)
        r60 = compute_schema_tax(tier, 60, style="standard", turns=20)
        self.assertEqual(r60.schema_tokens, r15.schema_tokens * 4)
        self.assertAlmostEqual(r60.warm_20t_schema_usd, r15.warm_20t_schema_usd * 4.0, places=6)
        self.assertAlmostEqual(r60.cold_20t_schema_usd, r15.cold_20t_schema_usd * 4.0, places=6)

    def test_verbose_schema_exceeds_30_percent_window_at_120_tools(self) -> None:
        tier = MODEL_TIERS["frontier"]
        r = compute_schema_tax(tier, 120, style="verbose", turns=20)
        self.assertGreater(r.window_pct, 30.0)
        self.assertGreater(r.cold_ttft_ms, 3_500.0)

    def test_tool_selection_accuracy_decays_monotonically(self) -> None:
        a5 = estimate_tool_selection_accuracy(5)
        a30 = estimate_tool_selection_accuracy(30)
        a120 = estimate_tool_selection_accuracy(120)
        self.assertGreater(a5, a30)
        self.assertGreater(a30, a120)

    def test_naive_regex_destroys_decode_throughput_while_bitmask_stays_under_2_pct(self) -> None:
        tier = MODEL_TIERS["balanced"]
        naive = compute_grammar_overhead(tier, "naive_regex_scan", "nested_json_3lvl")
        bitmask = compute_grammar_overhead(tier, "pushdown_bitmask", "nested_json_3lvl")
        self.assertGreater(naive.throughput_drop_pct, 50.0)
        self.assertLess(bitmask.throughput_drop_pct, 2.0)
        self.assertEqual(bitmask.syntax_pass_rate, 1.0)

    def test_pushdown_bitmask_compiles_faster_than_precompiled_fsm(self) -> None:
        tier = MODEL_TIERS["balanced"]
        fsm = compute_grammar_overhead(tier, "precompiled_fsm", "recursive_ast")
        bm = compute_grammar_overhead(tier, "pushdown_bitmask", "recursive_ast")
        self.assertLess(bm.cold_compile_ms, fsm.cold_compile_ms * 0.20)
        self.assertLess(bm.eff_tpot_ms, fsm.eff_tpot_ms)

    def test_expected_attempts_matches_truncated_geometric_identities(self) -> None:
        self.assertEqual(expected_attempts_per_call(0.0, 3), 1.0)
        self.assertEqual(expected_attempts_per_call(1.0, 3), 4.0)
        # For p=0.5, max_retries=2 (3 attempts): 1 + 0.5 + 0.25 = 1.75.
        self.assertAlmostEqual(expected_attempts_per_call(0.5, 2), 1.75, places=9)

    def test_workflow_success_compounds_exponentially_with_call_count(self) -> None:
        s1 = expected_workflow_success(0.30, 3, 1)
        s12 = expected_workflow_success(0.30, 3, 12)
        self.assertAlmostEqual(s12, s1**12, places=9)
        self.assertLess(s12, s1)

    def test_retry_cost_amplification_exceeds_attempt_multiplier_under_cold_prefill(self) -> None:
        tier = MODEL_TIERS["frontier"]
        base_cold = simulate_retry_workflow(tier, 12, 0.0, max_retries=3, warm_cache=False)
        high_cold = simulate_retry_workflow(tier, 12, 0.30, max_retries=3, warm_cache=False)
        cold_amp = high_cold.total_cost_usd / base_cold.total_cost_usd
        # Without prefix caching, failed attempts bloat every later turn so cost grows faster than E[A].
        self.assertGreater(cold_amp, high_cold.expected_attempts_per_call)

        base_warm = simulate_retry_workflow(tier, 12, 0.0, max_retries=3, warm_cache=True)
        high_warm = simulate_retry_workflow(tier, 12, 0.30, max_retries=3, warm_cache=True)
        # Even with warm prefix caching, 30% failure rate still adds >20% USD overhead.
        self.assertGreater(high_warm.total_cost_usd / base_warm.total_cost_usd, 1.20)

    def test_structured_field_feedback_reduces_cost_and_improves_completion(self) -> None:
        tier = MODEL_TIERS["frontier"]
        raw = simulate_retry_workflow(
            tier, 15, 0.18, max_retries=3, retry_fail_decay=0.90, error_obs_tokens=650
        )
        field = simulate_retry_workflow(
            tier, 15, 0.18, max_retries=3, retry_fail_decay=0.35, error_obs_tokens=220
        )
        self.assertLess(field.total_cost_usd, raw.total_cost_usd)
        self.assertGreater(field.task_success_rate, raw.task_success_rate)

    def test_bitmask_plus_field_feedback_dominates_unconstrained_raw(self) -> None:
        tier = MODEL_TIERS["frontier"]
        worst = simulate_retry_workflow(
            tier, 15, 0.178, max_retries=3, retry_fail_decay=0.90, error_obs_tokens=650
        )
        best = simulate_retry_workflow(
            tier,
            15,
            0.06,
            max_retries=3,
            retry_fail_decay=0.30,
            error_obs_tokens=180,
            mask_ms_per_tok=0.06,
        )
        self.assertLess(best.total_cost_usd, worst.total_cost_usd * 0.92)
        self.assertLess(best.total_latency_s, worst.total_latency_s)
        self.assertGreater(best.task_success_rate, worst.task_success_rate)
        self.assertGreater(best.task_success_rate, 0.995)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_schema_tax(MODEL_TIERS["fast"], 10, style="unknown")
        with self.assertRaises(ValueError):
            compute_grammar_overhead(MODEL_TIERS["fast"], "bad_engine")
        with self.assertRaises(ValueError):
            expected_attempts_per_call(1.5, 2)

    def test_zero_retries_means_single_attempt_and_strict_completion(self) -> None:
        self.assertEqual(expected_attempts_per_call(0.25, 0), 1.0)
        self.assertAlmostEqual(expected_workflow_success(0.25, 0, 4), 0.75**4, places=9)


if __name__ == "__main__":
    unittest.main()
