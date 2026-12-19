"""Unit tests for 01-agent-loop-ledger/sim_loop.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim_loop import (
    LoopState,
    LoopWorkload,
    ScriptedStep,
    TerminationPolicy,
    closed_form_cumulative_input,
    run_state_machine,
    simulate_fixed_turns,
)

from common.agent_specs import MODEL_TIERS


class TestAgentLoopLedger(unittest.TestCase):
    def test_closed_form_matches_iterative_sum(self) -> None:
        wl = LoopWorkload()
        tier = MODEL_TIERS["frontier"]
        for n in (1, 5, 15, 40):
            res = simulate_fixed_turns(tier, n, wl, cache_mode="warm")
            expected = closed_form_cumulative_input(
                wl.initial_input_tokens, wl.delta_per_turn, n
            )
            self.assertEqual(res.cumulative_input_tokens, expected)

    def test_quadratic_growth_exceeds_linear_at_long_horizon(self) -> None:
        wl = LoopWorkload()
        n10 = closed_form_cumulative_input(wl.initial_input_tokens, wl.delta_per_turn, 10)
        n40 = closed_form_cumulative_input(wl.initial_input_tokens, wl.delta_per_turn, 40)
        # 4x turns produces >10x cumulative input tokens due to O(N^2) prefix replay.
        self.assertGreater(n40 / n10, 10.0)

    def test_warm_cache_strictly_cheaper_and_faster_than_cold(self) -> None:
        tier = MODEL_TIERS["frontier"]
        cold = simulate_fixed_turns(tier, 20, cache_mode="cold")
        warm = simulate_fixed_turns(tier, 20, cache_mode="warm")
        self.assertEqual(cold.prefix_hit_ratio, 0.0)
        self.assertGreater(warm.prefix_hit_ratio, 0.85)
        self.assertLess(warm.total_cost_usd, cold.total_cost_usd * 0.40)
        self.assertLess(warm.model_latency_s, cold.model_latency_s)

    def test_single_turn_has_zero_cache_hit_and_zero_tool_latency(self) -> None:
        tier = MODEL_TIERS["balanced"]
        res = simulate_fixed_turns(tier, 1, cache_mode="warm")
        self.assertEqual(res.prefix_hit_ratio, 0.0)
        self.assertEqual(res.tool_latency_s, 0.0)
        self.assertEqual(res.turns_executed, 1)

    def test_tier_cost_ordering_on_identical_workload(self) -> None:
        costs = {
            k: simulate_fixed_turns(MODEL_TIERS[k], 15, cache_mode="warm").total_cost_usd
            for k in ("frontier", "balanced", "fast", "self-hosted-moe")
        }
        self.assertGreater(costs["frontier"], costs["balanced"])
        self.assertGreater(costs["balanced"], costs["fast"])
        self.assertGreater(costs["fast"], costs["self-hosted-moe"])

    def test_ttl_eviction_monotonic_cost_penalty(self) -> None:
        tier = MODEL_TIERS["frontier"]
        c_warm = simulate_fixed_turns(tier, 20, cache_mode="warm").total_cost_usd
        c_10 = simulate_fixed_turns(
            tier, 20, cache_mode="ttl_miss", evict_every_n_turns=10
        ).total_cost_usd
        c_5 = simulate_fixed_turns(
            tier, 20, cache_mode="ttl_miss", evict_every_n_turns=5
        ).total_cost_usd
        c_2 = simulate_fixed_turns(
            tier, 20, cache_mode="ttl_miss", evict_every_n_turns=2
        ).total_cost_usd
        c_cold = simulate_fixed_turns(tier, 20, cache_mode="cold").total_cost_usd
        self.assertLess(c_warm, c_10)
        self.assertLess(c_10, c_5)
        self.assertLess(c_5, c_2)
        self.assertLess(c_2, c_cold)

    def test_state_machine_normal_completion(self) -> None:
        tier = MODEL_TIERS["frontier"]
        script = [
            ScriptedStep(300, "list_files", 800, 200.0),
            ScriptedStep(400, "read_main", 1_500, 300.0),
            ScriptedStep(500, None, 0, 0.0),
        ]
        res = run_state_machine(tier, script, TerminationPolicy())
        self.assertEqual(res.final_state, LoopState.COMPLETED)
        self.assertEqual(res.turns_executed, 3)

    def test_state_machine_halts_on_repetitive_tool_loop(self) -> None:
        tier = MODEL_TIERS["frontier"]
        script = [ScriptedStep(400, "same_failing_cmd", 1_200, 300.0) for _ in range(10)]
        policy = TerminationPolicy(max_consecutive_same_tool=3)
        res = run_state_machine(tier, script, policy)
        self.assertEqual(res.final_state, LoopState.HALTED_LOOP_DETECTED)
        self.assertEqual(res.turns_executed, 3)

    def test_state_machine_halts_on_budget_cap(self) -> None:
        tier = MODEL_TIERS["frontier"]
        script = [ScriptedStep(800, f"dump_{i}", 18_000, 200.0) for i in range(1, 20)]
        policy = TerminationPolicy(max_budget_usd=0.25, max_steps=20)
        res = run_state_machine(tier, script, policy)
        self.assertEqual(res.final_state, LoopState.HALTED_BUDGET)
        self.assertGreaterEqual(res.total_cost_usd, 0.25)
        self.assertLess(res.turns_executed, 20)

    def test_state_machine_halts_on_step_cap(self) -> None:
        tier = MODEL_TIERS["fast"]
        script = [ScriptedStep(200, f"step_{i}", 500, 50.0) for i in range(1, 25)]
        policy = TerminationPolicy(max_steps=8, max_budget_usd=50.0)
        res = run_state_machine(tier, script, policy)
        self.assertEqual(res.final_state, LoopState.HALTED_STEPS)
        self.assertEqual(res.turns_executed, 8)

    def test_state_machine_halts_on_wall_timeout(self) -> None:
        tier = MODEL_TIERS["balanced"]
        script = [ScriptedStep(300, f"slow_tool_{i}", 500, 12_000.0) for i in range(1, 10)]
        policy = TerminationPolicy(max_wall_s=30.0, max_budget_usd=50.0)
        res = run_state_machine(tier, script, policy)
        self.assertEqual(res.final_state, LoopState.HALTED_TIMEOUT)
        self.assertGreaterEqual(res.total_latency_s, 24.0)
        self.assertLess(res.turns_executed, 10)

    def test_state_machine_halts_on_context_limit(self) -> None:
        tier = MODEL_TIERS["fast"]  # 128k context limit
        script = [ScriptedStep(500, f"huge_{i}", 45_000, 100.0) for i in range(1, 10)]
        policy = TerminationPolicy(max_budget_usd=50.0, max_steps=10, context_reserve_tokens=4_096)
        res = run_state_machine(tier, script, policy)
        self.assertEqual(res.final_state, LoopState.HALTED_CONTEXT)
        self.assertLessEqual(res.peak_context_tokens, tier.context_limit)


if __name__ == "__main__":
    unittest.main()
