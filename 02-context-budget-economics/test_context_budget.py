"""Unit tests for 02-context-budget-economics/sim_context_budget.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim_context_budget import (
    PROFILES,
    FourZoneProfile,
    cache_write_breakeven_turns,
    prefix_amortized_cost_usd,
    simulate_placement_policy,
    simulate_unit_economics,
)

from common.agent_specs import MODEL_TIERS


class TestContextBudgetEconomics(unittest.TestCase):
    def test_four_zone_conservation_invariant(self) -> None:
        for prof in PROFILES.values():
            total = (
                prof.z1_static
                + prof.z2_memory
                + prof.z3_history_runway
                + prof.z4_ephemeral
                + prof.output_reserve
            )
            self.assertEqual(total, prof.context_limit)

    def test_bloated_mcp_starves_history_runway(self) -> None:
        code = PROFILES["code_agent"]
        bloated = PROFILES["bloated_mcp"]
        self.assertGreater(bloated.static_share, 0.60)
        self.assertLess(bloated.max_turns_before_compact, 15)
        self.assertGreater(code.max_turns_before_compact, 50)

    def test_over_allocated_profile_clamps_runway_to_zero(self) -> None:
        bad = FourZoneProfile(
            name="Overflow",
            context_limit=32_000,
            z1_static=20_000,
            z2_memory=15_000,
            z4_ephemeral=1_000,
            output_reserve=4_000,
            delta_per_turn=1_000,
        )
        self.assertEqual(bad.z3_history_runway, 0)
        self.assertEqual(bad.max_turns_before_compact, 0)

    def test_placement_policy_cost_and_hit_ordering(self) -> None:
        tier = MODEL_TIERS["frontier"]
        opt = simulate_placement_policy(tier, 20, "optimal_tail")
        mid = simulate_placement_policy(tier, 20, "mid_history_edit")
        rag = simulate_placement_policy(tier, 20, "rag_before_history")
        vol = simulate_placement_policy(tier, 20, "volatile_z1_head")

        # Total input tokens are identical across all four placements; only caching differs.
        self.assertEqual(opt.total_input_tokens, vol.total_input_tokens)
        self.assertGreater(opt.prefix_hit_ratio, mid.prefix_hit_ratio)
        self.assertGreater(mid.prefix_hit_ratio, rag.prefix_hit_ratio)
        self.assertGreater(rag.prefix_hit_ratio, vol.prefix_hit_ratio)
        self.assertEqual(vol.prefix_hit_ratio, 0.0)

        self.assertLess(opt.total_cost_usd, mid.total_cost_usd)
        self.assertLess(mid.total_cost_usd, rag.total_cost_usd)
        self.assertLess(rag.total_cost_usd, vol.total_cost_usd)

    def test_volatile_header_multiplies_cost_over_3x(self) -> None:
        tier = MODEL_TIERS["frontier"]
        opt = simulate_placement_policy(tier, 20, "optimal_tail")
        vol = simulate_placement_policy(tier, 20, "volatile_z1_head")
        self.assertGreater(vol.total_cost_usd / opt.total_cost_usd, 3.0)

    def test_breakeven_turns_for_standard_surcharges(self) -> None:
        # With 0.10x cache read: 1.0x -> 2, 1.25x -> 2, 2.0x -> 3.
        self.assertEqual(cache_write_breakeven_turns(1.00, 0.10), 2)
        self.assertEqual(cache_write_breakeven_turns(1.25, 0.10), 2)
        self.assertEqual(cache_write_breakeven_turns(2.00, 0.10), 3)

    def test_single_turn_write_surcharge_loses_to_cold(self) -> None:
        tier = MODEL_TIERS["frontier"]
        cold = (32_500 / 1_000_000.0) * tier.input_usd_per_m
        _, amort_1 = prefix_amortized_cost_usd(tier, 32_500, 1, 1.25)
        _, amort_2 = prefix_amortized_cost_usd(tier, 32_500, 2, 1.25)
        self.assertGreater(amort_1, cold)
        self.assertLess(amort_2, cold)

    def test_amortized_prefix_cost_approaches_cached_rate(self) -> None:
        tier = MODEL_TIERS["frontier"]
        floor = (32_500 / 1_000_000.0) * tier.cached_input_usd_per_m
        _, amort_1000 = prefix_amortized_cost_usd(tier, 32_500, 1_000, 2.0)
        self.assertLess(abs(amort_1000 - floor) / floor, 0.03)

    def test_unit_economics_tiered_mix_saves_over_60_percent(self) -> None:
        rows = simulate_unit_economics(tasks_per_day=10_000, turns=14)
        frontier = rows[0]
        mix = rows[-1]
        self.assertEqual(mix.label, "Tiered-Mix (15/35/50)")
        self.assertLess(mix.monthly_cost_usd, frontier.monthly_cost_usd * 0.40)

    def test_unit_economics_scales_linearly_with_daily_tasks(self) -> None:
        r1 = simulate_unit_economics(tasks_per_day=1_000, turns=14)
        r10 = simulate_unit_economics(tasks_per_day=10_000, turns=14)
        for a, b in zip(r1, r10):
            self.assertAlmostEqual(b.monthly_cost_usd, a.monthly_cost_usd * 10.0, places=4)

    def test_invalid_policy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            simulate_placement_policy(MODEL_TIERS["fast"], 5, "unknown_policy")

    def test_invalid_read_multiplier_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            cache_write_breakeven_turns(1.25, 1.0)


if __name__ == "__main__":
    unittest.main()
