"""Unit tests for common/agent_specs.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_specs import MODEL_TIERS, effective_prefix_hit_ratio


class TestAgentSpecs(unittest.TestCase):
    def test_tiers_present_and_ordered(self) -> None:
        self.assertGreaterEqual(len(MODEL_TIERS), 4)
        f = MODEL_TIERS["frontier"]
        b = MODEL_TIERS["balanced"]
        s = MODEL_TIERS["fast"]
        self.assertGreater(f.input_usd_per_m, b.input_usd_per_m)
        self.assertGreater(b.input_usd_per_m, s.input_usd_per_m)
        for tier in MODEL_TIERS.values():
            self.assertLess(tier.cached_input_usd_per_m, tier.input_usd_per_m)

    def test_prefix_cache_reduces_cost_and_latency(self) -> None:
        tier = MODEL_TIERS["frontier"]
        cold_cost = tier.turn_cost_usd(40_000, 0, 500)
        warm_cost = tier.turn_cost_usd(40_000, 36_000, 500)
        self.assertLess(warm_cost, cold_cost)
        cold_lat = tier.turn_latency_ms(40_000, 0, 500)
        warm_lat = tier.turn_latency_ms(40_000, 36_000, 500)
        self.assertLess(warm_lat, cold_lat)

    def test_hit_ratio_bounds(self) -> None:
        self.assertEqual(effective_prefix_hit_ratio(0, 0), 0.0)
        self.assertAlmostEqual(effective_prefix_hit_ratio(8000, 10000), 0.8)
        self.assertEqual(effective_prefix_hit_ratio(12000, 10000), 1.0)


if __name__ == "__main__":
    unittest.main()
