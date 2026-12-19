"""Unit tests for 03-compaction-summarization/sim_compaction.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim_compaction import (
    CompactionWorkload,
    retention_after_generations,
    simulate_compaction,
)

from common.agent_specs import MODEL_TIERS


class TestCompactionSummarization(unittest.TestCase):
    def test_no_compact_overflows_on_long_horizon_but_keeps_high_cache_hit(self) -> None:
        tier = MODEL_TIERS["frontier"]
        res = simulate_compaction(tier, "no_compact", turns=60)
        self.assertTrue(res.overflowed)
        self.assertEqual(res.compactions, 0)
        self.assertGreater(res.prefix_hit_ratio, 0.90)
        self.assertEqual(res.fact_retention, 1.0)

    def test_sliding_window_destroys_prefix_cache_and_costs_more_than_checkpoint(self) -> None:
        tier = MODEL_TIERS["frontier"]
        sw = simulate_compaction(tier, "sliding_window", turns=60, sliding_cap_tokens=48_000)
        sc = simulate_compaction(tier, "structured_checkpoint", turns=60, watermark_ratio=0.75)
        self.assertLess(sw.prefix_hit_ratio, 0.35)
        self.assertGreater(sc.prefix_hit_ratio, 0.85)
        self.assertGreater(sw.total_cost_usd, sc.total_cost_usd * 2.0)

    def test_sliding_window_never_exceeds_cap_plus_output(self) -> None:
        tier = MODEL_TIERS["frontier"]
        wl = CompactionWorkload()
        cap = 48_000
        sw = simulate_compaction(tier, "sliding_window", turns=60, workload=wl, sliding_cap_tokens=cap)
        self.assertLessEqual(sw.peak_context_tokens, cap + wl.output_per_turn)

    def test_structured_checkpoint_beats_freeform_on_fact_retention(self) -> None:
        tier = MODEL_TIERS["frontier"]
        ff = simulate_compaction(tier, "freeform_summary", turns=60, watermark_ratio=0.50)
        sc = simulate_compaction(tier, "structured_checkpoint", turns=60, watermark_ratio=0.50)
        self.assertGreater(sc.fact_retention, ff.fact_retention)

    def test_tiered_offload_beats_all_other_bounded_strategies_on_retention(self) -> None:
        tier = MODEL_TIERS["frontier"]
        sw = simulate_compaction(tier, "sliding_window", turns=60)
        ff = simulate_compaction(tier, "freeform_summary", turns=60, watermark_ratio=0.60)
        sc = simulate_compaction(tier, "structured_checkpoint", turns=60, watermark_ratio=0.60)
        to = simulate_compaction(tier, "tiered_offload_compact", turns=60, watermark_ratio=0.60)
        self.assertFalse(to.overflowed)
        self.assertGreater(to.fact_retention, sc.fact_retention)
        self.assertGreater(sc.fact_retention, ff.fact_retention)
        self.assertGreater(ff.fact_retention, sw.fact_retention)

    def test_too_low_watermark_triggers_more_compactions_and_higher_cost(self) -> None:
        tier = MODEL_TIERS["frontier"]
        low = simulate_compaction(
            tier, "structured_checkpoint", turns=60, watermark_ratio=0.20, keep_recent_turns=4
        )
        mid = simulate_compaction(
            tier, "structured_checkpoint", turns=60, watermark_ratio=0.75, keep_recent_turns=4
        )
        self.assertGreater(low.compactions, mid.compactions)
        self.assertGreater(low.total_cost_usd, mid.total_cost_usd)
        self.assertLess(low.prefix_hit_ratio, mid.prefix_hit_ratio)

    def test_compaction_turn_shows_uncached_prefill_spike_then_recovers(self) -> None:
        tier = MODEL_TIERS["frontier"]
        sc = simulate_compaction(
            tier, "structured_checkpoint", turns=40, watermark_ratio=0.35, keep_recent_turns=3
        )
        compact_indices = [i for i, snap in enumerate(sc.snapshots) if snap.compacted_here]
        self.assertGreaterEqual(len(compact_indices), 1)
        ci = compact_indices[0]
        # On compaction turn, uncached tokens jump to rebuild summary + recent turns.
        self.assertGreater(sc.snapshots[ci].uncached_tokens, 5_000)
        # Immediately on the next turn (if not compacted again), uncached drops back to tool obs.
        if ci + 1 < len(sc.snapshots) and not sc.snapshots[ci + 1].compacted_here:
            self.assertLess(sc.snapshots[ci + 1].uncached_tokens, sc.snapshots[ci].uncached_tokens)

    def test_retention_decays_exponentially_with_generations(self) -> None:
        id0, _, _, c0 = retention_after_generations("freeform_recursive", 0)
        id1, _, _, c1 = retention_after_generations("freeform_recursive", 1)
        id4, _, _, c4 = retention_after_generations("freeform_recursive", 4)
        self.assertEqual(id0, 1.0)
        self.assertEqual(c0, 1.0)
        self.assertGreater(id1, id4)
        self.assertGreater(c1, c4)
        self.assertLess(id4, 0.25)

    def test_external_ledger_preserves_over_88_percent_identifiers_after_6_rounds(self) -> None:
        id6, _, _, comp6 = retention_after_generations("structured_plus_ledger", 6)
        self.assertGreater(id6, 0.88)
        self.assertGreater(comp6, 0.87)

    def test_summary_cost_is_included_in_total_cost(self) -> None:
        tier = MODEL_TIERS["frontier"]
        res = simulate_compaction(tier, "freeform_summary", turns=60, watermark_ratio=0.50)
        self.assertGreater(res.summary_cost_usd, 0.0)
        self.assertAlmostEqual(res.total_cost_usd, res.main_cost_usd + res.summary_cost_usd, places=9)

    def test_snapshot_count_matches_turns(self) -> None:
        tier = MODEL_TIERS["balanced"]
        res = simulate_compaction(tier, "structured_checkpoint", turns=35, watermark_ratio=0.60)
        self.assertEqual(len(res.snapshots), 35)

    def test_invalid_strategy_and_scheme_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate_compaction(MODEL_TIERS["fast"], "magic_compact")
        with self.assertRaises(ValueError):
            retention_after_generations("unknown_scheme", 3)


if __name__ == "__main__":
    unittest.main()
