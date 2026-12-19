"""Unit tests for AGT-07 working memory & long-term memory hierarchy simulator."""

from __future__ import annotations

import unittest

from sim_memory_tiers import (
    activation_score,
    main,
    simulate_decay,
    simulate_poisoning,
    simulate_tiers,
    simulate_write_gate,
)


class TestMemoryTiers(unittest.TestCase):
    def test_tiers_latency_and_cost_ordering(self) -> None:
        rows = {r.tier_name: r for r in simulate_tiers()}
        l1 = rows["L1 工作记忆 (In-Context KV)"]
        l2 = rows["L2 情景会话库 (Redis/SQLite)"]
        l3 = rows["L3 语义长期库 (Vector+KV)"]

        self.assertEqual(l1.p50_io_ms, 0.0)
        self.assertLess(l2.p50_io_ms, l3.p50_io_ms)
        self.assertGreater(l1.session_token_cost_usd, l3.session_token_cost_usd * 5.0)
        self.assertGreater(l3.storage_mb_per_10k_users, l1.storage_mb_per_10k_users)

    def test_tiers_cost_scales_with_model_tier(self) -> None:
        frontier = simulate_tiers(tier_name="frontier")
        fast = simulate_tiers(tier_name="fast")
        self.assertGreater(frontier[0].session_token_cost_usd, fast[0].session_token_cost_usd)

    def test_write_gate_upsert_drastically_reduces_bloat_and_raises_precision(self) -> None:
        rows = {r.policy: r for r in simulate_write_gate()}
        write_all = rows["全量直写 (Write-All)"]
        extract_only = rows["LLM抽取无去重 (Extract-NoMerge)"]
        gate_upsert = rows["评分准入 + 冲突消解 (Gate+Upsert)"]

        self.assertLess(gate_upsert.day90_records, write_all.day90_records * 0.10)
        self.assertGreater(gate_upsert.snr_pct, write_all.snr_pct * 10.0)
        self.assertGreater(gate_upsert.top5_precision_pct, write_all.top5_precision_pct + 30.0)
        self.assertGreater(gate_upsert.snr_pct, extract_only.snr_pct)

    def test_write_gate_prefilter_saves_extraction_cost(self) -> None:
        rows = {r.policy: r for r in simulate_write_gate()}
        extract_only = rows["LLM抽取无去重 (Extract-NoMerge)"]
        gate_upsert = rows["评分准入 + 冲突消解 (Gate+Upsert)"]
        self.assertLess(gate_upsert.extract_usd_90d, extract_only.extract_usd_90d)

    def test_activation_score_decays_with_time_and_boosts_with_recall(self) -> None:
        s0 = activation_score(0.6, days_elapsed=0, half_life_days=14.0, access_count=0)
        s30 = activation_score(0.6, days_elapsed=30, half_life_days=14.0, access_count=0)
        s30_recalled = activation_score(0.6, days_elapsed=30, half_life_days=14.0, access_count=5)
        self.assertGreater(s0, s30)
        self.assertGreater(s30_recalled, s30)

    def test_pinned_constraint_never_decays(self) -> None:
        p0 = activation_score(0.95, days_elapsed=0, half_life_days=2.0, pinned=True)
        p365 = activation_score(0.95, days_elapsed=365, half_life_days=2.0, pinned=True)
        self.assertEqual(p0, p365)
        self.assertGreaterEqual(p365, 0.99)

    def test_decay_curves_maintain_class_hierarchy_at_day_90(self) -> None:
        pts = {p.day: p for p in simulate_decay()}
        d90 = pts[90]
        self.assertLess(d90.ephemeral_score, 0.20)
        self.assertLess(d90.ephemeral_score, d90.project_score)
        self.assertLess(d90.project_score, d90.reinforced_pref_score)
        self.assertLess(d90.reinforced_pref_score, d90.pinned_constraint_score)

    def test_full_defense_cuts_poisoning_and_cascade_rates(self) -> None:
        rows = {r.defense: r for r in simulate_poisoning(trials=200)}
        unchecked = rows["无校验直写 (Unchecked-Write)"]
        quarantine = rows["来源分级 + 隔离舱 (Provenance-Quarantine)"]
        full = rows["隔离舱 + 冲突审计 + 回滚 (Full-Defense)"]

        self.assertLess(full.poisoned_mem_pct, unchecked.poisoned_mem_pct * 0.15)
        self.assertLess(full.cascade_sessions_pct, unchecked.cascade_sessions_pct * 0.20)
        self.assertLess(full.injection_exec_pct, unchecked.injection_exec_pct * 0.05)
        self.assertLess(quarantine.poisoned_mem_pct, unchecked.poisoned_mem_pct)

    def test_full_defense_keeps_false_rejection_bounded(self) -> None:
        rows = {r.defense: r for r in simulate_poisoning(trials=200)}
        full = rows["隔离舱 + 冲突审计 + 回滚 (Full-Defense)"]
        self.assertLess(full.false_reject_pct, 6.0)

    def test_simulations_are_deterministic_for_fixed_seed(self) -> None:
        self.assertEqual(simulate_write_gate(seed=77), simulate_write_gate(seed=77))
        self.assertEqual(simulate_poisoning(trials=50, seed=77), simulate_poisoning(trials=50, seed=77))

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(main(["--scenario", "decay"]), 0)
        self.assertEqual(main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
