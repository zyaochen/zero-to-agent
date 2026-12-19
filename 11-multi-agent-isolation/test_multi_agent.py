"""Unit tests for AGT-11 multi-agent orchestration and context isolation simulator."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sim_multi_agent as sim


class TestMultiAgentSimulator(unittest.TestCase):
    def test_tiered_isolation_slashes_peak_context_and_cost(self) -> None:
        single = sim.simulate_context_isolation("single_agent_flat")
        fast_multi = sim.simulate_context_isolation("multi_fast_worker")
        self.assertGreater(single.peak_context_k, 100.0)
        self.assertLess(fast_multi.peak_context_k, 25.0)
        self.assertGreater(fast_multi.cost_saving_pct, 60.0)
        self.assertGreater(fast_multi.speedup_vs_single, 3.0)

    def test_homogeneous_multi_still_beats_single_via_context_isolation(self) -> None:
        single = sim.simulate_context_isolation("single_agent_flat")
        homo = sim.simulate_context_isolation("multi_homogeneous")
        self.assertLess(homo.total_input_k, single.total_input_k * 0.4)
        self.assertLess(homo.wall_time_s, single.wall_time_s * 0.5)

    def test_single_agent_kv_prefix_cache_grows_monotonically_across_modules(self) -> None:
        cached = sim.trace_single_agent_cached_tokens(modules=8, turns_per_module=3)
        self.assertEqual(len(cached), 24)
        self.assertEqual(cached[0], 0)
        # Strictly increasing across every turn and module switch; never resets to base_sys (5,000).
        for idx in range(1, len(cached)):
            self.assertGreater(cached[idx], cached[idx - 1])
        # Verify module boundaries (turn 3, 6, 9, ...) retain full prior accumulated context.
        for boundary in range(3, len(cached), 3):
            self.assertGreater(cached[boundary], 15_000)

    def test_coord_tax_k1_has_no_merge_overhead(self) -> None:
        k1 = sim.simulate_coordination_tax(1)
        self.assertEqual(k1.effective_speedup, 1.0)
        self.assertEqual(k1.parallel_wall_s, 160.0)
        self.assertEqual(k1.coord_tax_usd, 0.0)

    def test_coord_tax_exhibits_speedup_peak_before_k16(self) -> None:
        rows = {r.fanout_k: r for r in sim.run_coord_tax_scenario()}
        self.assertGreater(rows[6].effective_speedup, rows[1].effective_speedup)
        self.assertGreater(rows[6].effective_speedup, rows[16].effective_speedup)
        self.assertGreater(rows[16].conflict_rework_pct, rows[6].conflict_rework_pct * 5.0)

    def test_coord_tax_grows_monotonically_with_fanout(self) -> None:
        rows = sim.run_coord_tax_scenario()
        taxes = [r.coord_tax_usd for r in rows]
        self.assertEqual(taxes, sorted(taxes))
        self.assertGreater(taxes[-1], taxes[0] + 0.4)

    def test_free_text_attenuates_sharply_over_3_hops(self) -> None:
        ft3 = sim.simulate_information_attenuation("free_text_summary", hops=3)
        ptr3 = sim.simulate_information_attenuation("artifact_ref_pointer", hops=3)
        self.assertLess(ft3.fidelity_pct, 50.0)
        self.assertGreater(ptr3.fidelity_pct, 90.0)
        self.assertGreater(ft3.rework_multiplier, ptr3.rework_multiplier * 2.0)

    def test_structured_schema_outperforms_free_text_at_every_hop(self) -> None:
        for hops in (1, 2, 3, 4):
            ft = sim.simulate_information_attenuation("free_text_summary", hops=hops)
            sc = sim.simulate_information_attenuation("structured_schema", hops=hops)
            self.assertGreater(sc.fidelity_pct, ft.fidelity_pct)
            self.assertLess(sc.handoff_tokens, ft.handoff_tokens)

    def test_supervisor_fanout_dominates_peer_debate_on_cost_and_wall(self) -> None:
        fanout = sim.simulate_topology("supervisor_fanout")
        debate = sim.simulate_topology("peer_debate_mesh")
        self.assertLess(fanout.total_cost_usd, debate.total_cost_usd * 0.4)
        self.assertLess(fanout.wall_time_s, debate.wall_time_s)
        self.assertGreater(fanout.pass_rate_pct, debate.pass_rate_pct)

    def test_staged_pipeline_keeps_lower_peak_context_than_single_agent(self) -> None:
        single = sim.simulate_topology("single_supervisor_only")
        pipe = sim.simulate_topology("staged_pipeline")
        self.assertLess(pipe.peak_context_k, single.peak_context_k * 0.4)
        self.assertLess(pipe.total_cost_usd, single.total_cost_usd)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            sim.simulate_context_isolation("unknown")
        with self.assertRaises(ValueError):
            sim.simulate_coordination_tax(0)
        with self.assertRaises(ValueError):
            sim.simulate_information_attenuation("free_text_summary", 0)
        with self.assertRaises(ValueError):
            sim.simulate_topology("unknown")

    def test_all_scenario_runners_return_expected_counts(self) -> None:
        self.assertEqual(len(sim.run_isolation_scenario()), 4)
        self.assertEqual(len(sim.run_coord_tax_scenario()), 7)
        self.assertEqual(len(sim.run_attenuation_scenario()), 12)
        self.assertEqual(len(sim.run_topology_scenario()), 4)

    def test_cli_smoke_all_scenarios(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(HERE / "sim_multi_agent.py"), "--scenario", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Scenario 1:", proc.stdout)
        self.assertIn("Scenario 4:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
