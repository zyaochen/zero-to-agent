"""Unit tests for AGT-05 MCP protocol & on-demand tool loading simulator."""

from __future__ import annotations

import unittest

from sim_mcp_loader import (
    main,
    simulate_discovery,
    simulate_explosion,
    simulate_isolation,
    simulate_transport,
    tool_selection_accuracy,
)


class TestMcpLoader(unittest.TestCase):
    def test_selection_accuracy_monotonically_decreases(self) -> None:
        accs = [tool_selection_accuracy(n) for n in (1, 10, 30, 60, 120, 240, 400)]
        for idx in range(len(accs) - 1):
            self.assertGreater(accs[idx], accs[idx + 1])
        self.assertGreater(accs[0], 0.99)
        self.assertLess(accs[-1], 0.85)

    def test_explosion_schema_tokens_scale_linearly(self) -> None:
        rows = simulate_explosion(tokens_per_tool=320)
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row.schema_tokens, row.tool_count * 320)
            self.assertLess(row.session_usd_cached, row.session_usd_uncached)

    def test_explosion_context_and_cost_increase_with_tools(self) -> None:
        rows = simulate_explosion()
        for idx in range(len(rows) - 1):
            prev, nxt = rows[idx], rows[idx + 1]
            self.assertLess(prev.context_pct, nxt.context_pct)
            self.assertLess(prev.turn1_prefill_ms, nxt.turn1_prefill_ms)
            self.assertLess(prev.session_usd_cached, nxt.session_usd_cached)
            self.assertGreater(prev.select_accuracy_pct, nxt.select_accuracy_pct)

    def test_deferred_append_beats_eager_and_mutating_on_cost(self) -> None:
        rows = {r.strategy: r for r in simulate_discovery()}
        eager = rows["全量预挂载 (Eager-180)"]
        mutate = rows["改写tools数组 (Mutate-Tools)"]
        append = rows["追加式延迟发现 (Deferred-Append)"]

        self.assertLess(append.session_usd, eager.session_usd * 0.5)
        self.assertLess(append.session_usd, mutate.session_usd)
        self.assertEqual(append.cache_busts, 0)
        self.assertGreater(mutate.cache_busts, 0)

    def test_deferred_append_preserves_high_prefix_hit_ratio(self) -> None:
        rows = {r.strategy: r for r in simulate_discovery()}
        mutate = rows["改写tools数组 (Mutate-Tools)"]
        append = rows["追加式延迟发现 (Deferred-Append)"]
        self.assertGreater(append.prefix_hit_ratio, mutate.prefix_hit_ratio)
        self.assertGreater(append.prefix_hit_ratio, 0.85)
        self.assertGreater(append.task_success_pct, rows["全量预挂载 (Eager-180)"].task_success_pct)

    def test_deferred_append_cuts_turn1_ttft(self) -> None:
        rows = {r.strategy: r for r in simulate_discovery()}
        eager = rows["全量预挂载 (Eager-180)"]
        append = rows["追加式延迟发现 (Deferred-Append)"]
        self.assertLess(append.turn1_ttft_ms, eager.turn1_ttft_ms * 0.25)

    def test_transport_pooled_http_beats_stdio_cold_latency(self) -> None:
        rows = {r.mode: r for r in simulate_transport()}
        cold = rows["stdio 冷启动子进程 (6 Server)"]
        pooled = rows["Streamable HTTP 复用连接池"]
        self.assertLess(pooled.p50_rpc_ms, cold.p50_rpc_ms * 0.15)
        self.assertLess(pooled.p99_rpc_ms, cold.p99_rpc_ms * 0.15)
        self.assertEqual(pooled.handshake_ms, 0.0)

    def test_transport_pooled_http_supports_highest_concurrency(self) -> None:
        rows = {r.mode: r for r in simulate_transport()}
        stdio_persist = rows["stdio 常驻子进程 (每会话独占)"]
        pooled = rows["Streamable HTTP 复用连接池"]
        self.assertGreater(pooled.max_sessions_32g, stdio_persist.max_sessions_32g * 15)
        self.assertLess(pooled.rss_per_session_mb, stdio_persist.rss_per_session_mb)

    def test_isolation_circuit_breaker_reduces_p99_stall_and_blast_radius(self) -> None:
        rows = {r.topology: r for r in simulate_isolation(num_sessions=1_000)}
        shared = rows["单进程共享聚合器 (无熔断)"]
        no_cb = rows["独立进程隔离 (30s 超时无熔断)"]
        with_cb = rows["进程隔离 + 3s 超时 + 熔断舱壁"]

        self.assertGreater(shared.blast_radius_pct, with_cb.blast_radius_pct)
        self.assertLess(with_cb.p99_turn_stall_ms, no_cb.p99_turn_stall_ms * 0.2)
        self.assertGreater(with_cb.availability_pct, shared.availability_pct)
        self.assertEqual(with_cb.reachable_servers_on_breach, 1)

    def test_isolation_is_deterministic_for_fixed_seed(self) -> None:
        run_a = simulate_isolation(num_sessions=400, seed=42)
        run_b = simulate_isolation(num_sessions=400, seed=42)
        self.assertEqual(run_a, run_b)

    def test_explosion_supports_other_model_tiers(self) -> None:
        fast_rows = simulate_explosion(tier_name="fast")
        frontier_rows = simulate_explosion(tier_name="frontier")
        self.assertLess(fast_rows[0].session_usd_cached, frontier_rows[0].session_usd_cached)
        self.assertGreater(fast_rows[-1].context_pct, frontier_rows[-1].context_pct)

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(main(["--scenario", "explosion"]), 0)
        self.assertEqual(main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
