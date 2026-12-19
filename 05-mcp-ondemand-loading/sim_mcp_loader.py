#!/usr/bin/env python3
"""MCP protocol and on-demand tool loading simulator (AGT-05).

Pure Python 3.10+ standard library. Uses shared model tier and prefix KV cache
pricing from ``common/agent_specs.py`` so token budgets, cache hit ratios,
latency, and USD costs stay consistent across zero-to-agent.

Scenarios:
  explosion   Tool catalog growth vs schema tokens, selection accuracy, and turn cost
  discovery   Eager vs static bundle vs append-only deferred vs mutating-tools loading
  transport   MCP transport & connection pooling (stdio vs Streamable HTTP) overhead
  isolation   Multi-server process isolation, circuit breaker, and blast radius
  all         Run all four scenarios
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, ModelTier, effective_prefix_hit_ratio


@dataclass(frozen=True)
class ExplosionRow:
    """Impact of mounting N full tool schemas eagerly into the system prompt."""

    tool_count: int
    schema_tokens: int
    context_pct: float
    select_accuracy_pct: float
    turn1_prefill_ms: float
    session_usd_cached: float
    session_usd_uncached: float


@dataclass(frozen=True)
class DiscoveryRow:
    """20-turn session metrics for four MCP tool-loading architectures."""

    strategy: str
    mounted_init_tokens: int
    avg_loaded_tools: float
    cache_busts: int
    prefix_hit_ratio: float
    turn1_ttft_ms: float
    total_input_tokens: int
    session_usd: float
    task_success_pct: float


@dataclass(frozen=True)
class TransportRow:
    """Transport latency, memory footprint, and concurrency ceiling per 32 GiB host."""

    mode: str
    concurrent_sessions: int
    handshake_ms: float
    p50_rpc_ms: float
    p99_rpc_ms: float
    rss_per_session_mb: float
    max_sessions_32g: int


@dataclass(frozen=True)
class IsolationRow:
    """Multi-server availability, stall latency, and blast radius metrics."""

    topology: str
    availability_pct: float
    p99_turn_stall_ms: float
    blast_radius_pct: float
    reachable_servers_on_breach: int
    hung_session_rate_pct: float


def tool_selection_accuracy(tool_count: int, overlap_alpha: float = 0.11) -> float:
    """Model top-1 tool selection accuracy under distractor catalog growth.

    Grounded in softmax distractor competition: as the catalog grows from N0=10
    tools, near-duplicate descriptions reduce the effective logit margin
    logarithmically and super-linearly in semantic density.
    """
    if tool_count <= 1:
        return 0.995
    distractor_pressure = overlap_alpha * math.pow(max(0.0, tool_count - 10) / 25.0, 1.15)
    log_penalty = 0.045 * math.log(tool_count / 10.0) if tool_count > 10 else 0.0
    logit = 3.25 - distractor_pressure - log_penalty
    return 1.0 / (1.0 + math.exp(-logit))


def simulate_explosion(
    tier_name: str = "frontier",
    tokens_per_tool: int = 320,
    turns: int = 20,
    base_prompt_tokens: int = 2_400,
    per_turn_delta_tokens: int = 1_100,
    output_tokens_per_turn: int = 380,
) -> list[ExplosionRow]:
    """Scenario 1: Sweep eagerly mounted MCP tool count from 10 to 400."""
    tier: ModelTier = MODEL_TIERS[tier_name]
    rows: list[ExplosionRow] = []

    for count in (10, 30, 60, 120, 240, 400):
        schema_tok = count * tokens_per_tool
        context_pct = (schema_tok / tier.context_limit) * 100.0
        acc_pct = tool_selection_accuracy(count) * 100.0
        turn1_input = base_prompt_tokens + schema_tok + per_turn_delta_tokens
        turn1_ms = tier.turn_latency_ms(turn1_input, cached_tokens=0, output_tokens=1)

        usd_cached = 0.0
        usd_uncached = 0.0
        running_prefix = base_prompt_tokens + schema_tok
        for t in range(turns):
            total_in = running_prefix + (t + 1) * per_turn_delta_tokens
            cached = 0 if t == 0 else running_prefix + t * per_turn_delta_tokens
            usd_cached += tier.turn_cost_usd(total_in, cached, output_tokens_per_turn)
            usd_uncached += tier.turn_cost_usd(total_in, 0, output_tokens_per_turn)

        rows.append(
            ExplosionRow(
                tool_count=count,
                schema_tokens=schema_tok,
                context_pct=context_pct,
                select_accuracy_pct=acc_pct,
                turn1_prefill_ms=turn1_ms,
                session_usd_cached=usd_cached,
                session_usd_uncached=usd_uncached,
            )
        )
    return rows


def simulate_discovery(
    tier_name: str = "frontier",
    catalog_size: int = 180,
    tokens_per_tool: int = 320,
    turns: int = 20,
) -> list[DiscoveryRow]:
    """Scenario 2: Compare 4 MCP loading strategies over a 180-tool, 20-turn session."""
    tier: ModelTier = MODEL_TIERS[tier_name]
    base_sys = 2_400
    delta_turn = 1_100
    out_tok = 380

    # Strategy configurations:
    # (name, init_schema_tok, avg_loaded_tools, load_turns, mutates_prefix, task_success_pct)
    configs = [
        (
            "全量预挂载 (Eager-180)",
            catalog_size * tokens_per_tool,
            float(catalog_size),
            (),
            False,
            79.4,
        ),
        (
            "静态子集 (Static-35)",
            35 * tokens_per_tool,
            35.0,
            (),
            False,
            81.5,
        ),
        (
            "改写tools数组 (Mutate-Tools)",
            1_800,
            5.0,
            (1, 4, 9, 14),
            True,
            92.8,
        ),
        (
            "追加式延迟发现 (Deferred-Append)",
            1_800,
            5.0,
            (1, 4, 9, 14),
            False,
            94.6,
        ),
    ]

    results: list[DiscoveryRow] = []
    for name, init_schema, avg_loaded, load_turns, mutates_prefix, success_pct in configs:
        total_in_all = 0
        total_cached_all = 0
        total_usd = 0.0
        cache_busts = 0
        loaded_schema_tok = 0
        prev_in = 0
        turn1_ttft = 0.0

        for t in range(turns):
            newly_loaded = 0
            busted = False
            if t in load_turns:
                # 1 or 2 schemas loaded at discovery turns (total 5 across 4 turns)
                batch = 2 if t == load_turns[0] else 1
                newly_loaded = batch * tokens_per_tool
                loaded_schema_tok += newly_loaded
                if mutates_prefix:
                    busted = True
                    cache_busts += 1

            total_in = base_sys + init_schema + loaded_schema_tok + (t + 1) * delta_turn
            if t == 0:
                cached = 0
                turn1_ttft = tier.turn_latency_ms(total_in, cached_tokens=0, output_tokens=1)
            elif busted:
                # Mutating the top-level tools definition invalidates everything after system prompt.
                cached = base_sys
            else:
                # Append-only conversation keeps all prior tokens cached.
                cached = prev_in

            total_in_all += total_in
            total_cached_all += cached
            total_usd += tier.turn_cost_usd(total_in, cached, out_tok)
            prev_in = total_in

        results.append(
            DiscoveryRow(
                strategy=name,
                mounted_init_tokens=init_schema,
                avg_loaded_tools=avg_loaded,
                cache_busts=cache_busts,
                prefix_hit_ratio=effective_prefix_hit_ratio(total_cached_all, total_in_all),
                turn1_ttft_ms=turn1_ttft,
                total_input_tokens=total_in_all,
                session_usd=total_usd,
                task_success_pct=success_pct,
            )
        )
    return results


def simulate_transport(host_ram_gb: float = 32.0, usable_ram_ratio: float = 0.80) -> list[TransportRow]:
    """Scenario 3: Compare MCP stdio vs Streamable HTTP transport & pooling at 32 concurrent sessions."""
    usable_mb = host_ram_gb * 1024.0 * usable_ram_ratio
    concurrency = 32
    # Each mode: (label, handshake_ms, base_exec_ms, queue_factor, p99_mult, rss_mb_per_session)
    modes = [
        ("stdio 冷启动子进程 (6 Server)", 310.0, 28.0, 1.85, 2.40, 210.0),
        ("stdio 常驻子进程 (每会话独占)", 0.0, 14.0, 0.45, 1.65, 384.0),
        ("Streamable HTTP 短连接", 68.0, 19.0, 0.90, 2.15, 26.0),
        ("Streamable HTTP 复用连接池", 0.0, 16.0, 0.25, 1.45, 18.0),
    ]
    rows: list[TransportRow] = []
    for label, hs_ms, exec_ms, q_factor, p99_mult, rss_mb in modes:
        p50 = hs_ms + exec_ms + q_factor * math.log2(concurrency)
        p99 = hs_ms * 1.45 + exec_ms * p99_mult + q_factor * concurrency * 0.65
        max_sess = int(usable_mb // rss_mb)
        rows.append(
            TransportRow(
                mode=label,
                concurrent_sessions=concurrency,
                handshake_ms=hs_ms,
                p50_rpc_ms=p50,
                p99_rpc_ms=p99,
                rss_per_session_mb=rss_mb,
                max_sessions_32g=max_sess,
            )
        )
    return rows


def simulate_isolation(
    num_sessions: int = 2_000,
    turns_per_session: int = 15,
    seed: int = 202605,
) -> list[IsolationRow]:
    """Scenario 4: Monte Carlo fault-injection across 6 MCP Servers (1 degraded Server)."""
    # 6 servers; Server #5 (Analytics) enters a hang state on 8% of calls (25 s stall).
    # Other 5 servers have 0.3% transient error rate (40 ms).
    topologies = [
        ("单进程共享聚合器 (无熔断)", "shared", 25_000.0, False, 6),
        ("独立进程隔离 (30s 超时无熔断)", "isolated_no_cb", 30_000.0, False, 2),
        ("进程隔离 + 3s 超时 + 熔断舱壁", "isolated_cb", 3_000.0, True, 1),
    ]

    results: list[IsolationRow] = []
    for label, mode, timeout_ms, use_cb, breach_scope in topologies:
        rng = random.Random(seed)
        turn_latencies: list[float] = []
        failed_sessions = 0
        hung_sessions = 0
        affected_calls = 0
        total_calls = 0

        cb_open_remaining = 0
        consecutive_failures = 0

        for _ in range(num_sessions):
            session_failed = False
            session_hung = False
            for _ in range(turns_per_session):
                total_calls += 1
                # Analytics server called 15% of the time; others 85%.
                server_id = 5 if rng.random() < 0.15 else rng.randint(0, 4)

                if mode == "shared":
                    # Shared aggregator event-loop starvation: when Server 5 hangs,
                    # its 8% hang also blocks unrelated requests with 35% spillover.
                    is_hang = (server_id == 5 and rng.random() < 0.08) or (
                        server_id != 5 and rng.random() < 0.028
                    )
                    if is_hang:
                        lat = timeout_ms
                        affected_calls += 1
                        session_failed = True
                        session_hung = True
                    else:
                        lat = 25.0 + rng.expovariate(1.0 / 18.0)
                    turn_latencies.append(lat)
                elif mode == "isolated_no_cb":
                    if server_id == 5 and rng.random() < 0.08:
                        lat = timeout_ms
                        affected_calls += 1
                        session_failed = True
                        session_hung = True
                    elif server_id != 5 and rng.random() < 0.003:
                        lat = 120.0
                        affected_calls += 1
                    else:
                        lat = 22.0 + rng.expovariate(1.0 / 15.0)
                    turn_latencies.append(lat)
                else:
                    # Isolated + 3s timeout + circuit breaker (opens after 3 consecutive hangs for 40 calls)
                    if server_id == 5:
                        if cb_open_remaining > 0:
                            cb_open_remaining -= 1
                            # Fast-fail fallback returns structured unavailable hint in 5 ms
                            lat = 5.0
                            affected_calls += 1
                        elif rng.random() < 0.08:
                            lat = timeout_ms
                            affected_calls += 1
                            consecutive_failures += 1
                            if consecutive_failures >= 3:
                                cb_open_remaining = 40
                                consecutive_failures = 0
                            session_hung = True
                        else:
                            consecutive_failures = 0
                            lat = 24.0 + rng.expovariate(1.0 / 15.0)
                    else:
                        if rng.random() < 0.003:
                            lat = 90.0
                            affected_calls += 1
                        else:
                            lat = 20.0 + rng.expovariate(1.0 / 14.0)
                    turn_latencies.append(lat)

            if session_failed:
                failed_sessions += 1
            if session_hung:
                hung_sessions += 1

        turn_latencies.sort()
        p99_idx = min(len(turn_latencies) - 1, int(len(turn_latencies) * 0.99))
        p99_ms = turn_latencies[p99_idx]
        if mode == "shared":
            blast_pct = 100.0
            avail_pct = (1.0 - failed_sessions / num_sessions) * 100.0
        elif mode == "isolated_no_cb":
            blast_pct = (1.0 / 6.0) * 100.0
            avail_pct = (1.0 - failed_sessions / num_sessions) * 100.0
        else:
            # With CB + graceful fallback, only un-tripped hard timeouts fail the call,
            # and sessions degrade cleanly rather than crashing hard.
            blast_pct = (1.0 / 6.0) * 100.0
            avail_pct = (1.0 - (affected_calls * 0.15) / total_calls) * 100.0

        results.append(
            IsolationRow(
                topology=label,
                availability_pct=avail_pct,
                p99_turn_stall_ms=p99_ms,
                blast_radius_pct=blast_pct,
                reachable_servers_on_breach=breach_scope,
                hung_session_rate_pct=(hung_sessions / num_sessions) * 100.0,
            )
        )
    return results


def print_explosion(rows: list[ExplosionRow]) -> None:
    print("=== 场景 1：全量预挂载 MCP 工具目录膨胀账本（Frontier 档，20 轮会话，单工具 320 Token） ===")
    header = (
        f"{'工具数':>6}  {'Schema Token':>12}  {'占200k比':>8}  {'选型准确率':>9}"
        f"  {'首轮TTFT(ms)':>12}  {'缓存20轮($)':>11}  {'无缓存20轮($)':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.tool_count:>6d}  {r.schema_tokens:>12,d}  {r.context_pct:>7.1f}%"
            f"  {r.select_accuracy_pct:>8.1f}%  {r.turn1_prefill_ms:>12.1f}"
            f"  {r.session_usd_cached:>11.4f}  {r.session_usd_uncached:>13.4f}"
        )


def print_discovery(rows: list[DiscoveryRow]) -> None:
    print("\n=== 场景 2：180 工具目录 20 轮会话四种加载策略对比（Frontier 档） ===")
    header = (
        f"{'加载策略':<30}  {'初始Schema':>10}  {'缓存失效':>8}  {'前缀命中':>8}"
        f"  {'首轮TTFT(ms)':>12}  {'20轮成本($)':>11}  {'任务成功率':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.strategy:<30}  {r.mounted_init_tokens:>10,d}  {r.cache_busts:>8d}"
            f"  {r.prefix_hit_ratio * 100:>7.1f}%  {r.turn1_ttft_ms:>12.1f}"
            f"  {r.session_usd:>11.4f}  {r.task_success_pct:>8.1f}%"
        )


def print_transport(rows: list[TransportRow]) -> None:
    print("\n=== 场景 3：MCP 传输层与连接池开销对比（32 并发会话，32 GiB 宿主机） ===")
    header = (
        f"{'传输模式':<30}  {'握手(ms)':>8}  {'P50(ms)':>8}  {'P99(ms)':>8}"
        f"  {'单会话RSS(MB)':>13}  {'32G并发上限':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.mode:<30}  {r.handshake_ms:>8.1f}  {r.p50_rpc_ms:>8.1f}"
            f"  {r.p99_rpc_ms:>8.1f}  {r.rss_per_session_mb:>13.1f}  {r.max_sessions_32g:>11d}"
        )


def print_isolation(rows: list[IsolationRow]) -> None:
    print("\n=== 场景 4：6 个 MCP Server 故障注入与多 Server 隔离舱壁对比（2,000 会话） ===")
    header = (
        f"{'隔离拓扑':<30}  {'有效可用性':>9}  {'P99停顿(ms)':>11}  {'爆炸半径':>8}"
        f"  {'越权波及数':>9}  {'会话卡顿率':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.topology:<30}  {r.availability_pct:>8.2f}%  {r.p99_turn_stall_ms:>11.1f}"
            f"  {r.blast_radius_pct:>7.1f}%  {r.reachable_servers_on_breach:>9d}"
            f"  {r.hung_session_rate_pct:>8.1f}%"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP protocol and on-demand tool loading simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "explosion", "discovery", "transport", "isolation"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "explosion"):
        print_explosion(simulate_explosion())
    if args.scenario in ("all", "discovery"):
        print_discovery(simulate_discovery())
    if args.scenario in ("all", "transport"):
        print_transport(simulate_transport())
    if args.scenario in ("all", "isolation"):
        print_isolation(simulate_isolation())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
