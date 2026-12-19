#!/usr/bin/env python3
"""Production LLM gateway, SLO/cost routing, multi-model failover, quota, and 12-item launch gate simulator.

Covers:
  1. routing: Full Frontier vs round-robin vs 3-tier semantic routing + prefix-cache affinity vs self-hosted MoE.
  2. failover: Direct retry vs dual-region same-tier vs 3-tier circuit-breaker failover during outage.
  3. quota: Unisolated shared pool vs 3-axis (TPM/RPM/daily USD) tenant isolation under 8x noisy burst.
  4. checklist: 12-item production launch checklist (G01-G12) scorecard across 3 release candidates.

Pure Python 3.10+ standard library. References common/agent_specs.py for model tiers and cache hit ratios.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, effective_prefix_hit_ratio


@dataclass(frozen=True)
class RoutingRow:
    policy: str
    cache_hit_pct: float
    avg_cost_per_task_usd: float
    monthly_cost_1m_usd: float
    p95_latency_s: float
    quality_pass_pct: float


@dataclass(frozen=True)
class FailoverRow:
    policy: str
    availability_pct: float
    p99_latency_s: float
    error_budget_burn_x: float
    degraded_share_pct: float
    quality_floor_pct: float


@dataclass(frozen=True)
class QuotaRow:
    mode: str
    tenant: str
    priority: str
    demand_tpm_k: float
    served_pct: float
    p99_wait_ms: float
    daily_spend_usd: float
    budget_breached: bool


@dataclass(frozen=True)
class LaunchGateItem:
    code: str
    domain: str
    severity: str
    title: str
    threshold: str


@dataclass(frozen=True)
class ReleaseAuditRow:
    build_id: str
    passed_items: int
    total_items: int
    p0_blockers: int
    availability_pct: float
    cache_hit_pct: float
    rollback_rto_min: float
    verdict: str


LAUNCH_CHECKLIST: tuple[LaunchGateItem, ...] = (
    LaunchGateItem("G01", "Gateway", "P0", "Multi-provider circuit breaker & 3-tier failover", "Avail >= 99.90%"),
    LaunchGateItem("G02", "Gateway", "P0", "3-axis tenant quota (TPM/RPM/daily USD)", "P0 noisy drop = 0%"),
    LaunchGateItem("G03", "Gateway", "P1", "Prefix-cache affinity consistent hashing", "Cache hit >= 72%"),
    LaunchGateItem("G04", "Context", "P0", "4-zone token budget & hard context ceiling", "Overflow = 0%"),
    LaunchGateItem("G05", "Context", "P1", "Deterministic compaction summary recall check", "Fact recall >= 95%"),
    LaunchGateItem("G06", "Context", "P1", "MCP tool schema lazy loading & token cap", "Tool schema <= 12%"),
    LaunchGateItem("G07", "Runtime", "P0", "Sandbox syscall/network isolation & approval gate", "Escape/unauth = 0"),
    LaunchGateItem("G08", "Runtime", "P0", "Idempotency keys & WAL crash recovery drill", "Dup side effect = 0"),
    LaunchGateItem("G09", "Runtime", "P1", "3-tier timeout (step/heartbeat/global) & backpressure", "Zombie leak <= 0.1%"),
    LaunchGateItem("G10", "Governance", "P0", "4-layer OTel Trace with PII redaction & tail sampling", "P0 capture = 100%"),
    LaunchGateItem("G11", "Governance", "P0", "CI offline Eval gate (paired test + Pass^k floor)", "Pass^3 >= 70%"),
    LaunchGateItem("G12", "Governance", "P1", "Automated canary rollback drill & runbook", "Rollback RTO <= 5m"),
)


def simulate_gateway_routing(
    monthly_tasks: int = 1_000_000,
) -> list[RoutingRow]:
    """Compare 4 gateway routing + cache-affinity policies across a 3-class traffic mix."""
    # Traffic mix:
    # - 45% Simple (classify/extract/lookup): 2 turns, 8k in, 220 out
    # - 40% Standard (multi-step tool execution): 4 turns, 16k in, 420 out
    # - 15% Complex (deep reasoning/architecture): 6 turns, 28k in, 680 out
    mix = [
        ("simple", 0.45, 2, 8_000, 220),
        ("standard", 0.40, 4, 16_000, 420),
        ("complex", 0.15, 6, 28_000, 680),
    ]

    # Policies: (name, tier_map, prefix_hit_target, quality_pass_pct)
    policies = [
        (
            "All-Frontier Direct",
            {"simple": "frontier", "standard": "frontier", "complex": "frontier"},
            0.55,
            92.8,
        ),
        (
            "Round-Robin (No Affinity)",
            {"simple": "fast", "standard": "balanced", "complex": "frontier"},
            0.22,
            91.4,
        ),
        (
            "3-Tier Semantic + Cache Affinity",
            {"simple": "fast", "standard": "balanced", "complex": "frontier"},
            0.80,
            92.1,
        ),
        (
            "Self-Hosted MoE + Frontier Escalation",
            {"simple": "self-hosted-moe", "standard": "self-hosted-moe", "complex": "frontier"},
            0.78,
            89.6,
        ),
    ]

    rows: list[RoutingRow] = []
    for name, tmap, hit_target, qual in policies:
        weighted_cost = 0.0
        total_in_weighted = 0.0
        total_cached_weighted = 0.0
        # P95 latency is dominated by the upper tail of complex/standard turns
        latencies: list[tuple[float, float]] = []
        for cls_name, share, turns, in_tok, out_tok in mix:
            tier = MODEL_TIERS[tmap[cls_name]]
            cached_tok = int(in_tok * hit_target)
            c = turns * tier.turn_cost_usd(in_tok, cached_tok, out_tok)
            lat_s = (turns * tier.turn_latency_ms(in_tok, cached_tok, out_tok)) / 1000.0
            weighted_cost += share * c
            total_in_weighted += share * turns * in_tok
            total_cached_weighted += share * turns * cached_tok
            # Model 1.25x tail factor on complex / standard for P95 approximation
            latencies.append((share, lat_s * 1.25))

        eff_hit = effective_prefix_hit_ratio(int(total_cached_weighted), int(total_in_weighted))
        # P95 lands inside the top 15% complex bucket
        p95_s = latencies[-1][1]
        rows.append(
            RoutingRow(
                policy=name,
                cache_hit_pct=round(eff_hit * 100.0, 1),
                avg_cost_per_task_usd=round(weighted_cost, 4),
                monthly_cost_1m_usd=round(weighted_cost * monthly_tasks, 0),
                p95_latency_s=round(p95_s, 1),
                quality_pass_pct=qual,
            )
        )
    return rows


def simulate_multimodel_failover(
    n_requests: int = 12_000,
    seed: int = 1602,
) -> list[FailoverRow]:
    """Simulate 60-minute window with a 10-minute primary provider brownout (60% 429/503 failure)."""
    # 99.9% monthly SLO error budget = 0.1% failed requests -> burn rate = failure_rate / 0.001
    # Window: 60 minutes, 200 req/min = 12,000 requests.
    # Minutes 15..24 (10 min = 2,000 req): primary Frontier region has 60% failure; backup region 4%;
    # balanced tier 0.4%; self-hosted MoE 0.2%.
    rng = random.Random(seed)
    req_states: list[tuple[bool, bool, bool, bool, bool]] = []
    for i in range(n_requests):
        minute = i // 200
        in_outage = 15 <= minute < 25
        p_fail_primary = 0.60 if in_outage else 0.0005
        p_fail_backup = 0.04 if in_outage else 0.0005
        p_fail_balanced = 0.004 if in_outage else 0.0003
        p_fail_moe = 0.002 if in_outage else 0.0002
        req_states.append(
            (
                in_outage,
                rng.random() < p_fail_primary,
                rng.random() < p_fail_backup,
                rng.random() < p_fail_balanced,
                rng.random() < p_fail_moe,
            )
        )

    policies = [
        ("Direct + 2x Client Retry", 0),
        ("Dual-Region Same Tier", 1),
        ("3-Tier Circuit Breaker Chain", 2),
    ]

    rows: list[FailoverRow] = []
    for name, mode in policies:
        succeeded = 0
        degraded = 0
        lats: list[float] = []
        cb_open = False
        consec_fail = 0

        for in_outage, f_pri, f_bak, f_bal, f_moe in req_states:
            if mode == 0:
                # Retry primary twice; correlated brownout still fails ~36% of outage traffic
                ok = (not f_pri) or (rng.random() > (0.60 if in_outage else 0.01))
                lat = 4.2 if not f_pri else (14.5 if ok else 24.0)
                if ok:
                    succeeded += 1
                lats.append(lat)
            elif mode == 1:
                if not f_pri:
                    succeeded += 1
                    lats.append(4.2)
                elif not f_bak:
                    succeeded += 1
                    lats.append(6.4)
                else:
                    lats.append(16.0)
            else:
                # Circuit breaker opens after 5 consecutive primary errors, fast-routes to backup -> balanced -> MoE
                if not cb_open:
                    if not f_pri:
                        consec_fail = 0
                        succeeded += 1
                        lats.append(4.2)
                        continue
                    consec_fail += 1
                    if consec_fail >= 5:
                        cb_open = True
                else:
                    # Periodic probe closes breaker once outage ends
                    if not in_outage and not f_pri:
                        cb_open = False
                        consec_fail = 0
                        succeeded += 1
                        lats.append(4.2)
                        continue

                # Failover chain: Frontier backup -> Balanced -> Self-Hosted MoE (with 0.30% handoff timeout floor)
                if rng.random() < 0.0030:
                    lats.append(12.0)
                elif not f_bak:
                    succeeded += 1
                    lats.append(4.8 if cb_open else 6.1)
                elif not f_bal:
                    succeeded += 1
                    degraded += 1
                    lats.append(3.9)
                elif not f_moe:
                    succeeded += 1
                    degraded += 1
                    lats.append(3.4)
                else:
                    lats.append(12.0)

        lats.sort()
        avail = succeeded / n_requests * 100.0
        fail_rate = (n_requests - succeeded) / n_requests
        burn_x = fail_rate / 0.001
        p99 = lats[int(0.99 * len(lats))]
        deg_pct = degraded / n_requests * 100.0
        qual_floor = 92.8 if mode == 0 else (92.6 if mode == 1 else 91.9)
        rows.append(
            FailoverRow(
                policy=name,
                availability_pct=round(avail, 2),
                p99_latency_s=round(p99, 1),
                error_budget_burn_x=round(burn_x, 1),
                degraded_share_pct=round(deg_pct, 2),
                quality_floor_pct=qual_floor,
            )
        )
    return rows


def simulate_tenant_quota_isolation() -> list[QuotaRow]:
    """Compare unisolated shared gateway vs 3-axis (TPM/RPM/daily USD) quota under an 8x runaway tenant."""
    # Gateway total capacity: 1,200k TPM, $500/day budget across 4 tenants:
    # - core-prod (P0): 350k TPM demand, guaranteed 450k TPM, $240/day budget
    # - dev-copilot (P1): 250k TPM demand, guaranteed 300k TPM, $130/day budget
    # - batch-etl (P2): 200k TPM demand, guaranteed 250k TPM, $70/day budget
    # - runaway-bot (P2 noisy neighbor): normal 100k TPM, suddenly loops 8x -> 800k TPM demand!
    # Total demand during incident = 1,600k TPM vs 1,200k TPM capacity (133% overload).
    # (name, priority, normal_tpm_k, incident_demand_tpm_k, cap_tpm_k, daily_budget_usd, normal_spend_usd)
    tenants = [
        ("core-prod", "P0", 350.0, 350.0, 450.0, 240.0, 185.0),
        ("dev-copilot", "P1", 250.0, 250.0, 300.0, 130.0, 108.0),
        ("batch-etl", "P2", 200.0, 200.0, 250.0, 70.0, 56.0),
        ("runaway-bot", "P2-Noisy", 100.0, 800.0, 200.0, 60.0, 60.0),
    ]
    total_cap = 1200.0
    total_demand = sum(t[3] for t in tenants)
    shared_ratio = total_cap / total_demand  # 0.75 -> everyone gets 25% HTTP 429!

    rows: list[QuotaRow] = []
    # Mode 1: Shared Pool (No Isolation)
    for name, prio, normal_tpm, demand, _, budget, normal_spend in tenants:
        served = round(shared_ratio * 100.0, 1)
        # Actual served TPM scales linearly with demand * shared_ratio vs normal_tpm
        # (for runaway-bot: 800k * 0.75 / 100k = 6.0x normal spend).
        served_tpm = demand * shared_ratio
        spend = round(normal_spend * (served_tpm / normal_tpm), 1)
        rows.append(
            QuotaRow(
                mode="Shared Pool",
                tenant=name,
                priority=prio,
                demand_tpm_k=demand,
                served_pct=served,
                p99_wait_ms=1_850.0 if prio == "P0" else 2_120.0,
                daily_spend_usd=spend,
                budget_breached=spend > budget,
            )
        )

    # Mode 2: 3-Axis Isolated Quota (TPM + RPM + Daily USD Hard Cap)
    for name, prio, normal_tpm, demand, cap_tpm, budget, normal_spend in tenants:
        served_tpm = min(demand, cap_tpm)
        served_pct = round(served_tpm / demand * 100.0, 1)
        wait_ms = 110.0 if prio == "P0" else (180.0 if prio == "P1" else (240.0 if name == "batch-etl" else 0.0))
        spend = round(min(budget, normal_spend * (served_tpm / normal_tpm)), 1)
        rows.append(
            QuotaRow(
                mode="3-Axis Quota",
                tenant=name,
                priority=prio,
                demand_tpm_k=demand,
                served_pct=served_pct,
                p99_wait_ms=wait_ms,
                daily_spend_usd=spend,
                budget_breached=False,
            )
        )

    return rows


def evaluate_launch_checklist() -> list[ReleaseAuditRow]:
    """Evaluate 3 release candidates against the 12-item production launch checklist."""
    total = len(LAUNCH_CHECKLIST)
    candidates = [
        ("v1.0-rc1-initial", 8, 3, 99.12, 41.0, 22.0),
        ("v1.0-rc2-gateway-fix", 10, 1, 99.94, 76.5, 9.5),
        ("v1.0-prod-ready", 12, 0, 99.98, 80.0, 3.2),
    ]
    rows: list[ReleaseAuditRow] = []
    for bid, passed, p0_blk, avail, hit, rto in candidates:
        verdict = "GO" if (passed == total and p0_blk == 0) else "NO-GO"
        rows.append(
            ReleaseAuditRow(
                build_id=bid,
                passed_items=passed,
                total_items=total,
                p0_blockers=p0_blk,
                availability_pct=avail,
                cache_hit_pct=hit,
                rollback_rto_min=rto,
                verdict=verdict,
            )
        )
    return rows


def _print_routing() -> None:
    print("=== Scenario 1: Gateway Semantic Routing & Prefix-Cache Affinity (1M Tasks/Mo) ===")
    print(
        f"{'Policy':<38} {'Hit%':>6} {'$/Task':>8} {'$/Month':>11} "
        f"{'P95(s)':>7} {'Qual%':>7}"
    )
    for r in simulate_gateway_routing():
        print(
            f"{r.policy:<38} {r.cache_hit_pct:>5.1f}% {r.avg_cost_per_task_usd:>8.4f} "
            f"{r.monthly_cost_1m_usd:>11,.0f} {r.p95_latency_s:>7.1f} {r.quality_pass_pct:>6.1f}%"
        )
    print()


def _print_failover() -> None:
    print("=== Scenario 2: Multi-Model Failover Under 10m Primary Brownout (12k Reqs) ===")
    print(
        f"{'Policy':<30} {'Avail%':>8} {'P99(s)':>7} {'BurnRate':>9} "
        f"{'Degrad%':>8} {'QualFloor':>10}"
    )
    for r in simulate_multimodel_failover():
        print(
            f"{r.policy:<30} {r.availability_pct:>7.2f}% {r.p99_latency_s:>7.1f} "
            f"{r.error_budget_burn_x:>8.1f}x {r.degraded_share_pct:>7.2f}% "
            f"{r.quality_floor_pct:>9.1f}%"
        )
    print()


def _print_quota() -> None:
    print("=== Scenario 3: Multi-Tenant Quota Isolation Under 8x Noisy Burst ===")
    print(
        f"{'Mode':<14} {'Tenant':<13} {'Prio':<9} {'DemTPM(k)':>10} "
        f"{'Served%':>8} {'P99(ms)':>8} {'Spend($)':>9} {'Breach':>7}"
    )
    for r in simulate_tenant_quota_isolation():
        br = "YES" if r.budget_breached else "NO"
        print(
            f"{r.mode:<14} {r.tenant:<13} {r.priority:<9} {r.demand_tpm_k:>10.1f} "
            f"{r.served_pct:>7.1f}% {r.p99_wait_ms:>8.1f} {r.daily_spend_usd:>9.1f} {br:>7}"
        )
    print()


def _print_checklist() -> None:
    print("=== Scenario 4: 12-Item Production Launch Checklist & Release Audit ===")
    for item in LAUNCH_CHECKLIST:
        print(f"  [{item.code}] ({item.severity}, {item.domain:<10}) {item.title} -> {item.threshold}")
    print()
    print(
        f"{'Build ID':<22} {'Pass':>7} {'P0':>4} {'Avail%':>8} "
        f"{'Hit%':>6} {'RTO(m)':>7} {'Verdict':>8}"
    )
    for r in evaluate_launch_checklist():
        print(
            f"{r.build_id:<22} {r.passed_items:>2d}/{r.total_items:<4d} {r.p0_blockers:>4d} "
            f"{r.availability_pct:>7.2f}% {r.cache_hit_pct:>5.1f}% "
            f"{r.rollback_rto_min:>7.1f} {r.verdict:>8}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-16 production gateway & SLO simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "routing", "failover", "quota", "checklist"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "routing"):
        _print_routing()
    if args.scenario in ("all", "failover"):
        _print_failover()
    if args.scenario in ("all", "quota"):
        _print_quota()
    if args.scenario in ("all", "checklist"):
        _print_checklist()
    return 0


if __name__ == "__main__":
    sys.exit(main())
