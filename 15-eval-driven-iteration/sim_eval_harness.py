#!/usr/bin/env python3
"""Offline and online Eval harness simulator: Pass@k vs Pass^k, grader calibration, power & canary.

Covers:
  1. pass_k: Unbiased Pass@k (capability ceiling) vs Pass^k (production reliability) & sampling cost.
  2. grader: Human-only vs single LLM-as-a-Judge vs 3-tier hybrid (deterministic + dual judge + audit).
  3. power: Regression suite size (N=30..1000) vs statistical power (paired vs unpaired) & CI cost.
  4. canary: Multi-stage online canary rollout (Shadow -> 5% -> 25% -> 100%) with automatic rollback.

Pure Python 3.10+ standard library. References common/agent_specs.py for model billing baselines.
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

from common.agent_specs import MODEL_TIERS


@dataclass(frozen=True)
class PassKRow:
    single_pass_p: float
    k: int
    pass_at_k_pct: float
    pass_pow_k_pct: float
    gap_pct: float
    balanced_cost_usd: float
    frontier_cost_usd: float


@dataclass(frozen=True)
class GraderRow:
    pipeline: str
    cohen_kappa: float
    false_pass_pct: float
    latency_min: float
    cost_per_300_usd: float


@dataclass(frozen=True)
class PowerRow:
    suite_size: int
    ci95_halfwidth_pct: float
    unpaired_power_3pt_pct: float
    paired_power_3pt_pct: float
    paired_power_5pt_pct: float
    ci_run_cost_usd: float


@dataclass(frozen=True)
class CanaryStageRow:
    candidate: str
    stage: str
    traffic_pct: int
    pass_rate_pct: float
    p99_latency_s: float
    cost_per_task_usd: float
    tool_error_pct: float
    decision: str


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator 1 - C(n - c, k) / C(n, k) from Codex/HumanEval."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError("Require 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def simulate_pass_at_k_vs_pow_k() -> list[PassKRow]:
    """Compare Pass@k (at least 1 success in k tries) vs Pass^k (all k tries succeed)."""
    balanced = MODEL_TIERS["balanced"]
    frontier = MODEL_TIERS["frontier"]
    # Reference 1-trial Agent task: 4 turns, avg 14k input (9k cached), 450 output
    bal_1 = 4 * balanced.turn_cost_usd(14_000, 9_000, 450)
    fro_1 = 4 * frontier.turn_cost_usd(14_000, 9_000, 450)

    probs = [0.50, 0.70, 0.85, 0.95]
    ks = [1, 3, 5]
    rows: list[PassKRow] = []
    for p in probs:
        for k in ks:
            pass_at = round((1.0 - (1.0 - p) ** k) * 100.0, 1)
            pass_pow = round((p ** k) * 100.0, 1)
            rows.append(
                PassKRow(
                    single_pass_p=p,
                    k=k,
                    pass_at_k_pct=pass_at,
                    pass_pow_k_pct=pass_pow,
                    gap_pct=round(pass_at - pass_pow, 1),
                    balanced_cost_usd=round(bal_1 * k, 4),
                    frontier_cost_usd=round(fro_1 * k, 4),
                )
            )
    return rows


def _cohen_kappa(y_true: list[int], y_pred: list[int]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    p_t1 = sum(y_true) / n
    p_p1 = sum(y_pred) / n
    pe = p_t1 * p_p1 + (1.0 - p_t1) * (1.0 - p_p1)
    if pe >= 1.0:
        return 1.0
    return (agree - pe) / (1.0 - pe)


def simulate_grader_calibration(
    n_items: int = 300,
    seed: int = 1502,
) -> list[GraderRow]:
    """Compare 3 grading pipelines on a 300-item mixed regression suite."""
    rng = random.Random(seed)
    # Mix: 50% deterministic verifiable (tool/SQL/unit test), 25% structured schema, 25% open-ended synthesis
    items: list[tuple[str, int]] = []
    for _ in range(n_items):
        u = rng.random()
        kind = "det" if u < 0.50 else ("schema" if u < 0.75 else "open")
        truth = 1 if rng.random() < 0.72 else 0
        items.append((kind, truth))

    y_true = [t for _, t in items]
    fast = MODEL_TIERS["fast"]
    balanced = MODEL_TIERS["balanced"]

    # 1. Pure Human Review: high quality (FP ~2%, FN ~3%), $1.50/item, 180 min wall time
    hum_pred: list[int] = []
    for _, truth in items:
        if truth == 1:
            hum_pred.append(0 if rng.random() < 0.03 else 1)
        else:
            hum_pred.append(1 if rng.random() < 0.02 else 0)
    hum_fp = sum(1 for a, b in zip(y_true, hum_pred) if a == 0 and b == 1) / max(1, y_true.count(0)) * 100.0

    # 2. Single Fast LLM Judge on all 300 items (verbosity & position bias -> higher FP on failed items)
    llm_pred: list[int] = []
    for kind, truth in items:
        fp_rate = 0.14 if kind == "det" else (0.16 if kind == "schema" else 0.22)
        fn_rate = 0.07
        if truth == 1:
            llm_pred.append(0 if rng.random() < fn_rate else 1)
        else:
            llm_pred.append(1 if rng.random() < fp_rate else 0)
    llm_fp = sum(1 for a, b in zip(y_true, llm_pred) if a == 0 and b == 1) / max(1, y_true.count(0)) * 100.0
    llm_cost = n_items * fast.turn_cost_usd(3_500, 1_200, 220)

    # 3. 3-Tier Hybrid:
    #    - det (50%): exact code/sandbox assertion (FP=0%, FN=0%, $0)
    #    - schema (25%): JSON schema + field assertion (FP=1%, FN=1%, $0)
    #    - open (25%): dual swapped balanced judge + 10% human anchor audit (FP=8%, FN=4%)
    hyb_pred: list[int] = []
    open_cnt = 0
    for kind, truth in items:
        if kind == "det":
            hyb_pred.append(truth)
        elif kind == "schema":
            if truth == 1:
                hyb_pred.append(0 if rng.random() < 0.01 else 1)
            else:
                hyb_pred.append(1 if rng.random() < 0.01 else 0)
        else:
            open_cnt += 1
            if truth == 1:
                hyb_pred.append(0 if rng.random() < 0.04 else 1)
            else:
                hyb_pred.append(1 if rng.random() < 0.08 else 0)
    hyb_fp = sum(1 for a, b in zip(y_true, hyb_pred) if a == 0 and b == 1) / max(1, y_true.count(0)) * 100.0
    # Dual judge on open items + 10% human anchor ($1.50/item on 10% of open items)
    hyb_llm_cost = open_cnt * 2 * balanced.turn_cost_usd(3_800, 1_500, 260)
    hyb_human_cost = round(open_cnt * 0.10) * 1.50
    hyb_cost = hyb_llm_cost + hyb_human_cost

    return [
        GraderRow(
            pipeline="Pure Human Review",
            cohen_kappa=round(_cohen_kappa(y_true, hum_pred), 3),
            false_pass_pct=round(hum_fp, 1),
            latency_min=180.0,
            cost_per_300_usd=round(n_items * 1.50, 2),
        ),
        GraderRow(
            pipeline="Single Fast LLM Judge",
            cohen_kappa=round(_cohen_kappa(y_true, llm_pred), 3),
            false_pass_pct=round(llm_fp, 1),
            latency_min=2.4,
            cost_per_300_usd=round(llm_cost, 2),
        ),
        GraderRow(
            pipeline="3-Tier Hybrid (Code+DualJudge)",
            cohen_kappa=round(_cohen_kappa(y_true, hyb_pred), 3),
            false_pass_pct=round(hyb_fp, 1),
            latency_min=3.8,
            cost_per_300_usd=round(hyb_cost, 2),
        ),
    ]


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _two_sided_power(delta: float, se: float, z_alpha: float = 1.959964) -> float:
    if se <= 0.0:
        return 1.0
    ncp = abs(delta) / se
    return _normal_cdf(ncp - z_alpha) + _normal_cdf(-ncp - z_alpha)


def simulate_sample_size_power(
    base_p: float = 0.72,
) -> list[PowerRow]:
    """Compute 95% CI width, paired vs unpaired power for +3pp / +5pp deltas, and CI cost."""
    balanced = MODEL_TIERS["balanced"]
    # Per-item CI cost for running the candidate on balanced tier (4 turns, cached system prompt);
    # baseline scores on main are cached from the prior release and reused for paired comparison.
    per_item_cost = 4 * balanced.turn_cost_usd(14_000, 9_500, 420)
    # Paired evaluation on identical prompts has strong positive correlation rho=0.65 between baseline & candidate
    rho = 0.65

    sizes = [30, 100, 300, 1000]
    rows: list[PowerRow] = []
    for n in sizes:
        se_single = math.sqrt(base_p * (1.0 - base_p) / n)
        ci95 = 1.96 * se_single * 100.0

        p_3 = base_p + 0.03
        p_5 = base_p + 0.05
        var_base = base_p * (1.0 - base_p)
        var_3 = p_3 * (1.0 - p_3)
        var_5 = p_5 * (1.0 - p_5)

        se_unp_3 = math.sqrt((var_base + var_3) / n)
        cov_3 = rho * math.sqrt(var_base * var_3)
        se_pair_3 = math.sqrt(max(1e-9, (var_base + var_3 - 2.0 * cov_3) / n))

        cov_5 = rho * math.sqrt(var_base * var_5)
        se_pair_5 = math.sqrt(max(1e-9, (var_base + var_5 - 2.0 * cov_5) / n))

        rows.append(
            PowerRow(
                suite_size=n,
                ci95_halfwidth_pct=round(ci95, 1),
                unpaired_power_3pt_pct=round(_two_sided_power(0.03, se_unp_3) * 100.0, 1),
                paired_power_3pt_pct=round(_two_sided_power(0.03, se_pair_3) * 100.0, 1),
                paired_power_5pt_pct=round(_two_sided_power(0.05, se_pair_5) * 100.0, 1),
                ci_run_cost_usd=round(n * per_item_cost, 2),
            )
        )
    return rows


def simulate_canary_rollout() -> list[CanaryStageRow]:
    """Simulate 4-stage online canary rollout for two candidates against production SLO guardrails.

    Production baseline: pass=78.0%, P99=9.2s, cost=$0.0410/task, tool_err=1.2%.
    Guardrails: pass >= 77.5%, P99 <= 11.0s, cost <= $0.0460/task, tool_err <= 2.5%.
    """
    stages = [
        # cand-A: offline looked +2.5pp, but live long-tail retries blow up P99 & cost at 5% canary
        ("cand-A (Verbose CoT)", "Shadow", 0, 80.1, 10.6, 0.0452, 1.8),
        ("cand-A (Verbose CoT)", "Canary-5%", 5, 79.4, 13.8, 0.0548, 3.4),
        # cand-B: structured tool pruning + prompt compression improves pass, P99, and cuts cost 18%
        ("cand-B (Pruned Tools)", "Shadow", 0, 82.4, 8.1, 0.0342, 0.9),
        ("cand-B (Pruned Tools)", "Canary-5%", 5, 82.1, 8.3, 0.0338, 1.0),
        ("cand-B (Pruned Tools)", "Canary-25%", 25, 82.3, 8.4, 0.0336, 0.9),
        ("cand-B (Pruned Tools)", "Full-100%", 100, 82.2, 8.3, 0.0335, 0.9),
    ]

    rows: list[CanaryStageRow] = []
    for cand, st, pct, pr, p99, cost, terr in stages:
        breach = (pr < 77.5) or (p99 > 11.0) or (cost > 0.0460) or (terr > 2.5)
        if breach:
            decision = "ROLLBACK"
        elif pct == 100:
            decision = "SHIPPED"
        else:
            decision = "PROMOTE"
        rows.append(
            CanaryStageRow(
                candidate=cand,
                stage=st,
                traffic_pct=pct,
                pass_rate_pct=pr,
                p99_latency_s=p99,
                cost_per_task_usd=cost,
                tool_error_pct=terr,
                decision=decision,
            )
        )
    return rows


def _print_pass_k() -> None:
    print("=== Scenario 1: Pass@k (Ceiling) vs Pass^k (Consistency) ===")
    print(
        f"{'SingleP':>8} {'k':>3} {'Pass@k%':>9} {'Pass^k%':>9} "
        f"{'Gap%':>8} {'Bal($)':>9} {'Fro($)':>9}"
    )
    for r in simulate_pass_at_k_vs_pow_k():
        print(
            f"{r.single_pass_p:>8.2f} {r.k:>3d} {r.pass_at_k_pct:>8.1f}% "
            f"{r.pass_pow_k_pct:>8.1f}% {r.gap_pct:>7.1f}% "
            f"{r.balanced_cost_usd:>9.4f} {r.frontier_cost_usd:>9.4f}"
        )
    print()


def _print_grader() -> None:
    print("=== Scenario 2: Three-Tier Grader Calibration (300-Item Suite) ===")
    print(
        f"{'Pipeline':<32} {'Kappa':>7} {'FalsePass%':>11} "
        f"{'Time(m)':>9} {'Cost/300($)':>12}"
    )
    for r in simulate_grader_calibration():
        print(
            f"{r.pipeline:<32} {r.cohen_kappa:>7.3f} {r.false_pass_pct:>10.1f}% "
            f"{r.latency_min:>9.1f} {r.cost_per_300_usd:>12.2f}"
        )
    print()


def _print_power() -> None:
    print("=== Scenario 3: Suite Size, Statistical Power & CI Cost (Base Pass=72%) ===")
    print(
        f"{'N':>6} {'CI95(±%)':>10} {'UnpPwr+3%':>11} "
        f"{'PairPwr+3%':>11} {'PairPwr+5%':>11} {'CI Cost($)':>11}"
    )
    for r in simulate_sample_size_power():
        print(
            f"{r.suite_size:>6d} {r.ci95_halfwidth_pct:>9.1f}% "
            f"{r.unpaired_power_3pt_pct:>10.1f}% {r.paired_power_3pt_pct:>10.1f}% "
            f"{r.paired_power_5pt_pct:>10.1f}% {r.ci_run_cost_usd:>11.2f}"
        )
    print()


def _print_canary() -> None:
    print("=== Scenario 4: Multi-Stage Online Canary Rollout ===")
    print(
        f"{'Candidate':<24} {'Stage':<12} {'Traf%':>6} {'Pass%':>7} "
        f"{'P99(s)':>7} {'$/Task':>8} {'ToolErr%':>9} {'Decision':>10}"
    )
    for r in simulate_canary_rollout():
        print(
            f"{r.candidate:<24} {r.stage:<12} {r.traffic_pct:>5d}% "
            f"{r.pass_rate_pct:>6.1f}% {r.p99_latency_s:>7.1f} "
            f"{r.cost_per_task_usd:>8.4f} {r.tool_error_pct:>8.1f}% {r.decision:>10}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGT-15 Eval-driven iteration simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "pass_k", "grader", "power", "canary"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)
    if args.scenario in ("all", "pass_k"):
        _print_pass_k()
    if args.scenario in ("all", "grader"):
        _print_grader()
    if args.scenario in ("all", "power"):
        _print_power()
    if args.scenario in ("all", "canary"):
        _print_canary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
