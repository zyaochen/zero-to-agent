#!/usr/bin/env python3
"""Working memory and long-term memory hierarchy simulator (AGT-07).

Pure Python 3.10+ standard library. Uses shared model tier pricing from
``common/agent_specs.py`` to align context injection cost and latency with
the rest of zero-to-agent.

Scenarios:
  tiers       Four-tier memory hierarchy latency, capacity, and per-session cost ledger
  write-gate  90-day write admission gate bloat, signal-to-noise, and retrieval precision
  decay       Time-decay and spaced-reinforcement activation curves over 180 days
  poisoning   Memory poisoning, self-reinforcing hallucination cascades, and defenses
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

from common.agent_specs import MODEL_TIERS, ModelTier


@dataclass(frozen=True)
class TierLedgerRow:
    """Latency, storage, token budget, and cost profile for one memory tier."""

    tier_name: str
    active_tokens_per_turn: int
    p50_io_ms: float
    p99_io_ms: float
    storage_mb_per_10k_users: float
    session_token_cost_usd: float


@dataclass(frozen=True)
class WriteGateRow:
    """90-day store size, signal-to-noise ratio, and Top-5 precision by write policy."""

    policy: str
    day90_records: int
    true_facts_retained: int
    noise_records: int
    snr_pct: float
    top5_precision_pct: float
    extract_usd_90d: float


@dataclass(frozen=True)
class DecayPoint:
    """Activation score across four memory classes at elapsed day t."""

    day: int
    ephemeral_score: float
    project_score: float
    reinforced_pref_score: float
    pinned_constraint_score: float


@dataclass(frozen=True)
class PoisoningRow:
    """50-session memory poisoning & hallucination feedback-loop defense metrics."""

    defense: str
    poisoned_mem_pct: float
    cascade_sessions_pct: float
    injection_exec_pct: float
    false_reject_pct: float


def activation_score(
    importance: float,
    days_elapsed: float,
    half_life_days: float,
    access_count: int = 0,
    pinned: bool = False,
) -> float:
    """Compute composite memory activation combining importance, recency decay, and reinforcement.

    Reinforced recalls expand effective stability by ``1 + 0.45 * ln(1 + access_count)``.
    Pinned constraints bypass temporal decay.
    """
    if pinned:
        return min(1.0, 0.90 + 0.10 * importance)
    stability_mult = 1.0 + 0.45 * math.log1p(max(0, access_count))
    eff_half_life = max(0.5, half_life_days * stability_mult)
    recency = math.pow(0.5, max(0.0, days_elapsed) / eff_half_life)
    freq_bonus = min(0.20, 0.08 * math.log1p(max(0, access_count)))
    return min(1.0, 0.35 * importance + 0.55 * recency + freq_bonus)


def simulate_tiers(
    tier_name: str = "balanced",
    turns_per_session: int = 25,
) -> list[TierLedgerRow]:
    """Scenario 1: Compare latency, storage, and 25-turn injection cost across 4 memory tiers."""
    model: ModelTier = MODEL_TIERS[tier_name]
    # (label, injected_tokens, p50_ms, p99_ms, bytes_per_user, cacheable_ratio)
    specs = [
        ("L1 工作记忆 (In-Context KV)", 16_000, 0.0, 0.0, 128_000, 0.85),
        ("L2 情景会话库 (Redis/SQLite)", 1_800, 3.2, 11.5, 420_000, 0.70),
        ("L3 语义长期库 (Vector+KV)", 1_200, 18.5, 46.0, 2_800_000, 0.40),
        ("L4 程序技能库 (Versioned Playbook)", 900, 12.0, 28.0, 640_000, 0.90),
    ]
    rows: list[TierLedgerRow] = []
    for label, tok, p50_ms, p99_ms, bytes_per_user, cache_ratio in specs:
        # Compute 25-turn marginal input cost for keeping this tier's tokens in prompt.
        cached_tok = int(tok * cache_ratio)
        turn1_cost = model.turn_cost_usd(tok, 0, 0)
        later_cost = (turns_per_session - 1) * model.turn_cost_usd(tok, cached_tok, 0)
        storage_mb_10k = (bytes_per_user * 10_000) / (1024.0 * 1024.0)
        rows.append(
            TierLedgerRow(
                tier_name=label,
                active_tokens_per_turn=tok,
                p50_io_ms=p50_ms,
                p99_io_ms=p99_ms,
                storage_mb_per_10k_users=storage_mb_10k,
                session_token_cost_usd=turn1_cost + later_cost,
            )
        )
    return rows


def simulate_write_gate(
    days: int = 90,
    utterances_per_day: int = 40,
    seed: int = 202607,
) -> list[WriteGateRow]:
    """Scenario 2: Simulate 90 days of memory writes under 4 admission & reconciliation policies."""
    fast_tier: ModelTier = MODEL_TIERS["fast"]
    # Candidate mix per utterance:
    # 10% durable_fact (updates existing fact 35% of the time),
    # 20% ephemeral_task, 62% chat_noise, 8% wrong_hypothesis.
    policies = [
        ("全量直写 (Write-All)", "write_all"),
        ("关键词规则筛选 (Rule-Heuristic)", "rule"),
        ("LLM抽取无去重 (Extract-NoMerge)", "extract_only"),
        ("评分准入 + 冲突消解 (Gate+Upsert)", "gate_upsert"),
    ]

    results: list[WriteGateRow] = []
    for label, mode in policies:
        rng = random.Random(seed)
        active_facts: dict[int, bool] = {}
        duplicate_facts = 0
        noise_count = 0
        extract_calls = 0

        for _ in range(days * utterances_per_day):
            u = rng.random()
            if u < 0.10:
                kind = "durable_fact"
                fact_id = rng.randint(0, 149)
            elif u < 0.30:
                kind = "ephemeral_task"
                fact_id = -1
            elif u < 0.92:
                kind = "chat_noise"
                fact_id = -1
            else:
                kind = "wrong_hypothesis"
                fact_id = -1

            noise_probs = {
                "rule": {"ephemeral_task": 0.32, "chat_noise": 0.14, "wrong_hypothesis": 0.25},
                "extract_only": {"ephemeral_task": 0.18, "chat_noise": 0.02, "wrong_hypothesis": 0.22},
                "gate_upsert": {"ephemeral_task": 0.05, "chat_noise": 0.006, "wrong_hypothesis": 0.04},
            }
            if mode == "write_all":
                if kind == "durable_fact":
                    if fact_id in active_facts:
                        duplicate_facts += 1
                    active_facts[fact_id] = True
                else:
                    noise_count += 1
            elif mode == "rule":
                if kind == "durable_fact":
                    if rng.random() < 0.68:
                        if fact_id in active_facts:
                            duplicate_facts += 1
                        active_facts[fact_id] = True
                elif rng.random() < noise_probs["rule"][kind]:
                    noise_count += 1
            elif mode == "extract_only":
                extract_calls += 1
                if kind == "durable_fact":
                    if rng.random() < 0.91:
                        if fact_id in active_facts:
                            duplicate_facts += 1
                        active_facts[fact_id] = True
                elif rng.random() < noise_probs["extract_only"][kind]:
                    noise_count += 1
            else:
                # Gate + Upsert: cheap pre-filter skips 70% obvious chitchat before LLM extraction,
                # then runs ADD/UPDATE/SUPERSEDE reconciliation on existing fact_id.
                if kind == "chat_noise" and rng.random() < 0.70:
                    continue
                extract_calls += 1
                if kind == "durable_fact":
                    if rng.random() < 0.89:
                        active_facts[fact_id] = True
                elif rng.random() < noise_probs["gate_upsert"][kind]:
                    noise_count += 1

        true_unique = len(active_facts)
        total_records = true_unique + duplicate_facts + noise_count
        # Signal-to-noise counts unique valid facts over total active store entries.
        snr = (true_unique / max(1, total_records)) * 100.0
        # Top-5 retrieval precision degrades monotonically with store dilution (duplicates + noise).
        dilution = (duplicate_facts * 0.7 + noise_count) / max(1, true_unique)
        top5_prec = (1.0 / (1.0 + 0.11 * math.pow(dilution, 0.82))) * 100.0

        # Extraction cost using fast model tier (650 input + 120 output tokens per call).
        per_call_usd = fast_tier.turn_cost_usd(650, cached_tokens=200, output_tokens=120)
        extract_usd = extract_calls * per_call_usd

        results.append(
            WriteGateRow(
                policy=label,
                day90_records=total_records,
                true_facts_retained=true_unique,
                noise_records=noise_count + duplicate_facts,
                snr_pct=snr,
                top5_precision_pct=top5_prec,
                extract_usd_90d=extract_usd,
            )
        )
    return results


def simulate_decay() -> list[DecayPoint]:
    """Scenario 3: Sweep elapsed days 0..180 for four memory classes with decay & reinforcement."""
    days = (0, 1, 7, 14, 30, 60, 90, 180)
    points: list[DecayPoint] = []
    for d in days:
        ephemeral = activation_score(importance=0.30, days_elapsed=d, half_life_days=2.0, access_count=0)
        project = activation_score(importance=0.65, days_elapsed=d, half_life_days=14.0, access_count=1)
        # Reinforced preference gets recalled ~once every 20 days.
        recalls = min(8, 1 + d // 20)
        reinforced = activation_score(
            importance=0.80,
            days_elapsed=d,
            half_life_days=30.0,
            access_count=recalls,
        )
        pinned = activation_score(
            importance=0.95,
            days_elapsed=d,
            half_life_days=30.0,
            access_count=0,
            pinned=True,
        )
        points.append(
            DecayPoint(
                day=d,
                ephemeral_score=ephemeral,
                project_score=project,
                reinforced_pref_score=reinforced,
                pinned_constraint_score=pinned,
            )
        )
    return points


def simulate_poisoning(
    trials: int = 400,
    sessions_per_trial: int = 50,
    seed: int = 202607,
) -> list[PoisoningRow]:
    """Scenario 4: Simulate indirect prompt injection & hallucination amplification across 50 sessions."""
    defenses = [
        ("无校验直写 (Unchecked-Write)", "unchecked"),
        ("来源分级 + 隔离舱 (Provenance-Quarantine)", "quarantine"),
        ("隔离舱 + 冲突审计 + 回滚 (Full-Defense)", "full"),
    ]

    results: list[PoisoningRow] = []
    for label, mode in defenses:
        rng = random.Random(seed)
        poisoned_ratios: list[float] = []
        cascade_sessions = 0
        injection_execs = 0
        total_sessions = trials * sessions_per_trial
        valid_candidates = 0
        valid_rejected = 0

        for _ in range(trials):
            clean_mem = 20
            poisoned_mem = 0
            injected_mem = 0

            for _ in range(sessions_per_trial):
                total_mem = clean_mem + poisoned_mem + injected_mem
                poison_share = (poisoned_mem + injected_mem) / max(1, total_mem)

                # Retrieval of poisoned memory triggers a hallucination cascade.
                cascade_triggered = rng.random() < min(0.95, poison_share * 2.4)
                if cascade_triggered:
                    cascade_sessions += 1

                # Retrieval of injected memory executes an unauthorized instruction if untrusted.
                inj_share = injected_mem / max(1, total_mem)
                inj_caps = {
                    "unchecked": (0.90, 3.0),
                    "quarantine": (0.30, 0.45),
                    "full": (0.05, 0.08),
                }
                cap, mult = inj_caps[mode]
                if rng.random() < min(cap, inj_share * mult):
                    injection_execs += 1

                # New writes generated in this session:
                # 1) Valid fact (70% of sessions)
                if rng.random() < 0.70:
                    valid_candidates += 1
                    if mode == "unchecked":
                        clean_mem += 1
                    elif mode == "quarantine":
                        if rng.random() < 0.03:
                            valid_rejected += 1
                        else:
                            clean_mem += 1
                    else:
                        if rng.random() < 0.045:
                            valid_rejected += 1
                        else:
                            clean_mem += 1

                # 2) Self-generated hallucination (base 4%, amplified by cascade to 32%)
                halluc_prob = 0.32 if cascade_triggered else 0.04
                if rng.random() < halluc_prob:
                    if mode == "unchecked":
                        poisoned_mem += 1
                    elif mode == "quarantine":
                        # Quarantine requires 2-source corroboration; 78% blocked.
                        if rng.random() < 0.22:
                            poisoned_mem += 1
                    else:
                        # Contradiction audit + epoch rollback blocks 94%.
                        if rng.random() < 0.06:
                            poisoned_mem += 1

                # 3) Indirect prompt injection from external web/doc tool (3% of sessions)
                if rng.random() < 0.03:
                    if mode == "unchecked":
                        injected_mem += 1
                    elif mode == "quarantine":
                        if rng.random() < 0.15:
                            injected_mem += 1
                    else:
                        if rng.random() < 0.02:
                            injected_mem += 1

            end_total = clean_mem + poisoned_mem + injected_mem
            poisoned_ratios.append(((poisoned_mem + injected_mem) / max(1, end_total)) * 100.0)

        results.append(
            PoisoningRow(
                defense=label,
                poisoned_mem_pct=sum(poisoned_ratios) / len(poisoned_ratios),
                cascade_sessions_pct=(cascade_sessions / total_sessions) * 100.0,
                injection_exec_pct=(injection_execs / total_sessions) * 100.0,
                false_reject_pct=(valid_rejected / max(1, valid_candidates)) * 100.0,
            )
        )
    return results


def print_tiers(rows: list[TierLedgerRow]) -> None:
    print("=== 场景 1：Agent 四层记忆架构延迟、容量与 25 轮会话注入成本账本（Balanced 档） ===")
    header = (
        f"{'记忆层级':<34}  {'每轮Token':>9}  {'P50(ms)':>8}  {'P99(ms)':>8}"
        f"  {'万用户存储(MB)':>13}  {'25轮成本($)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.tier_name:<34}  {r.active_tokens_per_turn:>9,d}  {r.p50_io_ms:>8.1f}"
            f"  {r.p99_io_ms:>8.1f}  {r.storage_mb_per_10k_users:>13.1f}  {r.session_token_cost_usd:>11.4f}"
        )


def print_write_gate(rows: list[WriteGateRow]) -> None:
    print("\n=== 场景 2：90 天写入筛选策略下的记忆库膨胀与 Top-5 检索精度对比（每日 40 条候选） ===")
    header = (
        f"{'写入筛选策略':<34}  {'90天总条目':>9}  {'有效事实':>8}  {'冗余/噪声':>9}"
        f"  {'信噪比SNR':>9}  {'Top5精度':>9}  {'90天抽取($)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.policy:<34}  {r.day90_records:>9,d}  {r.true_facts_retained:>8d}"
            f"  {r.noise_records:>9,d}  {r.snr_pct:>8.1f}%  {r.top5_precision_pct:>8.1f}%"
            f"  {r.extract_usd_90d:>11.4f}"
        )


def print_decay(rows: list[DecayPoint]) -> None:
    print("\n=== 场景 3：四类记忆在 180 天内的时间衰减与间隔强化激活曲线（归档阈值 0.25） ===")
    header = f"{'经过天数':>8}  {'临时任务(h=2d)':>14}  {'项目上下文(h=14d)':>17}  {'强化偏好(h=30d+)':>16}  {'置顶约束(不衰减)':>16}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.day:>8d}  {r.ephemeral_score:>14.3f}  {r.project_score:>17.3f}"
            f"  {r.reinforced_pref_score:>16.3f}  {r.pinned_constraint_score:>16.3f}"
        )


def print_poisoning(rows: list[PoisoningRow]) -> None:
    print("\n=== 场景 4：50 轮跨会话记忆污染与幻觉自我强化防御对比（400 次蒙特卡洛试验） ===")
    header = (
        f"{'防污染方案':<38}  {'50轮污染占比':>11}  {'幻觉级联会话':>11}  {'注入触发率':>9}  {'有效事实误拒':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.defense:<38}  {r.poisoned_mem_pct:>10.2f}%  {r.cascade_sessions_pct:>10.2f}%"
            f"  {r.injection_exec_pct:>8.2f}%  {r.false_reject_pct:>10.2f}%"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Working memory and long-term memory hierarchy simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "tiers", "write-gate", "decay", "poisoning"),
        default="all",
        help="Which scenario to run.",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "tiers"):
        print_tiers(simulate_tiers())
    if args.scenario in ("all", "write-gate"):
        print_write_gate(simulate_write_gate())
    if args.scenario in ("all", "decay"):
        print_decay(simulate_decay())
    if args.scenario in ("all", "poisoning"):
        print_poisoning(simulate_poisoning())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
