#!/usr/bin/env python3
"""History compaction, summarization fidelity, and KV cache invalidation boundary simulator.

Compares no-compaction, sliding-window, freeform recursive summarization, structured
checkpoint compaction, and tiered observation-offload compaction over long-horizon
Agent sessions. Zero third-party dependencies.

Examples:
    python3 sim_compaction.py --scenario all
    python3 sim_compaction.py --scenario strategies --tier frontier --turns 60
    python3 sim_compaction.py --scenario watermark --tier frontier --turns 60
    python3 sim_compaction.py --scenario distortion
    python3 sim_compaction.py --scenario sawtooth --tier frontier --turns 60
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.agent_specs import MODEL_TIERS, ModelTier, effective_prefix_hit_ratio


@dataclass(frozen=True)
class CompactionWorkload:
    """Long-horizon Agent session parameters."""

    z1_static: int = 6_000
    initial_user: int = 800
    output_per_turn: int = 420
    tool_obs_per_turn: int = 2_380  # Total delta = 2,800 tok/turn
    avail_window: int = 160_000  # Context window minus output & safety reserve
    summary_model_key: str = "balanced"  # Tier used to generate compaction summaries

    @property
    def delta_per_turn(self) -> int:
        return self.output_per_turn + self.tool_obs_per_turn


@dataclass(frozen=True)
class TurnSnapshot:
    """Per-turn context and cache telemetry for sawtooth curve plotting."""

    turn_idx: int
    input_tokens: int
    cached_tokens: int
    uncached_tokens: int
    turn_cost_usd: float
    compacted_here: bool


@dataclass(frozen=True)
class CompactionSummary:
    """End-to-end cost, cache, peak context, and fidelity summary for one strategy."""

    strategy: str
    turns: int
    compactions: int
    overflowed: bool
    peak_context_tokens: int
    cumulative_input_tokens: int
    cumulative_cached_tokens: int
    prefix_hit_ratio: float
    main_cost_usd: float
    summary_cost_usd: float
    total_cost_usd: float
    total_latency_s: float
    fact_retention: float
    snapshots: tuple[TurnSnapshot, ...]


# Per-generation retention factors for exact identifiers, negative constraints, and intent.
RETENTION_RATES: dict[str, tuple[float, float, float]] = {
    "freeform_recursive": (0.68, 0.76, 0.94),
    "structured_merge": (0.91, 0.93, 0.98),
    "structured_plus_ledger": (0.98, 0.97, 0.99),
}


def retention_after_generations(scheme: str, generations: int) -> tuple[float, float, float, float]:
    """Return (identifiers, constraints, intent, composite) retention after G compactions."""
    if scheme not in RETENTION_RATES:
        raise ValueError(f"unknown retention scheme: {scheme!r}")
    r_id, r_con, r_int = RETENTION_RATES[scheme]
    g = max(0, generations)
    f_id = r_id**g
    f_con = r_con**g
    f_int = r_int**g
    # Weighted composite emphasizes exact identifiers (0.45) and constraints (0.35).
    comp = 0.45 * f_id + 0.35 * f_con + 0.20 * f_int
    return f_id, f_con, f_int, comp


def simulate_compaction(
    tier: ModelTier,
    strategy: str,
    turns: int = 60,
    workload: CompactionWorkload = CompactionWorkload(),
    *,
    watermark_ratio: float = 0.75,
    sliding_cap_tokens: int = 48_000,
    keep_recent_turns: int = 6,
) -> CompactionSummary:
    """Simulate a long-horizon Agent session under one of five compaction strategies.

    Strategies:
        - "no_compact": Append-only without trimming; preserves prefix cache until overflow.
        - "sliding_window": Drop oldest turn once input exceeds sliding_cap_tokens; breaks
          prefix immediately after Z1 on every turn once saturated.
        - "freeform_summary": Trigger LLM narrative summary when input hits watermark_ratio *
          avail_window; resets history to summary_tokens (3,200) and invalidates cache once.
        - "structured_checkpoint": Batch compaction at watermark_ratio * avail_window; keeps
          structured state block (2,800 tok) + verbatim recent `keep_recent_turns` turns.
        - "tiered_offload_compact": Batch observation masking (replaces bulky tool stdout
          with 220-tok pointer digests at 50% of watermark or full compaction at watermark),
          combining small post-compact size with pinned external artifact ledger.
    """
    valid = {
        "no_compact",
        "sliding_window",
        "freeform_summary",
        "structured_checkpoint",
        "tiered_offload_compact",
    }
    if strategy not in valid:
        raise ValueError(f"unsupported strategy: {strategy!r}")

    sum_tier = MODEL_TIERS[workload.summary_model_key]
    watermark_tok = int(workload.avail_window * watermark_ratio)

    # Represent history as list of per-turn token chunks so we can drop or offload accurately.
    history_turns: list[tuple[int, int]] = []  # (output_tok, obs_tok)
    pinned_summary_tok = 0
    prev_cached_prefix = 0
    cache_broken_next = True

    compactions = 0
    overflowed = False
    peak_ctx = 0
    cum_in = 0
    cum_cached = 0
    main_cost = 0.0
    summary_cost = 0.0
    total_lat_ms = 0.0
    snapshots: list[TurnSnapshot] = []

    for t in range(1, turns + 1):
        compacted_here = False
        hist_tok = sum(o + r for o, r in history_turns)
        current_in = workload.z1_static + workload.initial_user + pinned_summary_tok + hist_tok

        if strategy == "no_compact":
            if current_in + workload.output_per_turn > workload.avail_window:
                overflowed = True
        elif strategy == "sliding_window":
            dropped = False
            while history_turns and current_in > sliding_cap_tokens:
                history_turns.pop(0)
                hist_tok = sum(o + r for o, r in history_turns)
                current_in = workload.z1_static + workload.initial_user + hist_tok
                dropped = True
            if dropped:
                # Shifting the oldest turn mutates every byte after Z1 + initial_user.
                prev_cached_prefix = workload.z1_static + workload.initial_user
                compacted_here = True
                compactions += 1
        elif strategy == "freeform_summary":
            if current_in >= watermark_tok:
                compactions += 1
                compacted_here = True
                # Summarizer reads current history and emits a 3,200-token narrative summary.
                sum_in = pinned_summary_tok + hist_tok + 600
                sum_out = 3_200
                summary_cost += sum_tier.turn_cost_usd(sum_in, 0, sum_out)
                total_lat_ms += sum_tier.turn_latency_ms(sum_in, 0, sum_out)
                pinned_summary_tok = sum_out
                history_turns.clear()
                current_in = workload.z1_static + workload.initial_user + pinned_summary_tok
                prev_cached_prefix = workload.z1_static + workload.initial_user
        elif strategy == "structured_checkpoint":
            if current_in >= watermark_tok:
                compactions += 1
                compacted_here = True
                older = history_turns[:-keep_recent_turns] if len(history_turns) > keep_recent_turns else history_turns
                recent = history_turns[-keep_recent_turns:] if len(history_turns) > keep_recent_turns else []
                older_tok = sum(o + r for o, r in older)
                sum_in = pinned_summary_tok + older_tok + 800
                sum_out = 2_800
                summary_cost += sum_tier.turn_cost_usd(sum_in, 0, sum_out)
                total_lat_ms += sum_tier.turn_latency_ms(sum_in, 0, sum_out)
                pinned_summary_tok = min(8_400, pinned_summary_tok + 1_400) if pinned_summary_tok else sum_out
                history_turns = list(recent)
                hist_tok = sum(o + r for o, r in history_turns)
                current_in = workload.z1_static + workload.initial_user + pinned_summary_tok + hist_tok
                prev_cached_prefix = workload.z1_static + workload.initial_user
        else:
            # tiered_offload_compact:
            # First offload raw tool outputs of turns older than keep_recent_turns when hitting watermark.
            if current_in >= watermark_tok:
                compactions += 1
                compacted_here = True
                # Offload bulky observations (>300 tok) outside the recent window to 220-tok digests.
                offloaded: list[tuple[int, int]] = []
                cutoff = max(0, len(history_turns) - keep_recent_turns)
                for idx_h, (o_tok, r_tok) in enumerate(history_turns):
                    if idx_h < cutoff and r_tok > 300:
                        offloaded.append((o_tok, 220))
                    else:
                        offloaded.append((o_tok, r_tok))
                history_turns = offloaded
                hist_tok = sum(o + r for o, r in history_turns)
                current_in = workload.z1_static + workload.initial_user + pinned_summary_tok + hist_tok

                # If offloading alone still leaves context above 55% of watermark, also fold oldest turns.
                if current_in > int(watermark_tok * 0.55):
                    older = history_turns[:-keep_recent_turns]
                    recent = history_turns[-keep_recent_turns:]
                    older_tok = sum(o + r for o, r in older)
                    sum_in = pinned_summary_tok + older_tok + 700
                    sum_out = 2_400
                    summary_cost += sum_tier.turn_cost_usd(sum_in, 0, sum_out)
                    total_lat_ms += sum_tier.turn_latency_ms(sum_in, 0, sum_out)
                    pinned_summary_tok = min(7_200, pinned_summary_tok + 1_200) if pinned_summary_tok else sum_out
                    history_turns = list(recent)
                    hist_tok = sum(o + r for o, r in history_turns)
                    current_in = workload.z1_static + workload.initial_user + pinned_summary_tok + hist_tok

                prev_cached_prefix = workload.z1_static + workload.initial_user

        if current_in + workload.output_per_turn > tier.context_limit:
            overflowed = True

        cached = 0 if (t == 1 or cache_broken_next) else min(prev_cached_prefix, current_in)
        cache_broken_next = False
        uncached = current_in - cached

        t_cost = tier.turn_cost_usd(current_in, cached, workload.output_per_turn)
        t_lat = tier.turn_latency_ms(current_in, cached, workload.output_per_turn)
        main_cost += t_cost
        total_lat_ms += t_lat
        cum_in += current_in
        cum_cached += cached
        peak_ctx = max(peak_ctx, current_in + workload.output_per_turn)

        snapshots.append(
            TurnSnapshot(
                turn_idx=t,
                input_tokens=current_in,
                cached_tokens=cached,
                uncached_tokens=uncached,
                turn_cost_usd=t_cost,
                compacted_here=compacted_here,
            )
        )

        # Update prefix cache for next turn (append-only adds output + tool obs).
        prev_cached_prefix = current_in + workload.output_per_turn
        history_turns.append((workload.output_per_turn, workload.tool_obs_per_turn))

    if strategy == "no_compact":
        retention = 1.0
    elif strategy == "sliding_window":
        # Dropping turns permanently loses older facts proportionally to retained fraction.
        kept = len(history_turns)
        retention = max(0.15, min(1.0, kept / turns))
    elif strategy == "freeform_summary":
        _, _, _, retention = retention_after_generations("freeform_recursive", compactions)
    elif strategy == "structured_checkpoint":
        _, _, _, retention = retention_after_generations("structured_merge", compactions)
    else:
        _, _, _, retention = retention_after_generations("structured_plus_ledger", compactions)

    return CompactionSummary(
        strategy=strategy,
        turns=turns,
        compactions=compactions,
        overflowed=overflowed,
        peak_context_tokens=peak_ctx,
        cumulative_input_tokens=cum_in,
        cumulative_cached_tokens=cum_cached,
        prefix_hit_ratio=effective_prefix_hit_ratio(cum_cached, cum_in),
        main_cost_usd=main_cost,
        summary_cost_usd=summary_cost,
        total_cost_usd=main_cost + summary_cost,
        total_latency_s=total_lat_ms / 1000.0,
        fact_retention=retention,
        snapshots=tuple(snapshots),
    )


def scenario_strategies(tier_key: str, turns: int) -> None:
    """Scenario 1: Five compaction strategies on a 60-turn long-horizon session."""
    tier = MODEL_TIERS[tier_key]
    wl = CompactionWorkload()
    print(
        f"=== Scenario 1: Compaction Strategies Comparison ({tier.name}, {turns} Turns, keep_recent_turns=6) ==="
    )
    print(
        f"{'Strategy':<24} {'Cuts':>4} {'PeakCtx':>8} {'HitRate':>8} "
        f"{'MainUSD':>8} {'SumUSD':>7} {'TotalUSD':>9} {'Retain':>7} {'Status':<8}"
    )
    for strat in (
        "no_compact",
        "sliding_window",
        "freeform_summary",
        "structured_checkpoint",
        "tiered_offload_compact",
    ):
        r = simulate_compaction(
            tier,
            strat,
            turns=turns,
            workload=wl,
            watermark_ratio=0.75,
            keep_recent_turns=6,
        )
        status = "OVERFLOW" if r.overflowed else "OK"
        print(
            f"{strat:<24} {r.compactions:>4d} {r.peak_context_tokens:>8,d} "
            f"{r.prefix_hit_ratio * 100:>7.1f}% ${r.main_cost_usd:>7.4f} "
            f"${r.summary_cost_usd:>6.4f} ${r.total_cost_usd:>8.4f} "
            f"{r.fact_retention * 100:>6.1f}% {status:<8}"
        )
    print()


def scenario_watermark(tier_key: str, turns: int) -> None:
    """Scenario 2: Sweep compaction trigger watermark theta to reveal U-shaped cost curve."""
    tier = MODEL_TIERS[tier_key]
    wl = CompactionWorkload()
    print(
        f"=== Scenario 2: Compaction Watermark Sweep "
        f"({tier.name}, structured_checkpoint, {turns} Turns, keep_recent_turns=4) ==="
    )
    print(
        f"{'Watermark':>9} {'TrigTok':>9} {'Cuts':>5} {'HitRate':>8} "
        f"{'MainUSD':>8} {'SumUSD':>7} {'TotalUSD':>9} {'Retain':>7} {'Latency':>8}"
    )
    for theta in (0.20, 0.30, 0.45, 0.60, 0.75, 0.85, 0.95):
        r = simulate_compaction(
            tier,
            "structured_checkpoint",
            turns=turns,
            workload=wl,
            watermark_ratio=theta,
            keep_recent_turns=4,
        )
        trig = int(wl.avail_window * theta)
        print(
            f"{theta * 100:>8.0f}% {trig:>9,d} {r.compactions:>5d} "
            f"{r.prefix_hit_ratio * 100:>7.1f}% ${r.main_cost_usd:>7.4f} "
            f"${r.summary_cost_usd:>6.4f} ${r.total_cost_usd:>8.4f} "
            f"{r.fact_retention * 100:>6.1f}% {r.total_latency_s:>7.1f}s"
        )
    print()


def scenario_distortion() -> None:
    """Scenario 3: Multi-generation summary distortion across three fact classes."""
    print("=== Scenario 3: Multi-Generation Summarization Fidelity Decay ===")
    print(
        f"{'Gen':>3} {'Freeform-ID':>12} {'Freeform-All':>13} "
        f"{'Struct-ID':>11} {'Struct-All':>11} {'Ledger-ID':>11} {'Ledger-All':>11}"
    )
    for g in range(7):
        f_id, _, _, f_all = retention_after_generations("freeform_recursive", g)
        s_id, _, _, s_all = retention_after_generations("structured_merge", g)
        l_id, _, _, l_all = retention_after_generations("structured_plus_ledger", g)
        print(
            f"{g:>3d} {f_id * 100:>11.1f}% {f_all * 100:>12.1f}% "
            f"{s_id * 100:>10.1f}% {s_all * 100:>10.1f}% "
            f"{l_id * 100:>10.1f}% {l_all * 100:>10.1f}%"
        )
    print()


def scenario_sawtooth(tier_key: str, turns: int) -> None:
    """Scenario 4: Turn-by-turn sawtooth trace of sliding window vs structured checkpoint."""
    tier = MODEL_TIERS[tier_key]
    wl = CompactionWorkload()
    sw = simulate_compaction(tier, "sliding_window", turns=turns, workload=wl, sliding_cap_tokens=48_000)
    sc = simulate_compaction(
        tier,
        "structured_checkpoint",
        turns=turns,
        workload=wl,
        watermark_ratio=0.50,
        keep_recent_turns=4,
    )
    print(f"=== Scenario 4: Sawtooth Cache Trace ({tier.name}, keep_recent_turns=4, Sampled Turns) ===")
    print(
        f"{'Turn':>4} {'SW-InTok':>9} {'SW-Uncach':>10} {'SW-USD':>8} "
        f"{'SC-InTok':>9} {'SC-Uncach':>10} {'SC-USD':>8} {'SC-Cut':>7}"
    )
    sample_turns = {1, 5, 10, 15, 18, 20, 25, 28, 30, 35, 40, 45, 50, 55, 60}
    for s_snap, c_snap in zip(sw.snapshots, sc.snapshots):
        if s_snap.turn_idx in sample_turns or c_snap.compacted_here:
            cut_mark = "COMPACT" if c_snap.compacted_here else "-"
            print(
                f"{s_snap.turn_idx:>4d} {s_snap.input_tokens:>9,d} {s_snap.uncached_tokens:>10,d} "
                f"${s_snap.turn_cost_usd:>7.4f} {c_snap.input_tokens:>9,d} "
                f"{c_snap.uncached_tokens:>10,d} ${c_snap.turn_cost_usd:>7.4f} {cut_mark:>7}"
            )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="History compaction & KV cache boundary simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "strategies", "watermark", "distortion", "sawtooth"),
        default="all",
        help="Simulation scenario to run.",
    )
    parser.add_argument(
        "--tier",
        choices=tuple(MODEL_TIERS.keys()),
        default="frontier",
        help="Model tier from common/agent_specs.py.",
    )
    parser.add_argument("--turns", type=int, default=60, help="Session turn count.")
    args = parser.parse_args(argv)

    if args.scenario in ("all", "strategies"):
        scenario_strategies(args.tier, args.turns)
    if args.scenario in ("all", "watermark"):
        scenario_watermark(args.tier, args.turns)
    if args.scenario in ("all", "distortion"):
        scenario_distortion()
    if args.scenario in ("all", "sawtooth"):
        scenario_sawtooth(args.tier, args.turns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
