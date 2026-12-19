"""Shared model tier, KV cache billing, and Agent runtime baselines for zero-to-agent.

All numbers are deterministic engineering baselines (pure Python standard library)
shared across chapter simulators so token budgets, cache hit rates, latency, and
dollar cost stay consistent across the 16 chapters.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelTier:
    """Reference LLM tier for Agent runtime cost and latency modeling."""

    name: str
    context_limit: int
    input_usd_per_m: float
    cached_input_usd_per_m: float
    output_usd_per_m: float
    ttft_base_ms: float
    prefill_tok_per_s: float
    decode_tok_per_s: float

    def turn_cost_usd(
        self,
        total_input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> float:
        """Exact USD cost for one model turn with prefix cache discount."""
        cached = max(0, min(cached_tokens, total_input_tokens))
        uncached = total_input_tokens - cached
        return (
            uncached * self.input_usd_per_m
            + cached * self.cached_input_usd_per_m
            + output_tokens * self.output_usd_per_m
        ) / 1_000_000.0

    def turn_latency_ms(
        self,
        total_input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> float:
        """Approximate wall-clock latency (ms) for one model turn."""
        cached = max(0, min(cached_tokens, total_input_tokens))
        uncached = total_input_tokens - cached
        prefill_ms = (uncached / self.prefill_tok_per_s) * 1000.0
        cache_read_ms = (cached / (self.prefill_tok_per_s * 8.0)) * 1000.0
        decode_ms = (output_tokens / self.decode_tok_per_s) * 1000.0
        return self.ttft_base_ms + prefill_ms + cache_read_ms + decode_ms


MODEL_TIERS: dict[str, ModelTier] = {
    "frontier": ModelTier(
        name="Frontier-Reasoning",
        context_limit=200_000,
        input_usd_per_m=3.00,
        cached_input_usd_per_m=0.30,
        output_usd_per_m=15.00,
        ttft_base_ms=280.0,
        prefill_tok_per_s=18_000.0,
        decode_tok_per_s=65.0,
    ),
    "balanced": ModelTier(
        name="Balanced-Workhorse",
        context_limit=200_000,
        input_usd_per_m=1.00,
        cached_input_usd_per_m=0.10,
        output_usd_per_m=5.00,
        ttft_base_ms=160.0,
        prefill_tok_per_s=30_000.0,
        decode_tok_per_s=95.0,
    ),
    "fast": ModelTier(
        name="Fast-Router-Worker",
        context_limit=128_000,
        input_usd_per_m=0.25,
        cached_input_usd_per_m=0.025,
        output_usd_per_m=1.25,
        ttft_base_ms=90.0,
        prefill_tok_per_s=55_000.0,
        decode_tok_per_s=150.0,
    ),
    "self-hosted-moe": ModelTier(
        name="Self-Hosted-35B-A3B",
        context_limit=262_144,
        input_usd_per_m=0.18,
        cached_input_usd_per_m=0.03,
        output_usd_per_m=0.72,
        ttft_base_ms=75.0,
        prefill_tok_per_s=42_000.0,
        decode_tok_per_s=120.0,
    ),
}


def effective_prefix_hit_ratio(cached_tokens: int, total_input_tokens: int) -> float:
    """Return prefix cache hit ratio clamped to [0.0, 1.0]."""
    if total_input_tokens <= 0:
        return 0.0
    return max(0.0, min(1.0, cached_tokens / total_input_tokens))
