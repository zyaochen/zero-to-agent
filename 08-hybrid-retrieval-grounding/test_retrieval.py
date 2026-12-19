"""Unit tests for AGT-08 hybrid retrieval, deduplication, and citation grounding simulator."""

from __future__ import annotations

import unittest

from sim_retrieval import (
    BM25Index,
    build_corpus,
    cosine_sim,
    main,
    rrf_fuse,
    simulate_budget,
    simulate_dedup,
    simulate_fusion,
    simulate_grounding,
)


class TestRetrieval(unittest.TestCase):
    def test_bm25_ranks_exact_error_code_first(self) -> None:
        corpus = build_corpus()
        bm25 = BM25Index(corpus)
        scores = bm25.score_all("ERR_QUORUM_409 lease fence")
        top_id = max(scores, key=lambda k: scores[k])
        self.assertEqual(top_id, "c01")
        self.assertGreater(scores["c01"], 0.0)

    def test_cosine_similarity_bounds_and_identity(self) -> None:
        v = (0.6, 0.8, 0.0)
        self.assertAlmostEqual(cosine_sim(v, v), 1.0, places=6)
        self.assertAlmostEqual(cosine_sim((1.0, 0.0), (0.0, 1.0)), 0.0, places=6)
        self.assertEqual(cosine_sim((0.0, 0.0), (1.0, 0.0)), 0.0)

    def test_rrf_boosts_consensus_item_over_single_list_rank1(self) -> None:
        fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d", "a"]], k=60))
        # "a" is rank 1 + rank 3, "b" is rank 2 + rank 1 -> b > a > c
        self.assertGreater(fused["b"], fused["a"])
        self.assertGreater(fused["a"], fused["c"])

    def test_bm25_wins_exact_and_dense_wins_semantic(self) -> None:
        rows = {r.retriever: r for r in simulate_fusion()}
        bm = rows["仅 BM25 词法检索"]
        dn = rows["仅稠密向量检索 (Dense)"]
        self.assertGreater(bm.exact_mrr, dn.exact_mrr)
        self.assertGreater(dn.semantic_mrr, bm.semantic_mrr)

    def test_rrf_and_rerank_outperform_single_channel_overall(self) -> None:
        rows = {r.retriever: r for r in simulate_fusion()}
        bm = rows["仅 BM25 词法检索"]
        dn = rows["仅稠密向量检索 (Dense)"]
        rrf = rows["倒数排名融合 (RRF k=60)"]
        rerank = rows["RRF + 交叉编码重排 (Top-12)"]

        self.assertGreater(rrf.overall_mrr, bm.overall_mrr)
        self.assertGreater(rrf.overall_mrr, dn.overall_mrr)
        self.assertGreaterEqual(rerank.overall_mrr, rrf.overall_mrr)
        self.assertGreaterEqual(rerank.recall_at_5, 95.0)

    def test_span_merge_mmr_eliminates_redundancy_and_maximizes_coverage(self) -> None:
        rows = {r.strategy: r for r in simulate_dedup()}
        naive = rows["朴素 Top-K 直接拼接 (Naive-TopK)"]
        merged = rows["同源相邻窗合并 + MMR (SpanMerge+MMR)"]

        self.assertGreater(naive.redundant_token_pct, 25.0)
        self.assertEqual(merged.redundant_token_pct, 0.0)
        self.assertGreater(merged.unique_fact_coverage_pct, naive.unique_fact_coverage_pct + 20.0)
        self.assertGreater(merged.facts_per_1k_tok, naive.facts_per_1k_tok * 1.4)

    def test_dedup_respects_token_budget(self) -> None:
        for row in simulate_dedup(token_budget=4_096):
            self.assertLessEqual(row.used_tokens, 4_096)

    def test_anchor_verifier_slashes_unsupported_claims(self) -> None:
        rows = {r.pipeline: r for r in simulate_grounding()}
        ungrounded = rows["无编号原始拼接 (Ungrounded-Concat)"]
        anchor = rows["不可变锚点 + 逐句核验 (Anchor+Verifier)"]

        self.assertLess(anchor.unsupported_claim_pct, ungrounded.unsupported_claim_pct * 0.2)
        self.assertLess(anchor.false_attribution_pct, ungrounded.false_attribution_pct * 0.1)
        self.assertGreater(anchor.citation_precision_pct, 95.0)

    def test_sweet_spot_beats_naive_top12_on_accuracy_and_cost(self) -> None:
        rows = {r.config: r for r in simulate_budget()}
        top12 = rows["双路直出 Top-12 (无重排)"]
        sweet = rows["M=30 重排 + 合并 Top-5 (甜点)"]

        self.assertGreater(sweet.grounded_acc_pct, top12.grounded_acc_pct + 5.0)
        self.assertLess(sweet.cost_per_1k_queries_usd, top12.cost_per_1k_queries_usd)
        self.assertLess(sweet.injected_tokens, top12.injected_tokens * 0.4)

    def test_budget_scales_across_model_tiers(self) -> None:
        bal = simulate_budget(tier_name="balanced")
        fast = simulate_budget(tier_name="fast")
        self.assertLess(fast[0].cost_per_1k_queries_usd, bal[0].cost_per_1k_queries_usd)

    def test_cli_entry_returns_zero(self) -> None:
        self.assertEqual(main(["--scenario", "fusion"]), 0)
        self.assertEqual(main(["--scenario", "all"]), 0)


if __name__ == "__main__":
    unittest.main()
