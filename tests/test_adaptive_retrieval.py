import math

import pytest

from adaptive_retrieval import (
    AdaptivePolicy,
    Document,
    HybridRetriever,
    Query,
    generate_benchmark,
    generate_corpus,
    tokenize,
)
from evaluate import _mark_pareto, _query_overlap, evaluate_policy, percentile


@pytest.fixture(scope="module")
def benchmark():
    return generate_benchmark()


@pytest.fixture(scope="module")
def corpus():
    return generate_corpus()


@pytest.fixture(scope="module")
def retriever(benchmark):
    return HybridRetriever(benchmark.docs)


# ---------------------------------------------------------------- basics

def test_tokenize_lowercases_and_splits():
    assert tokenize("Heart, CARDIAC! artery-2") == [
        "heart",
        "cardiac",
        "artery",
        "2",
    ]


def test_validation_rejects_invalid_params(retriever):
    with pytest.raises(ValueError):
        HybridRetriever([], dim=0)
    with pytest.raises(ValueError):
        HybridRetriever([], k1=-1.0)
    with pytest.raises(ValueError):
        HybridRetriever([], b=1.5)
    with pytest.raises(ValueError):
        retriever.search("heart", alpha=1.2)
    with pytest.raises(ValueError):
        retriever.search("heart", budget_postings=-5)
    with pytest.raises(ValueError):
        retriever.search("heart", posting_order="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdaptivePolicy(stage1_budget=100, stage2_budget=50).run(retriever, "heart")


def test_empty_corpus_and_empty_query():
    empty = HybridRetriever([])
    res = empty.search("heart artery")
    assert res.ranked == []
    assert res.evidence == 0.0
    assert res.cost.total_units == 0

    docs = [Document(0, "a", ""), Document(1, "b", "")]
    blank = HybridRetriever(docs)
    assert blank.search("heart").ranked == []
    assert blank.search("").ranked == []


# ---------------------------------------------------------------- corpus & split

def test_corpus_is_deterministic():
    docs_a, queries_a = generate_corpus()
    docs_b, queries_b = generate_corpus()
    assert [d.text for d in docs_a] == [d.text for d in docs_b]
    assert [q.text for q in queries_a] == [q.text for q in queries_b]


def test_corpus_shape(corpus):
    docs, queries = corpus
    assert len(docs) == 320
    assert len({d.topic for d in docs}) == 8
    assert sum(q.topic is not None for q in queries) == 200
    assert sum(q.topic is None for q in queries) == 40


def test_different_seed_changes_corpus():
    docs_a, _ = generate_corpus(seed=1)
    docs_b, _ = generate_corpus(seed=2)
    assert [d.text for d in docs_a] != [d.text for d in docs_b]


def test_benchmark_split_has_zero_overlap(benchmark):
    assert len(benchmark.docs) == 320
    assert len(benchmark.dev_queries) == 200
    assert len(benchmark.held_out_queries) == 300
    assert _query_overlap(benchmark.dev_queries, benchmark.held_out_queries) == 0

    dev_keys = [frozenset(tokenize(q.text)) for q in benchmark.dev_queries]
    held_keys = [frozenset(tokenize(q.text)) for q in benchmark.held_out_queries]
    assert len(dev_keys) == len(set(dev_keys))
    assert len(held_keys) == len(set(held_keys))

    for split in (benchmark.dev_queries, benchmark.held_out_queries):
        cats = {q.category for q in split}
        assert cats == {"in_scope", "oos_unseen", "oos_mixed"}


def test_oos_mixed_queries_match_corpus_postings(benchmark, retriever):
    mixed = [q for q in benchmark.held_out_queries if q.category == "oos_mixed"]
    assert mixed
    for q in mixed:
        res = retriever.search(q.text, k=10, alpha=0.7, budget_postings=60)
        # Mixed OOS must actually hit documents so abstention is non-trivial.
        assert res.cost.docs_scored > 0
        assert res.ranked


# ---------------------------------------------------------------- retrieval

def test_bm25_ranks_matching_doc_first():
    docs = [
        Document(0, "a", "heart heart artery valve"),
        Document(1, "b", "portfolio dividend equity bond"),
        Document(2, "c", "heart portfolio mixed words here"),
    ]
    r = HybridRetriever(docs)
    result = r.search("heart artery", alpha=1.0)
    assert result.ranked[0][0] == 0


def test_impact_ordering_fixes_docid_budget_bias():
    # Doc 0..4 weakly mention 'signal'; doc 5 mentions it heavily.
    docs = [
        Document(i, "decoy", "signal filler words other text")
        for i in range(5)
    ] + [Document(5, "target", "signal signal signal signal signal")]
    r = HybridRetriever(docs)
    docid_res = r.search(
        "signal", k=1, alpha=1.0, budget_postings=3, posting_order="doc_id"
    )
    impact_res = r.search(
        "signal", k=1, alpha=1.0, budget_postings=3, posting_order="impact"
    )
    assert docid_res.ranked[0][0] != 5
    assert impact_res.ranked[0][0] == 5


def test_idf_rare_term_beats_common_term(retriever):
    # 'study' is filler in most documents; 'pericardium' is rare.
    assert retriever.idf["pericardium"] > retriever.idf["study"]


def test_sparse_cosine_matches_dense_cosine(retriever):
    tokens = ["heart", "artery", "clinical", "heart"]
    dense_q = retriever._embed(tokens)
    sparse_q = retriever._embed_sparse(tokens)
    for doc_id in (0, 40, 120, 250):
        dvec = retriever.doc_vectors[doc_id]
        dense_cos = max(sum(q * d for q, d in zip(dense_q, dvec, strict=True)), 0.0)
        sparse_cos = retriever._sparse_cosine_pos(sparse_q, doc_id)
        assert math.isclose(dense_cos, sparse_cos, rel_tol=1e-12, abs_tol=1e-12)


def test_budget_caps_postings_visited(retriever):
    result = retriever.search("heart artery clinical patient", budget_postings=25)
    assert result.cost.postings_visited <= 25
    zero = retriever.search("heart artery", budget_postings=0)
    assert zero.cost.postings_visited == 0
    assert zero.ranked == []


def test_larger_budget_costs_at_least_as_much(retriever):
    q = "heart artery clinical patient therapy"
    small = retriever.search(q, budget_postings=30)
    large = retriever.search(q, budget_postings=300)
    assert large.cost.total_units >= small.cost.total_units
    assert large.cost.docs_scored >= small.cost.docs_scored


def test_unlimited_budget_uses_all_known_terms_and_exhausts(retriever):
    result = retriever.search("heart artery", budget_postings=None)
    assert result.terms_used == 2
    assert result.cost.postings_visited > 0
    assert result.exhausted is True
    assert result.rank1_certified is True
    assert result.bm25_rank1_certified is True


def test_unknown_query_returns_empty_with_zero_evidence(retriever):
    result = retriever.search("sourdough marinade skillet")
    assert result.ranked == []
    assert result.evidence == 0.0
    assert result.cost.docs_scored == 0
    assert result.exit_reason == "no_matches"


def test_scores_sorted_descending(retriever):
    result = retriever.search("tumour biopsy clinical", k=10)
    scores = [s for _, s in result.ranked]
    assert scores == sorted(scores, reverse=True)
    assert len(scores) <= 10


def test_cost_units_is_sum_of_parts(retriever):
    result = retriever.search("neuron synapse", budget_postings=100)
    assert result.cost.total_units == (
        result.cost.postings_visited + result.cost.docs_scored
    )


def test_embedding_is_unit_norm_and_deterministic(retriever):
    v1 = retriever._embed(["heart", "artery", "heart"])
    v2 = retriever._embed(["heart", "artery", "heart"])
    assert v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_alpha_extremes_run(retriever):
    for alpha in (0.0, 1.0):
        result = retriever.search("glacier carbon emission", alpha=alpha)
        assert result.ranked


# ---------------------------------------------------------------- incremental & certificates

@pytest.mark.parametrize("posting_order", ["impact", "doc_id"])
@pytest.mark.parametrize("alpha", [0.7, 1.0])
def test_incremental_stage2_matches_single_stage_search(
    retriever, benchmark, posting_order, alpha
):
    for q in benchmark.dev_queries[:40]:
        state = retriever._start_traversal(
            q.text, k=10, alpha=alpha, posting_order=posting_order
        )
        _ = retriever._advance_traversal(state, 60, exit_reason="stage1")
        inc = retriever._advance_traversal(state, 250, exit_reason="escalated")
        one = retriever.search(
            q.text,
            k=10,
            alpha=alpha,
            budget_postings=250,
            posting_order=posting_order,
        )
        assert inc.ranked == one.ranked
        assert inc.cost.postings_visited == one.cost.postings_visited
        assert inc.cost.docs_scored == one.cost.docs_scored
        assert inc.cost.stages == 2
        assert one.cost.stages == 1
        assert math.isclose(inc.evidence, one.evidence, rel_tol=1e-12)
        assert math.isclose(inc.confidence, one.confidence, rel_tol=1e-12)
        assert inc.rank1_certified == one.rank1_certified
        assert inc.bm25_rank1_certified == one.bm25_rank1_certified


def test_exact_upper_bound_certificates_have_zero_false_positives(
    retriever, benchmark
):
    queries = benchmark.dev_queries[:80]
    bm25_cert_count = 0
    hybrid_cert_count = 0
    for q in queries:
        full_bm25 = retriever.search(
            q.text, k=1, alpha=1.0, budget_postings=None, posting_order="impact"
        )
        full_hyb = retriever.search(
            q.text, k=1, alpha=0.7, budget_postings=None, posting_order="impact"
        )
        for budget in (15, 30, 60, 120):
            r_bm25 = retriever.search(
                q.text,
                k=1,
                alpha=1.0,
                budget_postings=budget,
                posting_order="impact",
            )
            if r_bm25.bm25_rank1_certified:
                bm25_cert_count += 1
                assert r_bm25.ranked[0][0] == full_bm25.ranked[0][0]

            r_hyb = retriever.search(
                q.text,
                k=1,
                alpha=0.7,
                budget_postings=budget,
                posting_order="impact",
            )
            if r_hyb.rank1_certified:
                hybrid_cert_count += 1
                assert r_hyb.ranked[0][0] == full_hyb.ranked[0][0]
            if r_hyb.bm25_rank1_certified:
                assert r_hyb.ranked

    assert bm25_cert_count > 0
    assert hybrid_cert_count > 0


# ---------------------------------------------------------------- policy

def test_adaptive_abstains_on_oos_unseen_and_mixed(retriever, benchmark):
    unseen = [q for q in benchmark.dev_queries if q.category == "oos_unseen"]
    mixed = [q for q in benchmark.dev_queries if q.category == "oos_mixed"]

    # The old hand-set 0.35 threshold misses some mixed OOS queries, showing
    # that oos_mixed is genuinely harder than oos_unseen.
    hand_set = AdaptivePolicy(abstain_evidence=0.35)
    assert all(hand_set.run(retriever, q.text).abstained for q in unseen)
    mixed_rate_35 = sum(hand_set.run(retriever, q.text).abstained for q in mixed) / len(
        mixed
    )
    assert 0.5 <= mixed_rate_35 < 1.0

    # Dev-tuned 0.40 abstains on both categories on the dev split.
    tuned = AdaptivePolicy(abstain_evidence=0.40)
    assert all(tuned.run(retriever, q.text).abstained for q in unseen)
    assert all(tuned.run(retriever, q.text).abstained for q in mixed)


def test_adaptive_answers_in_scope(retriever, benchmark):
    policy = AdaptivePolicy(abstain_evidence=0.30)
    in_scope = [q for q in benchmark.dev_queries if q.topic is not None]
    coverage = sum(not policy.run(retriever, q.text).abstained for q in in_scope) / len(
        in_scope
    )
    assert coverage >= 0.98


def test_adaptive_early_exit_and_escalation_both_occur(retriever, benchmark):
    policy = AdaptivePolicy(
        abstain_evidence=0.30, early_exit_confidence=0.05
    )
    stages = [
        policy.run(retriever, q.text).cost.stages
        for q in benchmark.dev_queries
        if q.topic is not None
    ]
    assert 1 in stages
    assert 2 in stages


def test_exhaustion_guard_skips_stage2_when_exhausted(retriever):
    # Rare single-term query fits completely in stage1_budget=60.
    rare_term = min(retriever.postings, key=lambda t: len(retriever.postings[t]))
    policy = AdaptivePolicy(
        stage1_budget=60,
        stage2_budget=250,
        abstain_evidence=0.0,
        early_exit_confidence=1.0,  # would always escalate without guard
        use_exhaustion_guard=True,
    )
    res = policy.run(retriever, rare_term)
    assert res.exhausted is True
    assert res.cost.stages == 1
    assert res.exit_reason == "early_exit_exhausted"


def test_adaptive_cheaper_than_full_on_average(retriever, benchmark):
    policy = AdaptivePolicy(abstain_evidence=0.30, early_exit_confidence=0.05)
    queries = benchmark.dev_queries
    adaptive_cost = sum(
        policy.run(retriever, q.text).cost.total_units for q in queries
    ) / len(queries)
    full_cost = sum(
        retriever.search(q.text, posting_order="impact").cost.total_units
        for q in queries
    ) / len(queries)
    assert adaptive_cost < full_cost


def test_bound_certificate_policy_triggers_bound_exits(retriever, benchmark):
    policy = AdaptivePolicy(
        alpha=1.0,
        abstain_evidence=0.30,
        early_exit_confidence=0.10,
        use_exhaustion_guard=True,
        use_bound_certificate=True,
    )
    reasons = [
        policy.run(retriever, q.text).exit_reason
        for q in benchmark.dev_queries
        if q.topic is not None
    ]
    assert "early_exit_bound" in reasons


# ---------------------------------------------------------------- evaluate helpers

def test_percentile_and_pareto_helpers():
    assert percentile([], 95) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert math.isclose(percentile([0.0, 100.0], 25), 25.0)

    rows = [
        {"policy": "cheap_weak", "mean_cost_units": 50.0, "top1_accuracy": 0.80},
        {"policy": "dominated", "mean_cost_units": 100.0, "top1_accuracy": 0.80},
        {"policy": "mid", "mean_cost_units": 100.0, "top1_accuracy": 0.90},
        {"policy": "full", "mean_cost_units": 200.0, "top1_accuracy": 0.95},
    ]
    _mark_pareto(rows)
    assert [r["pareto_optimal"] for r in rows] == [True, False, True, True]


def test_evaluate_policy_single_pass_and_abstention_accounting(retriever):
    calls = 0

    def counting_run(r: HybridRetriever, q_text: str):
        nonlocal calls
        calls += 1
        res = r.search(q_text, k=10, alpha=1.0, budget_postings=60)
        if "sourdough" in q_text:
            res.abstained = True
            res.ranked = []
        return res

    queries = [
        Query("heart artery", "cardiology", "in_scope"),
        Query("sourdough heart", "cardiology", "in_scope"),  # forced abstain
        Query("sourdough marinade", None, "oos_unseen"),
    ]
    m = evaluate_policy("test", counting_run, retriever, queries)
    assert calls == len(queries)  # no duplicate OOS pass
    assert m["in_scope_coverage"] == 0.5
    assert m["top1_accuracy"] == 0.5  # abstention counts against all in-scope
    assert m["selective_top1_accuracy"] == 1.0  # answered query was right
    assert m["oos_unseen_abstain"] == 1.0
