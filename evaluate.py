"""Rigorous dev vs. held-out evaluation on the deterministic synthetic corpus.

Protocol:
  1. Generate a deterministic synthetic corpus with strictly disjoint
     `dev` and `held_out` query splits (zero canonical-token-set overlap).
     Out-of-scope queries are split into `oos_unseen` (pure unseen words +
     optional common filler) and `oos_mixed` (unseen words combined with
     in-corpus common and shared ambiguous terms, so BM25 returns matches
     and abstention must rely on evidence strength).
  2. Tune `(abstain_evidence, early_exit_confidence)` for each adaptive
     policy STRICTLY on the `dev` split using an explicit grid and utility
     objective. Freeze those thresholds before evaluating `held_out`.
  3. Evaluate fixed baselines, posting-order ablations (`doc_id` vs.
     `impact`), and adaptive policies on BOTH `dev` and `held_out`
     separately, reporting per-topic variance and Pareto optimality.
  4. Verify frozen seed-20261228 dev-tuned thresholds across 5 independent
     held-out seeds (never re-tuned) for robustness.

Outputs: results/results.json and results/results.md.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from adaptive_retrieval import (
    AdaptivePolicy,
    HybridRetriever,
    Query,
    SearchResult,
    generate_benchmark,
    tokenize,
)

HERE = Path(__file__).parent
RunFn = Callable[[HybridRetriever, str], SearchResult]

PRIMARY_SEED = 20261228
ROBUSTNESS_SEEDS = [20261228, 101, 202, 303, 404]

ABSTAIN_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
CONFIDENCE_GRID = [0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
COST_PENALTY_WEIGHT = 0.05


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank-interpolated percentile for `p` in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (p / 100.0) * (len(xs) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return xs[lo]
    frac = idx - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _query_overlap(dev_queries: list[Query], held_out_queries: list[Query]) -> int:
    dev_keys = {frozenset(tokenize(q.text)) for q in dev_queries}
    held_keys = {frozenset(tokenize(q.text)) for q in held_out_queries}
    return len(dev_keys & held_keys)


def evaluate_policy(
    name: str,
    run_fn: RunFn,
    retriever: HybridRetriever,
    queries: list[Query],
) -> dict[str, object]:
    """Evaluate a policy on a query list in a single pass per query."""
    topic_of = {d.doc_id: d.topic for d in retriever.docs}
    in_scope_total = 0
    answered_in_scope = 0
    top1 = 0.0
    selective_top1 = 0.0
    precisions = 0.0
    hits = 0.0
    rr_sum = 0.0

    per_topic_total: dict[str, int] = {}
    per_topic_correct: dict[str, int] = {}

    oos_unseen_total = 0
    oos_unseen_abstain = 0
    oos_mixed_total = 0
    oos_mixed_abstain = 0

    costs: list[float] = []
    postings: list[float] = []
    docs_scored: list[float] = []
    latencies: list[float] = []
    escalated = 0
    bound_exits = 0
    exhausted_exits = 0

    for q in queries:
        start = time.perf_counter()
        result: SearchResult = run_fn(retriever, q.text)
        latencies.append((time.perf_counter() - start) * 1000.0)

        costs.append(float(result.cost.total_units))
        postings.append(float(result.cost.postings_visited))
        docs_scored.append(float(result.cost.docs_scored))
        if result.cost.stages >= 2:
            escalated += 1
        if result.exit_reason == "early_exit_bound":
            bound_exits += 1
        if result.exit_reason == "early_exit_exhausted":
            exhausted_exits += 1

        if q.topic is None:
            if q.category == "oos_unseen":
                oos_unseen_total += 1
                if result.abstained:
                    oos_unseen_abstain += 1
            else:
                oos_mixed_total += 1
                if result.abstained:
                    oos_mixed_abstain += 1
            continue

        in_scope_total += 1
        per_topic_total[q.topic] = per_topic_total.get(q.topic, 0) + 1
        per_topic_correct.setdefault(q.topic, 0)

        if result.abstained or not result.ranked:
            continue

        answered_in_scope += 1
        ranked_topics = [topic_of[doc_id] for doc_id, _ in result.ranked]
        if ranked_topics[0] == q.topic:
            top1 += 1.0
            selective_top1 += 1.0
            per_topic_correct[q.topic] += 1
        precisions += sum(t == q.topic for t in ranked_topics) / len(ranked_topics)
        if q.topic in ranked_topics:
            hits += 1.0
            rr_sum += 1.0 / (ranked_topics.index(q.topic) + 1)

    n_all = len(queries)
    oos_total = oos_unseen_total + oos_mixed_total
    oos_abstain = oos_unseen_abstain + oos_mixed_abstain
    topic_accs = [
        per_topic_correct[t] / per_topic_total[t]
        for t in sorted(per_topic_total)
    ]

    return {
        "policy": name,
        "in_scope_queries": in_scope_total,
        "oos_unseen_queries": oos_unseen_total,
        "oos_mixed_queries": oos_mixed_total,
        "answered_in_scope": answered_in_scope,
        "in_scope_coverage": round(answered_in_scope / in_scope_total, 4),
        # Accuracy denominators are ALL in-scope queries: abstaining on an
        # answerable query counts against the policy.
        "top1_accuracy": round(top1 / in_scope_total, 4),
        "selective_top1_accuracy": (
            round(selective_top1 / answered_in_scope, 4)
            if answered_in_scope
            else 0.0
        ),
        "precision_at_k": round(precisions / in_scope_total, 4),
        "hit_at_k": round(hits / in_scope_total, 4),
        "mrr": round(rr_sum / in_scope_total, 4),
        "oos_unseen_abstain": (
            round(oos_unseen_abstain / oos_unseen_total, 4)
            if oos_unseen_total
            else None
        ),
        "oos_mixed_abstain": (
            round(oos_mixed_abstain / oos_mixed_total, 4)
            if oos_mixed_total
            else None
        ),
        "oos_overall_abstain": (
            round(oos_abstain / oos_total, 4) if oos_total else None
        ),
        "mean_cost_units": round(sum(costs) / n_all, 1),
        "p95_cost_units": round(percentile(costs, 95.0), 1),
        "mean_postings_visited": round(sum(postings) / n_all, 1),
        "mean_docs_scored": round(sum(docs_scored) / n_all, 1),
        "escalation_rate": round(escalated / n_all, 4),
        "bound_exit_rate": round(bound_exits / n_all, 4),
        "exhausted_exit_rate": round(exhausted_exits / n_all, 4),
        "per_topic_top1_min": round(min(topic_accs), 4) if topic_accs else 0.0,
        "per_topic_top1_max": round(max(topic_accs), 4) if topic_accs else 0.0,
        "per_topic_top1_std": (
            round(statistics.pstdev(topic_accs), 4) if topic_accs else 0.0
        ),
        "mean_latency_ms": round(sum(latencies) / n_all, 3),
        "p95_latency_ms": round(percentile(latencies, 95.0), 3),
    }


def _mark_pareto(rows: list[dict[str, object]]) -> None:
    """Flag policies that are non-dominated on (mean_cost_units, top1_accuracy)."""
    for row in rows:
        cost_i = float(row["mean_cost_units"])
        acc_i = float(row["top1_accuracy"])
        dominated = False
        for other in rows:
            if other is row:
                continue
            cost_j = float(other["mean_cost_units"])
            acc_j = float(other["top1_accuracy"])
            if cost_j <= cost_i and acc_j >= acc_i and (
                cost_j < cost_i or acc_j > acc_i
            ):
                dominated = True
                break
        row["pareto_optimal"] = not dominated


def _utility(metrics: dict[str, object], ref_full_cost: float) -> float:
    acc = float(metrics["top1_accuracy"])
    oos = float(metrics["oos_overall_abstain"] or 0.0)
    norm_cost = float(metrics["mean_cost_units"]) / max(ref_full_cost, 1.0)
    return 0.5 * acc + 0.5 * oos - COST_PENALTY_WEIGHT * norm_cost


def tune_policy_on_dev(
    name: str,
    base_kwargs: dict[str, object],
    retriever: HybridRetriever,
    dev_queries: list[Query],
    ref_full_cost: float,
) -> tuple[AdaptivePolicy, dict[str, object]]:
    """Grid-search `(abstain_evidence, early_exit_confidence)` on dev ONLY.

    Caches the underlying stage-1 and stage-2 traversal results per query
    so the grid search is exact and fast without altering any policy logic.
    """
    stage1_budget = int(base_kwargs["stage1_budget"])  # type: ignore[arg-type]
    stage2_budget = int(base_kwargs["stage2_budget"])  # type: ignore[arg-type]
    alpha = float(base_kwargs["alpha"])  # type: ignore[arg-type]
    posting_order = base_kwargs["posting_order"]  # type: ignore[assignment]
    use_exhaustion_guard = bool(base_kwargs.get("use_exhaustion_guard", True))
    use_bound_certificate = bool(base_kwargs.get("use_bound_certificate", False))
    use_bm25_certificate = bool(base_kwargs.get("use_bm25_certificate", False))

    cached: dict[str, tuple[SearchResult, SearchResult]] = {}
    for q in dev_queries:
        if q.text in cached:
            continue
        state = retriever._start_traversal(
            q.text, k=10, alpha=alpha, posting_order=posting_order  # type: ignore[arg-type]
        )
        s1 = retriever._advance_traversal(state, stage1_budget, exit_reason="stage1")
        s2 = retriever._advance_traversal(state, stage2_budget, exit_reason="escalated")
        cached[q.text] = (s1, s2)

    best_score = float("-inf")
    best_policy: AdaptivePolicy | None = None
    best_metrics: dict[str, object] | None = None
    for abstain_thr in ABSTAIN_GRID:
        for conf_thr in CONFIDENCE_GRID:
            policy = AdaptivePolicy(
                abstain_evidence=abstain_thr,
                early_exit_confidence=conf_thr,
                **base_kwargs,  # type: ignore[arg-type]
            )

            def _run_cached(
                _r: HybridRetriever,
                q_text: str,
                _a: float = abstain_thr,
                _c: float = conf_thr,
            ) -> SearchResult:
                first_raw, second_raw = cached[q_text]
                if not first_raw.ranked or first_raw.evidence < _a:
                    return SearchResult(
                        ranked=[],
                        cost=first_raw.cost,
                        evidence=first_raw.evidence,
                        confidence=first_raw.confidence,
                        abstained=True,
                        terms_used=first_raw.terms_used,
                        exhausted=first_raw.exhausted,
                        rank1_certified=first_raw.rank1_certified,
                        bm25_rank1_certified=first_raw.bm25_rank1_certified,
                        exit_reason="abstain",
                    )
                if use_exhaustion_guard and first_raw.exhausted:
                    return SearchResult(
                        ranked=first_raw.ranked,
                        cost=first_raw.cost,
                        evidence=first_raw.evidence,
                        confidence=first_raw.confidence,
                        abstained=False,
                        terms_used=first_raw.terms_used,
                        exhausted=first_raw.exhausted,
                        rank1_certified=first_raw.rank1_certified,
                        bm25_rank1_certified=first_raw.bm25_rank1_certified,
                        exit_reason="early_exit_exhausted",
                    )
                if use_bound_certificate and first_raw.rank1_certified:
                    return SearchResult(
                        ranked=first_raw.ranked,
                        cost=first_raw.cost,
                        evidence=first_raw.evidence,
                        confidence=first_raw.confidence,
                        abstained=False,
                        terms_used=first_raw.terms_used,
                        exhausted=first_raw.exhausted,
                        rank1_certified=first_raw.rank1_certified,
                        bm25_rank1_certified=first_raw.bm25_rank1_certified,
                        exit_reason="early_exit_bound",
                    )
                if use_bm25_certificate and first_raw.bm25_rank1_certified:
                    return SearchResult(
                        ranked=first_raw.ranked,
                        cost=first_raw.cost,
                        evidence=first_raw.evidence,
                        confidence=first_raw.confidence,
                        abstained=False,
                        terms_used=first_raw.terms_used,
                        exhausted=first_raw.exhausted,
                        rank1_certified=first_raw.rank1_certified,
                        bm25_rank1_certified=first_raw.bm25_rank1_certified,
                        exit_reason="early_exit_bound",
                    )
                if first_raw.confidence >= _c:
                    return SearchResult(
                        ranked=first_raw.ranked,
                        cost=first_raw.cost,
                        evidence=first_raw.evidence,
                        confidence=first_raw.confidence,
                        abstained=False,
                        terms_used=first_raw.terms_used,
                        exhausted=first_raw.exhausted,
                        rank1_certified=first_raw.rank1_certified,
                        bm25_rank1_certified=first_raw.bm25_rank1_certified,
                        exit_reason="early_exit_margin",
                    )
                if not second_raw.ranked or second_raw.evidence < _a:
                    return SearchResult(
                        ranked=[],
                        cost=second_raw.cost,
                        evidence=second_raw.evidence,
                        confidence=second_raw.confidence,
                        abstained=True,
                        terms_used=second_raw.terms_used,
                        exhausted=second_raw.exhausted,
                        rank1_certified=second_raw.rank1_certified,
                        bm25_rank1_certified=second_raw.bm25_rank1_certified,
                        exit_reason="escalated_abstain",
                    )
                return second_raw

            metrics = evaluate_policy(name, _run_cached, retriever, dev_queries)
            score = _utility(metrics, ref_full_cost)
            # Deterministic tie-break: higher utility, then lower cost.
            if score > best_score or (
                math.isclose(score, best_score, abs_tol=1e-12)
                and best_metrics is not None
                and float(metrics["mean_cost_units"])
                < float(best_metrics["mean_cost_units"])
            ):
                best_score = score
                best_policy = policy
                best_metrics = metrics
    assert best_policy is not None and best_metrics is not None
    tuning_record = {
        "policy": name,
        "abstain_evidence": best_policy.abstain_evidence,
        "early_exit_confidence": best_policy.early_exit_confidence,
        "dev_utility": round(best_score, 4),
        "dev_top1_accuracy": best_metrics["top1_accuracy"],
        "dev_oos_overall_abstain": best_metrics["oos_overall_abstain"],
        "dev_oos_mixed_abstain": best_metrics["oos_mixed_abstain"],
        "dev_mean_cost_units": best_metrics["mean_cost_units"],
        "params": asdict(best_policy),
    }
    return best_policy, tuning_record


def evidence_summary(
    retriever: HybridRetriever,
    queries: list[Query],
    alpha: float = 0.7,
    budget_postings: int = 60,
) -> dict[str, dict[str, float]]:
    """Summarize stage-1 evidence distribution by query category."""
    buckets: dict[str, list[float]] = {
        "in_scope": [],
        "oos_unseen": [],
        "oos_mixed": [],
    }
    for q in queries:
        res = retriever.search(
            q.text, k=10, alpha=alpha, budget_postings=budget_postings
        )
        buckets[q.category].append(res.evidence)
    out: dict[str, dict[str, float]] = {}
    for cat, vals in buckets.items():
        out[cat] = {
            "count": len(vals),
            "min": round(min(vals), 4) if vals else 0.0,
            "p05": round(percentile(vals, 5.0), 4) if vals else 0.0,
            "median": round(statistics.median(vals), 4) if vals else 0.0,
            "p95": round(percentile(vals, 95.0), 4) if vals else 0.0,
            "max": round(max(vals), 4) if vals else 0.0,
        }
    return out


def _format_table(rows: list[dict[str, object]]) -> str:
    header = (
        "| Policy | Top-1 | Sel-Acc | Cov | P@k | MRR | OOS-Unseen | OOS-Mixed "
        "| OOS-All | Cost | P95-Cost | Esc% | Bound% | Topic-Std | Lat(ms) | Pareto |"
    )
    sep = "|" + "---|" * 16
    lines = [header, sep]
    for r in rows:
        pareto = "yes" if r["pareto_optimal"] else "no"
        lines.append(
            f"| {r['policy']} "
            f"| {r['top1_accuracy']:.3f} "
            f"| {r['selective_top1_accuracy']:.3f} "
            f"| {r['in_scope_coverage']:.3f} "
            f"| {r['precision_at_k']:.3f} "
            f"| {r['mrr']:.3f} "
            f"| {r['oos_unseen_abstain']:.3f} "
            f"| {r['oos_mixed_abstain']:.3f} "
            f"| {r['oos_overall_abstain']:.3f} "
            f"| {r['mean_cost_units']:.1f} "
            f"| {r['p95_cost_units']:.1f} "
            f"| {100.0 * float(r['escalation_rate']):.1f}% "
            f"| {100.0 * float(r['bound_exit_rate']):.1f}% "
            f"| {r['per_topic_top1_std']:.3f} "
            f"| {r['mean_latency_ms']:.3f} "
            f"| {pareto} |"
        )
    return "\n".join(lines)


def _run_multiseed_robustness(
    frozen_policies: dict[str, AdaptivePolicy],
) -> list[dict[str, object]]:
    """Evaluate frozen dev-tuned policies on 5 independent held-out splits."""
    policy_names = [
        "bm25_full",
        "hybrid_full",
        "bm25_budget25_impact",
        "hybrid_budget60_docid",
        "hybrid_budget60_impact",
        *frozen_policies.keys(),
    ]
    accum: dict[str, dict[str, list[float]]] = {
        name: {
            "top1_accuracy": [],
            "oos_overall_abstain": [],
            "oos_mixed_abstain": [],
            "mean_cost_units": [],
            "escalation_rate": [],
            "per_topic_top1_std": [],
        }
        for name in policy_names
    }

    for seed in ROBUSTNESS_SEEDS:
        split = generate_benchmark(seed=seed)
        retriever = HybridRetriever(split.docs)
        run_map: dict[str, RunFn] = {
            "bm25_full": lambda r, q: r.search(
                q, k=10, alpha=1.0, posting_order="impact"
            ),
            "hybrid_full": lambda r, q: r.search(
                q, k=10, alpha=0.7, posting_order="impact"
            ),
            "bm25_budget25_impact": lambda r, q: r.search(
                q, k=10, alpha=1.0, budget_postings=25, posting_order="impact"
            ),
            "hybrid_budget60_docid": lambda r, q: r.search(
                q, k=10, alpha=0.7, budget_postings=60, posting_order="doc_id"
            ),
            "hybrid_budget60_impact": lambda r, q: r.search(
                q, k=10, alpha=0.7, budget_postings=60, posting_order="impact"
            ),
        }
        for name, pol in frozen_policies.items():
            run_map[name] = pol.run

        for name in policy_names:
            m = evaluate_policy(name, run_map[name], retriever, split.held_out_queries)
            for key in accum[name]:
                accum[name][key].append(float(m[key] or 0.0))

    summary: list[dict[str, object]] = []
    for name in policy_names:
        row: dict[str, object] = {"policy": name, "seeds": len(ROBUSTNESS_SEEDS)}
        for key, vals in accum[name].items():
            row[f"{key}_mean"] = round(statistics.mean(vals), 4)
            row[f"{key}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        summary.append(row)
    return summary


def main() -> None:
    split = generate_benchmark(seed=PRIMARY_SEED)
    overlap = _query_overlap(split.dev_queries, split.held_out_queries)
    if overlap != 0:
        raise RuntimeError(f"Dev/held-out leakage detected: {overlap} overlapping queries")

    retriever = HybridRetriever(split.docs)

    # Warm up code paths briefly before timing measurements.
    for q in split.dev_queries[:10]:
        retriever.search(q.text, k=10, alpha=0.7, budget_postings=60)

    # Fixed reference policies (no tuning).
    fixed_policies: list[tuple[str, RunFn]] = [
        (
            "bm25_full",
            lambda r, q: r.search(q, k=10, alpha=1.0, posting_order="impact"),
        ),
        (
            "hybrid_full",
            lambda r, q: r.search(q, k=10, alpha=0.7, posting_order="impact"),
        ),
        (
            "bm25_budget25_impact",
            lambda r, q: r.search(
                q, k=10, alpha=1.0, budget_postings=25, posting_order="impact"
            ),
        ),
        (
            "hybrid_budget60_docid",
            lambda r, q: r.search(
                q, k=10, alpha=0.7, budget_postings=60, posting_order="doc_id"
            ),
        ),
        (
            "hybrid_budget60_impact",
            lambda r, q: r.search(
                q, k=10, alpha=0.7, budget_postings=60, posting_order="impact"
            ),
        ),
        (
            "hybrid_budget150_impact",
            lambda r, q: r.search(
                q, k=10, alpha=0.7, budget_postings=150, posting_order="impact"
            ),
        ),
    ]

    ref_full_dev = evaluate_policy(
        "hybrid_full", fixed_policies[1][1], retriever, split.dev_queries
    )
    ref_full_cost = float(ref_full_dev["mean_cost_units"])

    # Tune adaptive policy thresholds strictly on the dev split.
    adaptive_specs: list[tuple[str, dict[str, object]]] = [
        (
            "adaptive_margin_docid",
            {
                "stage1_budget": 60,
                "stage2_budget": 250,
                "alpha": 0.7,
                "posting_order": "doc_id",
                "use_exhaustion_guard": False,
                "use_bound_certificate": False,
            },
        ),
        (
            "adaptive_impact",
            {
                "stage1_budget": 60,
                "stage2_budget": 250,
                "alpha": 0.7,
                "posting_order": "impact",
                "use_exhaustion_guard": True,
                "use_bound_certificate": False,
            },
        ),
        (
            "adaptive_bound_bm25",
            {
                "stage1_budget": 60,
                "stage2_budget": 250,
                "alpha": 1.0,
                "posting_order": "impact",
                "use_exhaustion_guard": True,
                "use_bound_certificate": True,
            },
        ),
        (
            "adaptive_bound_hybrid",
            {
                "stage1_budget": 60,
                "stage2_budget": 250,
                "alpha": 0.7,
                "posting_order": "impact",
                "use_exhaustion_guard": True,
                "use_bound_certificate": True,
            },
        ),
        (
            "adaptive_tight25_bm25_margin",
            {
                "stage1_budget": 25,
                "stage2_budget": 250,
                "alpha": 1.0,
                "posting_order": "impact",
                "use_exhaustion_guard": True,
                "use_bound_certificate": False,
            },
        ),
        (
            "adaptive_tight25_bm25_bound",
            {
                "stage1_budget": 25,
                "stage2_budget": 250,
                "alpha": 1.0,
                "posting_order": "impact",
                "use_exhaustion_guard": True,
                "use_bound_certificate": True,
            },
        ),
    ]

    frozen_policies: dict[str, AdaptivePolicy] = {}
    tuning_records: list[dict[str, object]] = []
    for name, kwargs in adaptive_specs:
        pol, rec = tune_policy_on_dev(
            name, kwargs, retriever, split.dev_queries, ref_full_cost
        )
        frozen_policies[name] = pol
        tuning_records.append(rec)

    all_policies: list[tuple[str, RunFn]] = [
        *fixed_policies,
        *((name, pol.run) for name, pol in frozen_policies.items()),
    ]

    # Evaluate separately on dev and held-out (thresholds frozen).
    dev_rows = [
        evaluate_policy(name, fn, retriever, split.dev_queries)
        for name, fn in all_policies
    ]
    held_out_rows = [
        evaluate_policy(name, fn, retriever, split.held_out_queries)
        for name, fn in all_policies
    ]
    _mark_pareto(dev_rows)
    _mark_pareto(held_out_rows)

    evidence_dev = evidence_summary(retriever, split.dev_queries)
    evidence_held = evidence_summary(retriever, split.held_out_queries)
    robustness = _run_multiseed_robustness(frozen_policies)

    meta = {
        "seed": PRIMARY_SEED,
        "robustness_seeds": ROBUSTNESS_SEEDS,
        "documents": len(split.docs),
        "topics": len({d.topic for d in split.docs}),
        "dev_queries_total": len(split.dev_queries),
        "dev_in_scope": sum(q.topic is not None for q in split.dev_queries),
        "dev_oos_unseen": sum(q.category == "oos_unseen" for q in split.dev_queries),
        "dev_oos_mixed": sum(q.category == "oos_mixed" for q in split.dev_queries),
        "held_out_queries_total": len(split.held_out_queries),
        "held_out_in_scope": sum(q.topic is not None for q in split.held_out_queries),
        "held_out_oos_unseen": sum(
            q.category == "oos_unseen" for q in split.held_out_queries
        ),
        "held_out_oos_mixed": sum(
            q.category == "oos_mixed" for q in split.held_out_queries
        ),
        "dev_held_out_query_overlap": overlap,
        "tuning_objective": (
            f"0.5 * top1_accuracy + 0.5 * oos_overall_abstain "
            f"- {COST_PENALTY_WEIGHT} * (mean_cost_units / hybrid_full_dev_cost)"
        ),
        "abstain_grid": ABSTAIN_GRID,
        "confidence_grid": CONFIDENCE_GRID,
        "note": (
            "Synthetic corpus only; NOT RL, NOT generative, NO learned policy. "
            "Thresholds are scalar heuristics tuned strictly on dev and frozen "
            "for held-out and multi-seed evaluation. Cost units are deterministic; "
            "latency is machine-dependent."
        ),
    }

    payload = {
        "meta": meta,
        "tuning_dev_only": tuning_records,
        "evidence_summary": {
            "dev": evidence_dev,
            "held_out": evidence_held,
        },
        "dev": dev_rows,
        "held_out": held_out_rows,
        "multiseed_held_out_robustness": robustness,
    }

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    tuning_table_lines = [
        "| Policy | abstain_evidence | early_exit_confidence | Dev utility | Dev Top-1 | Dev OOS-All | Dev OOS-Mixed | Dev Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rec in tuning_records:
        tuning_table_lines.append(
            f"| {rec['policy']} | {rec['abstain_evidence']:.2f} "
            f"| {rec['early_exit_confidence']:.3f} | {rec['dev_utility']:.4f} "
            f"| {rec['dev_top1_accuracy']:.3f} | {rec['dev_oos_overall_abstain']:.3f} "
            f"| {rec['dev_oos_mixed_abstain']:.3f} | {rec['dev_mean_cost_units']:.1f} |"
        )

    ev_lines = [
        "| Split | Category | Count | Min | P05 | Median | P95 | Max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for split_name, summary in [("dev", evidence_dev), ("held_out", evidence_held)]:
        for cat in ("in_scope", "oos_unseen", "oos_mixed"):
            s = summary[cat]
            ev_lines.append(
                f"| {split_name} | {cat} | {s['count']} | {s['min']:.3f} "
                f"| {s['p05']:.3f} | {s['median']:.3f} | {s['p95']:.3f} | {s['max']:.3f} |"
            )

    rob_lines = [
        "| Policy | Top-1 (mean ± std) | OOS-All (mean ± std) | OOS-Mixed (mean ± std) | Cost (mean ± std) | Esc% (mean ± std) | Topic-Std (mean) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in robustness:
        rob_lines.append(
            f"| {r['policy']} "
            f"| {r['top1_accuracy_mean']:.3f} ± {r['top1_accuracy_std']:.3f} "
            f"| {r['oos_overall_abstain_mean']:.3f} ± {r['oos_overall_abstain_std']:.3f} "
            f"| {r['oos_mixed_abstain_mean']:.3f} ± {r['oos_mixed_abstain_std']:.3f} "
            f"| {r['mean_cost_units_mean']:.1f} ± {r['mean_cost_units_std']:.1f} "
            f"| {100.0 * float(r['escalation_rate_mean']):.1f}% ± {100.0 * float(r['escalation_rate_std']):.1f}% "
            f"| {r['per_topic_top1_std_mean']:.3f} |"
        )

    md = (
        "# Evaluation Results (Synthetic Corpus, Dev vs. Held-Out)\n\n"
        f"**Seed:** `{PRIMARY_SEED}` · **Corpus:** {meta['documents']} docs, "
        f"{meta['topics']} topics · **Dev:** {meta['dev_in_scope']} in-scope + "
        f"{meta['dev_oos_unseen']} OOS-unseen + {meta['dev_oos_mixed']} OOS-mixed · "
        f"**Held-out:** {meta['held_out_in_scope']} in-scope + "
        f"{meta['held_out_oos_unseen']} OOS-unseen + "
        f"{meta['held_out_oos_mixed']} OOS-mixed · "
        f"**Query overlap (dev vs. held-out):** {overlap}.\n\n"
        "Thresholds were tuned **strictly on dev** and frozen before evaluating "
        "held-out and the 5-seed robustness check. Accuracy denominators are "
        "ALL in-scope queries (abstaining on an answerable query counts against "
        "the policy). Cost units = postings visited + documents scored "
        "(deterministic). Latency is wall-clock on the run machine.\n\n"
        "## Dev Split (Threshold-Tuning Split)\n\n"
        + _format_table(dev_rows)
        + "\n\n## Held-Out Split (Frozen Thresholds — Primary Report)\n\n"
        + _format_table(held_out_rows)
        + "\n\n## Dev-Only Tuned Thresholds\n\n"
        + f"Objective: `{meta['tuning_objective']}`\n\n"
        + "\n".join(tuning_table_lines)
        + "\n\n## Stage-1 Evidence Distribution (alpha=0.7, budget=60, impact)\n\n"
        + "\n".join(ev_lines)
        + f"\n\n## Multi-Seed Held-Out Robustness ({len(ROBUSTNESS_SEEDS)} Seeds, Frozen Seed-{PRIMARY_SEED} Thresholds)\n\n"
        + "\n".join(rob_lines)
        + "\n"
    )
    (out_dir / "results.md").write_text(md, encoding="utf-8")

    print("=== HELD-OUT SPLIT (FROZEN THRESHOLDS) ===")
    print(_format_table(held_out_rows))
    print("\n=== DEV SPLIT (TUNING SPLIT) ===")
    print(_format_table(dev_rows))
    print("\n=== DEV-ONLY TUNED THRESHOLDS ===")
    print("\n".join(tuning_table_lines))
    print("\n=== EVIDENCE SUMMARY ===")
    print("\n".join(ev_lines))
    print("\n=== MULTI-SEED ROBUSTNESS (FROZEN THRESHOLDS) ===")
    print("\n".join(rob_lines))


if __name__ == "__main__":
    main()
