"""Offline demo: adaptive routing on a small built-in corpus.

No downloads, no model weights: BM25 + TF-IDF/LSA over 16 short documents
written for this demo, showing the routing decision (margin vs threshold),
the fused ranking when escalating, and the deterministic cost accounting.
For real-data numbers see the BEIR studies in the README; this demo only
illustrates the mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass

from beir_real import BM25Index, LsaIndex
from efficient_adaptive_retrieval.dense import union_blend_fuse

DEMO_CORPUS: list[tuple[str, str]] = [
    ("d01", "BM25 ranking function term frequency inverse document frequency "
            "lexical retrieval baseline"),
    ("d02", "Dense retrieval encodes queries and documents as vectors and "
            "searches by cosine similarity"),
    ("d03", "Hybrid search fuses lexical and dense rankings with reciprocal "
            "rank fusion or score blending"),
    ("d04", "Cross encoder reranking scores query document pairs jointly "
            "and is accurate but expensive per candidate"),
    ("d05", "Adaptive routing escalates to a costly stage only when a cheap "
            "confidence signal is low"),
    ("d06", "Vitamin D supplementation dosage for adults with deficiency "
            "and bone health"),
    ("d07", "Photosynthesis converts sunlight water and carbon dioxide "
            "into oxygen and glucose in plants"),
    ("d08", "The French Revolution reshaped politics in Europe during the "
            "late eighteenth century"),
    ("d09", "Neural networks learn representations through layers of "
            "weighted connections and nonlinear activations"),
    ("d10", "Inverted indexes store posting lists for each term to answer "
            "keyword queries quickly"),
    ("d11", "Approximate nearest neighbour search trades recall for speed "
            "in large vector collections"),
    ("d12", "Calibration measures whether predicted probabilities match "
            "observed frequencies"),
    ("d13", "Conformal prediction gives distribution free coverage "
            "guarantees for prediction intervals"),
    ("d14", "Sourdough bread fermentation depends on wild yeast starter "
            "hydration and temperature"),
    ("d15", "Ocean tides are driven mainly by the gravitational pull of "
            "the moon"),
    ("d16", "Query latency budgets constrain how many candidates a "
            "reranker can score per request"),
]

DEMO_QUERIES = (
    "how does hybrid search fuse lexical and dense rankings",
    "vitamin d dosage deficiency",
    "why is cross encoder reranking expensive",
)


@dataclass
class DemoResult:
    query: str
    margin: float
    tau: float
    escalated: bool
    bm25_ranking: list[tuple[str, float]]
    final_ranking: list[tuple[str, float]]
    postings_visited: int
    dense_docs_scored: int
    cost_units: int
    always_fuse_cost_units: int


def run_demo(query: str, tau: float = 0.15, alpha: float = 0.5,
             top_k: int = 5) -> DemoResult:
    """Route one query over the built-in corpus and explain the decision."""
    doc_ids = [d for d, _ in DEMO_CORPUS]
    doc_texts = [t for _, t in DEMO_CORPUS]
    bm25 = BM25Index(doc_ids, doc_texts)
    ranked, visited, _, _ = bm25.search(query, top_k=len(doc_ids))
    margin = ((ranked[0][1] - ranked[1][1]) / ranked[0][1]
              if len(ranked) >= 2 and ranked[0][1] > 0 else 0.0)
    escalated = margin < tau
    if escalated:
        lsa = LsaIndex(doc_ids, doc_texts, dim=8, min_df=1, seed=0)
        dense = lsa.search(query, top_k=len(doc_ids))
        final = union_blend_fuse(ranked, dense, alpha=alpha, top_k=top_k)
        dense_scored = len(doc_ids)
    else:
        final = ranked[:top_k]
        dense_scored = 0
    return DemoResult(
        query=query, margin=margin, tau=tau, escalated=escalated,
        bm25_ranking=ranked[:top_k], final_ranking=final,
        postings_visited=visited, dense_docs_scored=dense_scored,
        cost_units=visited + dense_scored,
        always_fuse_cost_units=visited + len(doc_ids))


def format_demo(result: DemoResult) -> str:
    """Human-readable routing explanation for the CLI and notebook."""
    text_by_id = dict(DEMO_CORPUS)
    lines = [
        f"Query: {result.query}",
        f"BM25 top-1 margin (s1-s2)/s1 = {result.margin:.3f} "
        f"vs tau = {result.tau:.3f} -> "
        + ("ESCALATE to dense fusion" if result.escalated
           else "BM25 is confident, no escalation"),
        f"Cost: {result.postings_visited} postings visited"
        + (f" + {result.dense_docs_scored} dense docs scored"
           if result.escalated else "")
        + f" = {result.cost_units} units "
          f"(always-fuse would cost {result.always_fuse_cost_units})",
        "Final ranking:",
    ]
    for rank, (doc_id, score) in enumerate(result.final_ranking, start=1):
        lines.append(f"  {rank}. [{doc_id}] {score:.3f}  "
                     f"{text_by_id[doc_id][:72]}")
    return "\n".join(lines)
