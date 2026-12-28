# Efficient Adaptive Retrieval — Budget-Aware Hybrid Search Prototype

A pure-Python (standard library only) research prototype exploring **resource-constrained efficient and adaptive retrieval**: how much inverted-index work should a query spend, in what order should postings be traversed, when can search safely exit early, and when should the system abstain?

## Honest Limits — Read Before Citing Anything Here

- **Synthetic data only.** The corpus (320 documents across 8 topics) and queries are generated deterministically from hand-written vocabularies with shared ambiguous terms and cross-topic noise. Nothing here is measured on real text or real users.
- **Not reinforcement learning, not generative modelling, no learned policy.** There is no neural network, no reward, no gradient training, and no learned routing model. All adaptive policies are deterministic rules with scalar thresholds `(abstain_evidence, early_exit_confidence)` tuned by grid search on the **dev split only** and frozen before evaluating held-out and multi-seed splits.
- **Out-of-scope (OOS) abstention is still synthetic and easier than real-world OOS.** We separate `oos_unseen` (pure unseen culinary words + optional common filler) from `oos_mixed` (unseen terms combined with real in-corpus common and shared terms so BM25 returns non-empty candidates). `oos_mixed` is harder (max evidence `0.370` on held-out vs. `0.061` for `oos_unseen`), yet still separated from `in_scope` (min evidence `0.525`) because it contains at least one unseen word. Real semantic OOS queries using only in-corpus words in a novel intent would be far harder.
- **Not a production system.** No persistence, no concurrency, no incremental indexing, hashing vectors instead of learned dense embeddings, and topic match (rather than graded human relevance) as the relevance definition.
- **Hashing vectors add no measurable Top-1 accuracy here.** On this synthetic corpus, BM25-only matches or slightly exceeds hybrid retrieval at full budget (`0.974 ± 0.005` vs. `0.971 ± 0.007` across 5 seeds).

## What This Prototype Implements

All components live in [`adaptive_retrieval.py`](adaptive_retrieval.py) using only Python's standard library:

- **Impact-ordered inverted index (with `doc_id` ablation):** Each term's posting list is pre-sorted by descending BM25 contribution (`posting_order="impact"`), avoiding the topic-ID ordering bias exposed by naive `doc_id` traversal under tight posting budgets.
- **Sparse query-vector cosine fusion:** Hashing embeddings are stored per document, while the query dot product iterates only over the query's non-zero hash buckets (mathematically identical to dense dot product, much faster in pure Python).
- **True incremental, resumable two-stage traversal:** Stage 2 resumes directly from Stage 1's `(term_idx, posting_offset)` cursor — zero duplicated posting visits and zero recomputed cosines for already-scored documents.
- **Exact MaxScore/WAND-style upper-bound certificates:** On impact-ordered lists, the retriever bounds the maximum possible score of every other scored document and every unseen document using remaining posting impacts (and worst-case cosine `1.0` for hybrid scoring). An exhaustion guard also prevents Stage 2 from ever running when Stage 1 has already visited all postings.
- **Evidence-based abstention:** Uses `top_raw_bm25 / sum(query_term_idf)` with unseen query terms penalized at maximum corpus IDF.
- **Deterministic cost model:** Compute is metered in reproducible units (`postings_visited + docs_scored`) alongside wall-clock latency.

## Evaluation Protocol

[`evaluate.py`](evaluate.py) enforces a strict dev vs. held-out split (`seed=20261228`):

- **Corpus:** 320 documents, 8 topics (40 docs/topic; intentionally ordered by topic ID so `doc_id` vs. `impact` ablations expose ordering bias).
- **Dev split (tuning only):** 160 in-scope + 20 `oos_unseen` + 20 `oos_mixed` = 200 queries.
- **Held-out split (frozen thresholds):** 240 in-scope + 30 `oos_unseen` + 30 `oos_mixed` = 300 queries.
- **Leakage check:** `dev` and `held_out` have **0** overlapping canonical token sets (enforced by runtime check and unit test).
- **Dev-only tuning objective:** `0.5 * top1_accuracy + 0.5 * oos_overall_abstain - 0.05 * (mean_cost_units / hybrid_full_dev_cost)`, grid-searched over `abstain_evidence ∈ [0.15..0.50]` and `early_exit_confidence ∈ [0.000..0.200]`.
- **Multi-seed robustness:** Frozen `seed=20261228` dev-tuned thresholds evaluated without re-tuning on 5 independent held-out seeds (`20261228, 101, 202, 303, 404`).
- **Metric convention:** Accuracy denominators (`Top-1`, `P@k`, `MRR`) include **all** in-scope queries (abstaining on an answerable query counts against the policy). `Sel-Acc` reports accuracy on answered in-scope queries only, paired with `Cov` (coverage).

## Results (Actual Run, Seed 20261228)

Full machine-readable output: [`results/results.json`](results/results.json). Full Markdown tables: [`results/results.md`](results/results.md). Cost units are deterministic; latency is wall-clock on the run machine and will vary.

### Held-Out Split (Frozen Thresholds — Primary Report)

| Policy | Top-1 | Sel-Acc | Cov | P@k | MRR | OOS-Unseen | OOS-Mixed | OOS-All | Cost | P95-Cost | Esc% | Bound% | Topic-Std | Lat(ms) | Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_full | 0.975 | 0.975 | 1.000 | 0.959 | 0.983 | 0.000 | 0.000 | 0.000 | 290.2 | 453.1 | 0.0% | 0.0% | 0.043 | 0.150 | no |
| hybrid_full | 0.975 | 0.975 | 1.000 | 0.958 | 0.982 | 0.000 | 0.000 | 0.000 | 290.2 | 453.1 | 0.0% | 0.0% | 0.036 | 0.255 | no |
| bm25_budget25_impact | 0.963 | 0.963 | 1.000 | 0.874 | 0.978 | 0.000 | 0.000 | 0.000 | 47.8 | 50.0 | 0.0% | 0.0% | 0.042 | 0.046 | yes |
| hybrid_budget60_docid | 0.917 | 0.917 | 1.000 | 0.920 | 0.951 | 0.000 | 0.000 | 0.000 | 112.9 | 120.0 | 0.0% | 0.0% | 0.053 | 0.122 | no |
| hybrid_budget60_impact | 0.967 | 0.967 | 1.000 | 0.948 | 0.980 | 0.000 | 0.000 | 0.000 | 111.0 | 120.0 | 0.0% | 0.0% | 0.044 | 0.180 | no |
| hybrid_budget150_impact | 0.975 | 0.975 | 1.000 | 0.954 | 0.981 | 0.000 | 0.000 | 0.000 | 230.1 | 300.0 | 0.0% | 0.0% | 0.036 | 0.331 | no |
| adaptive_margin_docid | 0.975 | 0.975 | 1.000 | 0.957 | 0.982 | 1.000 | 1.000 | 1.000 | 235.3 | 372.1 | 76.0% | 0.0% | 0.036 | 0.219 | no |
| adaptive_impact | 0.967 | 0.967 | 1.000 | 0.948 | 0.980 | 1.000 | 1.000 | 1.000 | 111.0 | 120.0 | 0.0% | 0.0% | 0.044 | 0.229 | no |
| adaptive_bound_bm25 | 0.975 | 0.975 | 1.000 | 0.945 | 0.984 | 1.000 | 1.000 | 1.000 | 111.0 | 120.0 | 0.0% | 8.7% | 0.046 | 0.096 | yes |
| adaptive_bound_hybrid | 0.967 | 0.967 | 1.000 | 0.948 | 0.980 | 1.000 | 1.000 | 1.000 | 111.0 | 120.0 | 0.0% | 9.3% | 0.044 | 0.218 | no |
| adaptive_tight25_bm25_margin | 0.975 | 0.975 | 1.000 | 0.899 | 0.983 | 1.000 | 1.000 | 1.000 | 129.7 | 355.3 | 37.3% | 0.0% | 0.043 | 0.090 | no |
| adaptive_tight25_bm25_bound | 0.975 | 0.975 | 1.000 | 0.899 | 0.983 | 1.000 | 1.000 | 1.000 | 128.2 | 355.3 | 35.7% | 2.0% | 0.043 | 0.087 | no |

### Dev Split (Threshold-Tuning Split)

| Policy | Top-1 | Sel-Acc | Cov | P@k | MRR | OOS-Unseen | OOS-Mixed | OOS-All | Cost | P95-Cost | Esc% | Bound% | Topic-Std | Lat(ms) | Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_full | 0.975 | 0.975 | 1.000 | 0.970 | 0.985 | 0.000 | 0.000 | 0.000 | 276.9 | 455.1 | 0.0% | 0.0% | 0.025 | 0.123 | no |
| hybrid_full | 0.963 | 0.963 | 1.000 | 0.968 | 0.979 | 0.000 | 0.000 | 0.000 | 276.9 | 455.1 | 0.0% | 0.0% | 0.042 | 0.232 | no |
| bm25_budget25_impact | 0.919 | 0.919 | 1.000 | 0.884 | 0.955 | 0.000 | 0.000 | 0.000 | 47.5 | 50.0 | 0.0% | 0.0% | 0.120 | 0.053 | yes |
| hybrid_budget60_docid | 0.900 | 0.900 | 1.000 | 0.927 | 0.941 | 0.000 | 0.000 | 0.000 | 111.8 | 120.0 | 0.0% | 0.0% | 0.103 | 0.120 | no |
| hybrid_budget60_impact | 0.963 | 0.963 | 1.000 | 0.956 | 0.977 | 0.000 | 0.000 | 0.000 | 109.9 | 120.0 | 0.0% | 0.0% | 0.054 | 0.165 | no |
| hybrid_budget150_impact | 0.963 | 0.963 | 1.000 | 0.967 | 0.978 | 0.000 | 0.000 | 0.000 | 225.6 | 290.5 | 0.0% | 0.0% | 0.042 | 0.299 | no |
| adaptive_margin_docid | 0.950 | 0.950 | 1.000 | 0.961 | 0.971 | 1.000 | 1.000 | 1.000 | 225.1 | 367.0 | 75.5% | 0.0% | 0.050 | 0.414 | no |
| adaptive_impact | 0.963 | 0.963 | 1.000 | 0.956 | 0.977 | 1.000 | 1.000 | 1.000 | 109.9 | 120.0 | 0.0% | 0.0% | 0.054 | 0.354 | no |
| adaptive_bound_bm25 | 0.969 | 0.969 | 1.000 | 0.956 | 0.980 | 1.000 | 1.000 | 1.000 | 109.9 | 120.0 | 0.0% | 10.0% | 0.043 | 0.096 | yes |
| adaptive_bound_hybrid | 0.963 | 0.963 | 1.000 | 0.956 | 0.977 | 1.000 | 1.000 | 1.000 | 109.9 | 120.0 | 0.0% | 11.0% | 0.054 | 0.177 | no |
| adaptive_tight25_bm25_margin | 0.975 | 0.975 | 1.000 | 0.922 | 0.984 | 1.000 | 1.000 | 1.000 | 144.4 | 358.1 | 44.0% | 0.0% | 0.035 | 0.105 | no |
| adaptive_tight25_bm25_bound | 0.975 | 0.975 | 1.000 | 0.922 | 0.984 | 1.000 | 1.000 | 1.000 | 143.2 | 358.1 | 42.5% | 2.5% | 0.035 | 0.095 | yes |

### Dev-Only Tuned Thresholds

| Policy | abstain_evidence | early_exit_confidence | Dev utility | Dev Top-1 | Dev OOS-All | Dev Cost |
|---|---|---|---|---|---|---|
| adaptive_margin_docid | 0.40 | 0.200 | 0.9344 | 0.950 | 1.000 | 225.1 |
| adaptive_impact | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 109.9 |
| adaptive_bound_bm25 | 0.40 | 0.000 | 0.9646 | 0.969 | 1.000 | 109.9 |
| adaptive_bound_hybrid | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 109.9 |
| adaptive_tight25_bm25_margin | 0.40 | 0.025 | 0.9614 | 0.975 | 1.000 | 144.4 |
| adaptive_tight25_bm25_bound | 0.40 | 0.025 | 0.9616 | 0.975 | 1.000 | 143.2 |

### Multi-Seed Held-Out Robustness (5 Seeds, Frozen Seed-20261228 Thresholds)

| Policy | Top-1 (mean ± std) | OOS-All (mean ± std) | OOS-Mixed (mean ± std) | Cost (mean ± std) | Esc% (mean ± std) | Topic-Std (mean) |
|---|---|---|---|---|---|---|
| bm25_full | 0.974 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 280.6 ± 6.4 | 0.0% ± 0.0% | 0.030 |
| hybrid_full | 0.971 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 280.6 ± 6.4 | 0.0% ± 0.0% | 0.031 |
| bm25_budget25_impact | 0.946 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 | 47.4 ± 0.5 | 0.0% ± 0.0% | 0.055 |
| hybrid_budget60_docid | 0.887 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 | 111.6 ± 1.2 | 0.0% ± 0.0% | 0.090 |
| hybrid_budget60_impact | 0.965 ± 0.013 | 0.000 ± 0.000 | 0.000 ± 0.000 | 110.0 ± 1.1 | 0.0% ± 0.0% | 0.036 |
| adaptive_margin_docid | 0.959 ± 0.012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 226.4 ± 5.4 | 74.6% ± 0.9% | 0.031 |
| adaptive_impact | 0.965 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 110.0 ± 1.1 | 0.0% ± 0.0% | 0.036 |
| adaptive_bound_bm25 | 0.960 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 110.0 ± 1.1 | 0.0% ± 0.0% | 0.041 |
| adaptive_bound_hybrid | 0.965 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 110.0 ± 1.1 | 0.0% ± 0.0% | 0.036 |
| adaptive_tight25_bm25_margin | 0.960 ± 0.017 | 1.000 ± 0.000 | 1.000 ± 0.000 | 131.9 ± 9.8 | 38.7% ± 4.3% | 0.040 |
| adaptive_tight25_bm25_bound | 0.960 ± 0.017 | 1.000 ± 0.000 | 1.000 ± 0.000 | 130.5 ± 9.7 | 37.0% ± 4.2% | 0.040 |

### Key Takeaways (Reading the Tradeoff Honestly)

1. **Impact-ordered postings are the largest win.** Replacing naive `doc_id` order with impact-ordered postings at a 60-posting budget lifts 5-seed held-out Top-1 from `0.887 ± 0.025` to `0.965 ± 0.013`, cuts cross-topic accuracy std by 2.5× (`0.090 → 0.036`), and reduces mean cost by 60.8% relative to full hybrid (`110.0` vs. `280.6`).
2. **Escalation helps under tight budgets and is rationally disabled when Stage 1 saturates.** With `stage1_budget=60` and impact ordering, the dev tuner selects `early_exit_confidence=0.000` (0% escalation), turning `adaptive_bound_bm25` into a single-stage impact-ordered retriever + abstention that matches full BM25 on seed-20261228 held-out (`0.975`) at 61.8% lower cost (`111.0` vs. `290.2`). Under a genuinely tight Stage-1 budget (`25`), the dev tuner selects `early_exit_confidence=0.025` and escalates `35.7%` of held-out queries (`37.0% ± 4.2%` across 5 seeds), raising Top-1 from `0.963` (`0.946 ± 0.011` 5-seed) to `0.975` (`0.960 ± 0.017` 5-seed) at `128.2` cost (`55.8%` cheaper than full).
3. **Upper-bound certificates are exact and modestly trim escalations.** Verified with zero false positives across all tested budgets (`tests/test_adaptive_retrieval.py`), the certificate reduces escalations on `adaptive_tight25_bm25_bound` from `37.3%` to `35.7%` held-out (`38.7% → 37.0%` 5-seed mean) at identical accuracy.
4. **Mixed OOS is harder than unseen OOS, though still synthetic.** At the previous hand-set threshold (`0.35`), `25%` of dev `oos_mixed` queries leak through (`0.750` abstain); dev-only tuning raises `abstain_evidence` to `0.40`, reaching `1.000` across all 5 seeds while remaining well below `in_scope` min evidence (`0.525`).
5. **Hybrid hashing vectors are a wash on this benchmark.** Full BM25 matches or beats full hybrid across 5 seeds (`0.974` vs. `0.971`).

## Run

```bash
python3 evaluate.py          # regenerates results/ and prints all tables
python3 -m pytest tests/ -q  # 33 unit and property tests
```

## Layout

- `adaptive_retrieval.py` — synthetic benchmark generator (with disjoint dev/held-out splits and two OOS difficulty tiers), impact-ordered inverted index, sparse hashing-vector fusion, resumable incremental traversal, exact upper-bound certificates, and confidence-adaptive policy.
- `evaluate.py` — dev-only threshold tuning, separate dev vs. held-out evaluation, Pareto flagging, evidence distribution diagnostics, and 5-seed robustness check.
- `tests/test_adaptive_retrieval.py` — 33 tests (validation, split zero-overlap, `oos_mixed` non-triviality, impact ordering bias fix, sparse-vs-dense cosine equivalence, incremental Stage-2 equivalence, zero-false-positive bound certificates, abstention, exhaustion guard, evaluation helpers).
- `results/` — generated Markdown summary (`results/results.md`) and JSON payload (`results/results.json`).
