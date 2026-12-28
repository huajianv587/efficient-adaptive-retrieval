# Real-Data Results — BEIR SciFact (actual run of `evaluate_real.py`)

Corpus 5183 docs. Tuning: SciFact train qrels (809 queries). Held-out: SciFact test qrels (300 queries). Dense = TF-IDF + LSA (256 dims), not a neural embedding model. Tuned alpha (blend) = 0.75, tau (BM25 margin) = 0.00 (utility = nDCG@10 - 0.01 * escalation rate, tuning split only).

## Held-out test split (frozen thresholds)

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Escalated | Mean cost units | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25_only | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| dense_lsa_only | 0.4767 | 0.6371 | 0.8893 | 0.3200 | 0.4345 | 0.0% | 5183.0 | 2.39 | 2.18 |
| hybrid_rrf | 0.5770 | 0.7489 | 0.9217 | 0.4267 | 0.5335 | 0.0% | 8089.4 | 11.09 | 50.77 |
| always_fusion_blend_a=0.75 | 0.6693 | 0.7981 | 0.8826 | 0.5367 | 0.6346 | 0.0% | 8089.4 | 11.09 | 50.77 |
| adaptive_margin_tau=0.0002 | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| oracle_routing_upper_bound | 0.6801 | 0.8048 | 0.8826 | 0.5567 | 0.6471 | 9.3% | 3390.1 | 8.85 | 39.33 |

Cost saving (deterministic units = BM25 postings visited + dense docs scored): adaptive vs always-fusion 64.1%, adaptive vs always-dense 43.9%.

## Tuning split (for reference; thresholds selected here)

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Escalated | Mean cost units | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.6698 | 0.7919 | 0.9068 | 0.5637 | 0.6370 | 0.0% | 2778.3 | 8.52 | 21.26 |
| dense | 0.4735 | 0.6416 | 0.8721 | 0.3350 | 0.4297 | 0.0% | 5183.0 | 2.66 | 2.89 |
| rrf | 0.5719 | 0.7445 | 0.9293 | 0.4141 | 0.5247 | 0.0% | 7961.3 | 11.18 | 41.89 |
| fusion | 0.6735 | 0.7964 | 0.9068 | 0.5674 | 0.6409 | 0.0% | 7961.3 | 11.18 | 41.89 |
| adaptive | 0.6698 | 0.7919 | 0.9068 | 0.5637 | 0.6370 | 0.0% | 2778.3 | 8.52 | 21.26 |
| oracle | 0.6811 | 0.8032 | 0.9068 | 0.5723 | 0.6482 | 8.9% | 3239.6 | 8.75 | 21.64 |

## Statistical significance (paired bootstrap, 10,000 resamples, seed 0)

| Comparison (nDCG@10) | Mean diff | 95% CI | p |
|---|---|---|---|
| fusion_minus_bm25 | +0.0027 | [-0.0070, +0.0121] | 0.5768 |
| adaptive_minus_bm25 | +0.0000 | [+0.0000, +0.0000] | 1.0000 |
| adaptive_minus_fusion | -0.0027 | [-0.0121, +0.0070] | 0.5768 |
| dense_minus_bm25 | -0.1899 | [-0.2338, -0.1457] | 0.0000 |
| rrf_minus_bm25 | -0.0896 | [-0.1238, -0.0566] | 0.0000 |
| oracle_minus_bm25 | +0.0135 | [+0.0076, +0.0203] | 0.0000 |

Policy nDCG@10 mean [95% CI]: bm25 0.6666 [0.6209, 0.7125]; dense 0.4767 [0.4306, 0.5227]; rrf 0.5770 [0.5313, 0.6220]; fusion 0.6693 [0.6242, 0.7136]; adaptive 0.6666 [0.6209, 0.7125]; oracle 0.6801 [0.6351, 0.7247].

## Routing-feature ablation (threshold tuned on train, frozen for test)

| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |
|---|---|---|---|---|---|
| margin | 0.0002 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| evidence | 0.2178 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| seen_fraction | 0.3333 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| neg_query_len | -24.0000 | 0.0% | 0.6666 | 0.3% | 2923.7 |
| margin_x_evidence | 0.0001 | 0.0% | 0.6666 | 0.0% | 2906.4 |

Sensitivity to escalation penalty lambda (tuning split): lambda=0.0: tau=0.544, esc=90%, train nDCG@10=0.6735; lambda=0.001: tau=0.544, esc=90%, train nDCG@10=0.6735; lambda=0.002: tau=0.544, esc=90%, train nDCG@10=0.6735; lambda=0.005: tau=0.083, esc=30%, train nDCG@10=0.6716; lambda=0.01: tau=0.000, esc=0%, train nDCG@10=0.6698; lambda=0.02: tau=0.000, esc=0%, train nDCG@10=0.6698.

## Error analysis (held-out test, BM25 failure categories)

| Category | Queries | Rate |
|---|---|---|
| success@1 | 164 | 54.7% |
| relevant_top10_not_top1 | 79 | 26.3% |
| relevant_top100_not_top10 | 24 | 8.0% |
| no_relevant_top100 | 33 | 11.0% |

Blend fusion vs BM25 per query: helps 28, hurts 16, neutral 256 (of 300). Candidate-generation failures (no relevant doc in BM25 top-100) with a relevant doc in dense top-10: 0.

## Abstention (cross-domain OOS: NFCorpus queries vs SciFact corpus)

Seen-term-fraction threshold 0.8182 tuned on SciFact train + NFCorpus dev (balanced accuracy 0.6663). Held-out: in-scope coverage 0.9600 (SciFact test), OOS abstention 0.3622 (NFCorpus test). Median seen-term fraction: in-scope 1.0000, OOS 1.0000.

Wall clock for full run (incl. indexing): 95.3 s. Latency is wall-clock on the run machine and will vary; cost units are deterministic.
