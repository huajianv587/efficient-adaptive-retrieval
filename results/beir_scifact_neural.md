# Neural Dense Baseline — BEIR SciFact (actual run)

Dense = sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fdf4 via the onnx backend, 384 dims, exact cosine. Tuned on SciFact train (809 queries): alpha_blend=0.30, alpha_union=0.30, tau=0.5438 (lambda=0.01). Held-out test: 300 queries, frozen settings.

## Held-out test split (frozen thresholds)

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|---|
| bm25_only | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 |
| dense_minilm_only | 0.6451 | 0.7833 | 0.9250 | 0.5033 | 0.6047 | 100.0% | 5183.0 |
| hybrid_rrf | 0.6883 | 0.8119 | 0.9577 | 0.5600 | 0.6549 | 100.0% | 8089.4 |
| blend_bm25_candidates_a=0.30 | 0.7081 | 0.8122 | 0.8826 | 0.5933 | 0.6787 | 100.0% | 8089.4 |
| union_blend_a=0.30 | 0.7100 | 0.8189 | 0.9383 | 0.5933 | 0.6793 | 100.0% | 8089.4 |
| adaptive_margin_tau=0.5438 | 0.7121 | 0.8222 | 0.9417 | 0.5933 | 0.6810 | 90.7% | 7605.6 |
| oracle_routing_upper_bound | 0.7309 | 0.8389 | 0.8950 | 0.6133 | 0.7004 | 20.7% | 3977.5 |

## Tuning split (thresholds selected here)

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|---|
| bm25 | 0.6698 | 0.7919 | 0.9068 | 0.5637 | 0.6370 | 0.0% | 2778.3 |
| dense | 0.6602 | 0.7856 | 0.9324 | 0.5253 | 0.6261 | 100.0% | 5183.0 |
| rrf | 0.6948 | 0.8199 | 0.9541 | 0.5637 | 0.6595 | 100.0% | 7961.3 |
| blend | 0.7185 | 0.8327 | 0.9068 | 0.6020 | 0.6881 | 100.0% | 7961.3 |
| union | 0.7202 | 0.8377 | 0.9510 | 0.6020 | 0.6889 | 100.0% | 7961.3 |
| adaptive | 0.7202 | 0.8377 | 0.9510 | 0.6020 | 0.6889 | 90.0% | 7442.4 |
| oracle | 0.7452 | 0.8577 | 0.9157 | 0.6366 | 0.7152 | 24.0% | 4021.2 |

## Cross-validation within the tuning split (5 folds, hyperparameters re-tuned per fold)

| Policy | Held-fold nDCG@10 mean ± sd |
|---|---|
| bm25 | 0.6698 ± 0.0379 |
| dense | 0.6602 ± 0.0193 |
| union | 0.7192 ± 0.0328 |
| adaptive | 0.7180 ± 0.0327 |
| oracle | 0.7454 ± 0.0306 |
| tuned alpha_union | 0.29 ± 0.02 |
| tuned tau | 0.4525 ± 0.0880 |
| adaptive escalation rate | 80.9% ± 10.1% |

## Statistical significance (paired bootstrap over test queries, 10,000 resamples, seed 0)

| Comparison (nDCG@10) | Mean diff | 95% CI | p | p (Holm) | Cohen's d |
|---|---|---|---|---|---|
| dense_minus_bm25 | -0.0215 | [-0.0614, +0.0179] | 0.2844 | 0.5688 | -0.062 |
| union_minus_bm25 | +0.0434 | [+0.0221, +0.0651] | 0.0000 | 0.0000 | +0.227 |
| blend_minus_bm25 | +0.0414 | [+0.0201, +0.0631] | 0.0000 | 0.0000 | +0.218 |
| rrf_minus_bm25 | +0.0217 | [-0.0013, +0.0451] | 0.0634 | 0.1902 | +0.107 |
| adaptive_minus_bm25 | +0.0455 | [+0.0247, +0.0670] | 0.0000 | 0.0000 | +0.243 |
| adaptive_minus_union | +0.0021 | [+0.0000, +0.0063] | 0.7442 | 0.7442 | +0.058 |
| oracle_minus_bm25 | +0.0643 | [+0.0474, +0.0825] | 0.0000 | 0.0000 | +0.409 |
| union_minus_dense | +0.0649 | [+0.0340, +0.0958] | 0.0000 | 0.0000 | +0.238 |

Policy nDCG@10 mean [95% CI]: bm25 0.6666 [0.6209, 0.7125]; dense 0.6451 [0.5992, 0.6903]; rrf 0.6883 [0.6444, 0.7314]; blend 0.7081 [0.6641, 0.7512]; union 0.7100 [0.6662, 0.7530]; adaptive 0.7121 [0.6684, 0.7551]; oracle 0.7309 [0.6878, 0.7733].

## Error analysis (held-out test)

| Category | BM25 | Dense (MiniLM) |
|---|---|---|
| success@1 | 164 (54.7%) | 151 (50.3%) |
| relevant_top10_not_top1 | 79 (26.3%) | 87 (29.0%) |
| relevant_top100_not_top10 | 24 (8.0%) | 40 (13.3%) |
| no_relevant_top100 | 33 (11.0%) | 22 (7.3%) |

Union fusion vs BM25 per query: helps 62, hurts 23, neutral 215 (of 300). BM25 candidate failures with a relevant doc in dense top-10: 15.

## Routing-feature ablation (tuned on train, frozen for test)

| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |
|---|---|---|---|---|---|
| margin | 0.5438 | 90.0% | 0.7121 | 90.7% | 7605.6 |
| evidence | 1.1116 | 80.0% | 0.7081 | 80.0% | 7052.8 |
| seen_fraction | 1.0000 | 100.0% | 0.7100 | 100.0% | 8089.4 |
| neg_query_len | -6.0000 | 92.3% | 0.7090 | 90.0% | 7571.1 |
| margin_x_evidence | 0.3034 | 70.0% | 0.7119 | 70.0% | 6534.5 |

Sensitivity to lambda (tuning split): lambda=0.0: tau=0.544, esc=90%, train nDCG@10=0.7202; lambda=0.001: tau=0.544, esc=90%, train nDCG@10=0.7202; lambda=0.002: tau=0.544, esc=90%, train nDCG@10=0.7202; lambda=0.005: tau=0.544, esc=90%, train nDCG@10=0.7202; lambda=0.01: tau=0.544, esc=90%, train nDCG@10=0.7202; lambda=0.02: tau=0.343, esc=70%, train nDCG@10=0.7180; lambda=0.05: tau=0.243, esc=60%, train nDCG@10=0.7157.

Timing (test split, this machine): BM25 mean 13.25 ms (p95 65.15 ms); query encoding 20.94 ms/query and dense scan 2.27 ms/query, both batch-amortised; corpus encoding 880.2 s total. Full run wall clock 1028.4 s. Cost units are deterministic; latencies vary by machine.
