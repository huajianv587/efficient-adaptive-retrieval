# Evaluation Results (Synthetic Corpus, Dev vs. Held-Out)

**Seed:** `20261228` · **Corpus:** 320 docs, 8 topics · **Dev:** 160 in-scope + 20 OOS-unseen + 20 OOS-mixed · **Held-out:** 240 in-scope + 30 OOS-unseen + 30 OOS-mixed · **Query overlap (dev vs. held-out):** 0.

Thresholds were tuned **strictly on dev** and frozen before evaluating held-out and the 5-seed robustness check. Accuracy denominators are ALL in-scope queries (abstaining on an answerable query counts against the policy). Cost units = postings visited + documents scored (deterministic). Latency is wall-clock on the run machine.

## Dev Split (Threshold-Tuning Split)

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

## Held-Out Split (Frozen Thresholds — Primary Report)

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

## Dev-Only Tuned Thresholds

Objective: `0.5 * top1_accuracy + 0.5 * oos_overall_abstain - 0.05 * (mean_cost_units / hybrid_full_dev_cost)`

| Policy | abstain_evidence | early_exit_confidence | Dev utility | Dev Top-1 | Dev OOS-All | Dev OOS-Mixed | Dev Cost |
|---|---|---|---|---|---|---|---|
| adaptive_margin_docid | 0.40 | 0.200 | 0.9344 | 0.950 | 1.000 | 1.000 | 225.1 |
| adaptive_impact | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 1.000 | 109.9 |
| adaptive_bound_bm25 | 0.40 | 0.000 | 0.9646 | 0.969 | 1.000 | 1.000 | 109.9 |
| adaptive_bound_hybrid | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 1.000 | 109.9 |
| adaptive_tight25_bm25_margin | 0.40 | 0.025 | 0.9614 | 0.975 | 1.000 | 1.000 | 144.4 |
| adaptive_tight25_bm25_bound | 0.40 | 0.025 | 0.9616 | 0.975 | 1.000 | 1.000 | 143.2 |

## Stage-1 Evidence Distribution (alpha=0.7, budget=60, impact)

| Split | Category | Count | Min | P05 | Median | P95 | Max |
|---|---|---|---|---|---|---|---|
| dev | in_scope | 160 | 0.520 | 0.764 | 1.212 | 2.011 | 2.277 |
| dev | oos_unseen | 20 | 0.000 | 0.000 | 0.020 | 0.054 | 0.056 |
| dev | oos_mixed | 20 | 0.194 | 0.195 | 0.334 | 0.354 | 0.362 |
| held_out | in_scope | 240 | 0.525 | 0.701 | 1.098 | 1.963 | 2.281 |
| held_out | oos_unseen | 30 | 0.000 | 0.000 | 0.038 | 0.060 | 0.061 |
| held_out | oos_mixed | 30 | 0.188 | 0.194 | 0.209 | 0.363 | 0.370 |

## Multi-Seed Held-Out Robustness (5 Seeds, Frozen Seed-20261228 Thresholds)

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
