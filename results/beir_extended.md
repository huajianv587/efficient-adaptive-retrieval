# Study 5 — ArguAna, Cross-Encoder Reranking, Ablations, Pareto (actual run)

SciFact train 809 -> test 300; NFCorpus dev 324 -> test 323; ArguAna seeded half/half split of its 1,406 test queries (703 tuning / 703 held-out; NOT the official BEIR test set). Alpha/tau/router tuned on tuning splits and frozen. Reranker depth/threshold tuned on <= 250 tuning queries per dataset (deterministic subsample, compute budget).

## BEIR SciFact x TF-IDF/LSA-256 (5183 docs; tuning train qrels, 809 queries; held-out test qrels, 300 queries)

Tuned alpha_union=0.75, tau=0.0002 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| dense | 0.4767 | 0.6371 | 0.8893 | 0.4345 | 100.0% | 5183.0 |
| rrf | 0.5770 | 0.7489 | 0.9217 | 0.5335 | 100.0% | 8089.4 |
| union | 0.6693 | 0.7981 | 0.8826 | 0.6346 | 100.0% | 8089.4 |
| adaptive | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| calibrated_router_platt | 0.6679 | 0.7866 | 0.8826 | 0.6373 | 5.3% | 3182.8 |
| gain_router_lambda | 0.6685 | 0.7866 | 0.8826 | 0.6379 | 24.3% | 4167.6 |
| oracle | 0.6801 | 0.8048 | 0.8826 | 0.6471 | 9.3% | 3390.1 |

## BEIR SciFact x all-MiniLM-L6-v2 (5183 docs; tuning train qrels, 809 queries; held-out test qrels, 300 queries)

Tuned alpha_union=0.30, tau=0.5438 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| dense | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 100.0% | 5183.0 |
| rrf | 0.6883 | 0.8119 | 0.9577 | 0.6549 | 100.0% | 8089.4 |
| union | 0.7100 | 0.8189 | 0.9383 | 0.6793 | 100.0% | 8089.4 |
| adaptive | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 90.7% | 7605.6 |
| calibrated_router_platt | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 85.7% | 7346.5 |
| gain_router_lambda | 0.7116 | 0.8222 | 0.9450 | 0.6809 | 79.3% | 7018.2 |
| oracle | 0.7309 | 0.8389 | 0.8950 | 0.7004 | 20.7% | 3977.5 |

## BEIR SciFact x bge-small-en-v1.5 (5183 docs; tuning train qrels, 809 queries; held-out test qrels, 300 queries)

Tuned alpha_union=0.05, tau=0.5438 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| dense | 0.7005 | 0.8279 | 0.9500 | 0.6669 | 100.0% | 5183.0 |
| rrf | 0.7039 | 0.8254 | 0.9650 | 0.6708 | 100.0% | 8089.4 |
| union | 0.7251 | 0.8512 | 0.9500 | 0.6920 | 100.0% | 8089.4 |
| adaptive | 0.7272 | 0.8546 | 0.9500 | 0.6937 | 90.7% | 7605.6 |
| calibrated_router_platt | 0.7289 | 0.8512 | 0.9533 | 0.6972 | 72.0% | 6638.1 |
| gain_router_lambda | 0.7293 | 0.8546 | 0.9533 | 0.6964 | 83.0% | 7208.3 |
| oracle | 0.7726 | 0.8779 | 0.9117 | 0.7456 | 25.3% | 4219.4 |

## BEIR NFCorpus x TF-IDF/LSA-256 (3633 docs; tuning dev qrels, 324 queries; held-out test qrels, 323 queries)

Tuned alpha_union=0.65, tau=0.2842 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3091 | 0.1518 | 0.2328 | 0.5141 | 0.0% | 521.4 |
| dense | 0.2865 | 0.1439 | 0.2864 | 0.4479 | 100.0% | 3633.0 |
| rrf | 0.3182 | 0.1646 | 0.2968 | 0.4889 | 100.0% | 4154.4 |
| union | 0.3320 | 0.1699 | 0.2856 | 0.5284 | 100.0% | 4154.4 |
| adaptive | 0.3275 | 0.1661 | 0.2779 | 0.5272 | 90.1% | 3794.5 |
| calibrated_router_platt | 0.3251 | 0.1662 | 0.2817 | 0.5242 | 56.7% | 2579.7 |
| gain_router_lambda | 0.3220 | 0.1630 | 0.2829 | 0.5232 | 51.7% | 2399.8 |
| oracle | 0.3386 | 0.1724 | 0.2666 | 0.5407 | 30.7% | 1634.9 |

## BEIR NFCorpus x all-MiniLM-L6-v2 (3633 docs; tuning dev qrels, 324 queries; held-out test qrels, 323 queries)

Tuned alpha_union=0.15, tau=0.2842 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3091 | 0.1518 | 0.2328 | 0.5141 | 0.0% | 521.4 |
| dense | 0.3173 | 0.1550 | 0.3115 | 0.5077 | 100.0% | 3633.0 |
| rrf | 0.3460 | 0.1715 | 0.3253 | 0.5500 | 100.0% | 4154.4 |
| union | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| adaptive | 0.3392 | 0.1662 | 0.3115 | 0.5419 | 90.1% | 3794.5 |
| calibrated_router_platt | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| gain_router_lambda | 0.3392 | 0.1642 | 0.3106 | 0.5325 | 90.4% | 3805.7 |
| oracle | 0.3755 | 0.1833 | 0.2863 | 0.5824 | 40.2% | 1983.6 |

## BEIR NFCorpus x bge-small-en-v1.5 (3633 docs; tuning dev qrels, 324 queries; held-out test qrels, 323 queries)

Tuned alpha_union=0.05, tau=0.2842 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3091 | 0.1518 | 0.2328 | 0.5141 | 0.0% | 521.4 |
| dense | 0.3461 | 0.1628 | 0.2967 | 0.5364 | 100.0% | 3633.0 |
| rrf | 0.3551 | 0.1699 | 0.3112 | 0.5634 | 100.0% | 4154.4 |
| union | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| adaptive | 0.3549 | 0.1694 | 0.2923 | 0.5597 | 90.1% | 3794.5 |
| calibrated_router_platt | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| gain_router_lambda | 0.3577 | 0.1685 | 0.2957 | 0.5572 | 97.2% | 4053.2 |
| oracle | 0.3866 | 0.1845 | 0.2760 | 0.6062 | 39.6% | 1961.1 |

## BEIR ArguAna x TF-IDF/LSA-256 (8674 docs; tuning test-half-tune qrels, 703 queries; held-out test-half-heldout qrels, 703 queries)

Tuned alpha_union=0.25, tau=0.8384 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3191 | 0.6814 | 0.9275 | 0.2056 | 0.0% | 64798.9 |
| dense | 0.3459 | 0.7397 | 0.9815 | 0.2228 | 100.0% | 8674.0 |
| rrf | 0.3480 | 0.7468 | 0.9772 | 0.2234 | 100.0% | 73472.9 |
| union | 0.3486 | 0.7440 | 0.9815 | 0.2248 | 100.0% | 73472.9 |
| adaptive | 0.3436 | 0.7326 | 0.9659 | 0.2218 | 88.6% | 72485.8 |
| calibrated_router_platt | 0.3486 | 0.7440 | 0.9815 | 0.2248 | 100.0% | 73472.9 |
| gain_router_lambda | 0.3488 | 0.7425 | 0.9787 | 0.2256 | 90.3% | 72633.8 |
| oracle | 0.3873 | 0.8023 | 0.9346 | 0.2560 | 34.1% | 67760.1 |

## BEIR ArguAna x all-MiniLM-L6-v2 (8674 docs; tuning test-half-tune qrels, 703 queries; held-out test-half-heldout qrels, 703 queries)

Tuned alpha_union=0.50, tau=0.8384 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3191 | 0.6814 | 0.9275 | 0.2056 | 0.0% | 64798.9 |
| dense | 0.3633 | 0.7468 | 0.9758 | 0.2418 | 100.0% | 8674.0 |
| rrf | 0.3775 | 0.7781 | 0.9858 | 0.2506 | 100.0% | 73472.9 |
| union | 0.3895 | 0.8037 | 0.9758 | 0.2586 | 100.0% | 73472.9 |
| adaptive | 0.3785 | 0.7824 | 0.9644 | 0.2508 | 88.6% | 72485.8 |
| calibrated_router_platt | 0.3897 | 0.8037 | 0.9758 | 0.2588 | 97.2% | 73226.1 |
| gain_router_lambda | 0.3884 | 0.8009 | 0.9758 | 0.2579 | 96.7% | 73189.1 |
| oracle | 0.4136 | 0.8378 | 0.9360 | 0.2785 | 41.5% | 68401.7 |

## BEIR ArguAna x bge-small-en-v1.5 (8674 docs; tuning test-half-tune qrels, 703 queries; held-out test-half-heldout qrels, 703 queries)

Tuned alpha_union=0.20, tau=0.8384 (lambda=0.01).

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|
| bm25 | 0.3191 | 0.6814 | 0.9275 | 0.2056 | 0.0% | 64798.9 |
| dense | 0.4374 | 0.8492 | 0.9886 | 0.3040 | 100.0% | 8674.0 |
| rrf | 0.4042 | 0.8122 | 0.9915 | 0.2734 | 100.0% | 73472.9 |
| union | 0.4415 | 0.8578 | 0.9886 | 0.3065 | 100.0% | 73472.9 |
| adaptive | 0.4225 | 0.8293 | 0.9687 | 0.2911 | 88.6% | 72485.8 |
| calibrated_router_platt | 0.4415 | 0.8578 | 0.9886 | 0.3065 | 100.0% | 73472.9 |
| gain_router_lambda | 0.4423 | 0.8592 | 0.9886 | 0.3073 | 98.0% | 73300.1 |
| oracle | 0.4640 | 0.8834 | 0.9488 | 0.3268 | 53.2% | 69413.5 |

## Reranking: BEIR SciFact (depth 5, tau_rerank 0.0004, tuned on 250 tuning queries)

| Policy | nDCG@10 | Rerank rate | Pairs/query |
|---|---|---|---|
| union_no_rerank | 0.7251 | 0.0% | 0.0 |
| rerank_always | 0.7008 | 100.0% | 5.0 |
| rerank_adaptive_margin | 0.7251 | 0.0% | 0.0 |
| rerank_oracle | 0.7498 | 9.3% | 0.5 |

Paired bootstrap (nDCG@10): rerank_always_minus_union_no_rerank -0.0242 [-0.0435, -0.0056], p_Holm=0.0324; rerank_adaptive_margin_minus_union_no_rerank +0.0000 [+0.0000, +0.0000], p_Holm=1.0000; rerank_adaptive_margin_minus_rerank_always +0.0242 [+0.0056, +0.0435], p_Holm=0.0324; rerank_oracle_minus_union_no_rerank +0.0248 [+0.0149, +0.0356], p_Holm=0.0000.
Rerank latency (single query, depth 5, 40 queries): mean 302.0 ms, p95 409.6 ms.

## Reranking: BEIR NFCorpus (depth 5, tau_rerank 0.0000, tuned on 250 tuning queries)

| Policy | nDCG@10 | Rerank rate | Pairs/query |
|---|---|---|---|
| union_no_rerank | 0.3596 | 0.0% | 0.0 |
| rerank_always | 0.3597 | 100.0% | 5.0 |
| rerank_adaptive_margin | 0.3582 | 12.4% | 0.6 |
| rerank_oracle | 0.3735 | 19.8% | 1.0 |

Paired bootstrap (nDCG@10): rerank_always_minus_union_no_rerank +0.0001 [-0.0080, +0.0076], p_Holm=1.0000; rerank_adaptive_margin_minus_union_no_rerank -0.0014 [-0.0057, +0.0013], p_Holm=1.0000; rerank_adaptive_margin_minus_rerank_always -0.0015 [-0.0082, +0.0053], p_Holm=1.0000; rerank_oracle_minus_union_no_rerank +0.0139 [+0.0098, +0.0186], p_Holm=0.0000.
Rerank latency (single query, depth 5, 40 queries): mean 262.1 ms, p95 387.5 ms.

## Reranking: BEIR ArguAna (depth 5, tau_rerank 0.6651, tuned on 250 tuning queries)

| Policy | nDCG@10 | Rerank rate | Pairs/query |
|---|---|---|---|
| union_no_rerank | 0.4415 | 0.0% | 0.0 |
| rerank_always | 0.4316 | 100.0% | 5.0 |
| rerank_adaptive_margin | 0.4427 | 13.4% | 0.7 |
| rerank_oracle | 0.4644 | 17.1% | 0.9 |

Paired bootstrap (nDCG@10): rerank_always_minus_union_no_rerank -0.0098 [-0.0169, -0.0029], p_Holm=0.0100; rerank_adaptive_margin_minus_union_no_rerank +0.0012 [-0.0006, +0.0031], p_Holm=0.2040; rerank_adaptive_margin_minus_rerank_always +0.0110 [+0.0044, +0.0178], p_Holm=0.0024; rerank_oracle_minus_union_no_rerank +0.0229 [+0.0189, +0.0272], p_Holm=0.0000.
Rerank latency (single query, depth 5, 40 queries): mean 334.2 ms, p95 487.2 ms.

## Pareto frontier: BEIR SciFact (pair weight 50 units/pair)

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 2906.4 | 0.6666 |
| lsa-256:adaptive | 2906.4 | 0.6666 |
| minilm-l6-v2:bm25 | 2906.4 | 0.6666 |
| bge-small-en-v1.5:bm25 | 2906.4 | 0.6666 |
| lsa-256:calibrated_router_platt | 3182.8 | 0.6679 |
| lsa-256:gain_router_lambda | 4167.6 | 0.6685 |
| bge-small-en-v1.5:dense | 5183.0 | 0.7005 |
| bge-small-en-v1.5:calibrated_router_isotonic | 6603.6 | 0.7289 |
| bge-small-en-v1.5:gain_router_lambda | 7208.3 | 0.7293 |

## Pareto frontier: BEIR NFCorpus (pair weight 50 units/pair)

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 521.4 | 0.3091 |
| minilm-l6-v2:bm25 | 521.4 | 0.3091 |
| bge-small-en-v1.5:bm25 | 521.4 | 0.3091 |
| lsa-256:gain_router_lambda | 2399.8 | 0.3220 |
| lsa-256:calibrated_router_platt | 2579.7 | 0.3251 |
| lsa-256:gain_router_positive | 3277.1 | 0.3302 |
| bge-small-en-v1.5:dense | 3633.0 | 0.3461 |
| bge-small-en-v1.5:adaptive | 3794.5 | 0.3549 |
| bge-small-en-v1.5:gain_router_lambda | 4053.2 | 0.3577 |
| bge-small-en-v1.5:gain_router_positive | 4098.2 | 0.3589 |
| bge-small-en-v1.5:union | 4154.4 | 0.3596 |
| bge-small-en-v1.5:calibrated_router_platt | 4154.4 | 0.3596 |
| bge-small-en-v1.5:calibrated_router_isotonic | 4154.4 | 0.3596 |
| bge-small-en-v1.5:rerank_always | 4404.4 | 0.3597 |

## Pareto frontier: BEIR ArguAna (pair weight 50 units/pair)

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| bge-small-en-v1.5:dense | 8674.0 | 0.4374 |
| bge-small-en-v1.5:calibrated_router_isotonic | 72917.6 | 0.4380 |
| bge-small-en-v1.5:gain_router_lambda | 73300.1 | 0.4423 |
| bge-small-en-v1.5:rerank_adaptive_margin | 73506.3 | 0.4427 |

Machine: Linux-7.0.0-58-generic-x86_64-with-glibc2.39, 4 logical CPUs, Python 3.12.3. Wall clock 6829.6 s (embedding/rerank-score cache hits excluded).
