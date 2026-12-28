# Cross-Dataset Generalisation — BEIR SciFact + NFCorpus (actual run)

Tune alpha/tau/router on each dataset's tuning split (SciFact train 809, NFCorpus dev 324); evaluate held-out test once (SciFact 300, NFCorpus 323). Transfer applies source-tuned settings unchanged to the other test split.

## BEIR SciFact x TF-IDF/LSA-256 (5183 docs; tuning train qrels, 809 queries; test test qrels, 300 queries)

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

Calibration (held-out): base rate helps 0.093; raw ECE 0.0271 / Brier 0.0833 / AUROC 0.6448; Platt ECE 0.0118 / Brier 0.0828; isotonic ECE 0.0382. Prob. threshold 0.206 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.890, width 0.082; level_80% coverage 0.807, width 0.031.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 -0.1899 [-0.2338, -0.1457], p_Holm=0.0000; union_minus_bm25 +0.0027 [-0.0070, +0.0121], p_Holm=1.0000; adaptive_minus_bm25 +0.0000 [+0.0000, +0.0000], p_Holm=1.0000; oracle_minus_bm25 +0.0135 [+0.0076, +0.0203], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0013 [+0.0001, +0.0032], p_Holm=0.2660; gain_router_lambda_minus_bm25 +0.0019 [-0.0020, +0.0058], p_Holm=1.0000.

## BEIR SciFact x all-MiniLM-L6-v2 (5183 docs; tuning train qrels, 809 queries; test test qrels, 300 queries)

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

Calibration (held-out): base rate helps 0.207; raw ECE 0.0334 / Brier 0.1480 / AUROC 0.7416; Platt ECE 0.0393 / Brier 0.1472; isotonic ECE 0.0335. Prob. threshold 0.053 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.920, width 0.728; level_80% coverage 0.840, width 0.381.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 -0.0215 [-0.0614, +0.0179], p_Holm=1.0000; union_minus_bm25 +0.0434 [+0.0221, +0.0651], p_Holm=0.0000; adaptive_minus_bm25 +0.0455 [+0.0247, +0.0670], p_Holm=0.0000; oracle_minus_bm25 +0.0643 [+0.0474, +0.0825], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0455 [+0.0247, +0.0670], p_Holm=0.0000; gain_router_lambda_minus_bm25 +0.0450 [+0.0244, +0.0663], p_Holm=0.0000.

Latency (single-query, 297 test queries): BM25 mean 6.77 ms (p95 32.26); query encode 32.34 ms (p95 80.53); dense scan 2.42 ms; fusion 0.67 ms; end-to-end always-fuse 53.19 ms (p95 99.25); adaptive 47.83 ms (p95 93.86). Batch-amortised query encoding 17.71 ms/query (batch 128), reported separately.

## BEIR SciFact x bge-small-en-v1.5 (5183 docs; tuning train qrels, 809 queries; test test qrels, 300 queries)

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

Calibration (held-out): base rate helps 0.253; raw ECE 0.0435 / Brier 0.1578 / AUROC 0.7806; Platt ECE 0.0461 / Brier 0.1574; isotonic ECE 0.0425. Prob. threshold 0.128 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.880, width 0.885; level_80% coverage 0.797, width 0.573.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 +0.0339 [-0.0030, +0.0720], p_Holm=0.2960; union_minus_bm25 +0.0584 [+0.0278, +0.0904], p_Holm=0.0024; adaptive_minus_bm25 +0.0605 [+0.0303, +0.0922], p_Holm=0.0024; oracle_minus_bm25 +0.1060 [+0.0823, +0.1314], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0623 [+0.0330, +0.0930], p_Holm=0.0000; gain_router_lambda_minus_bm25 +0.0627 [+0.0332, +0.0937], p_Holm=0.0014.

Latency (single-query, 297 test queries): BM25 mean 8.18 ms (p95 34.47); query encode 93.89 ms (p95 168.93); dense scan 2.93 ms; fusion 0.39 ms; end-to-end always-fuse 96.97 ms (p95 178.99); adaptive 88.92 ms (p95 190.14). Batch-amortised query encoding 47.32 ms/query (batch 128), reported separately.

## BEIR NFCorpus x TF-IDF/LSA-256 (3633 docs; tuning dev qrels, 324 queries; test test qrels, 323 queries)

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

Calibration (held-out): base rate helps 0.307; raw ECE 0.0622 / Brier 0.2114 / AUROC 0.5787; Platt ECE 0.0541 / Brier 0.2081; isotonic ECE 0.0609. Prob. threshold 0.307 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.895, width 0.200; level_80% coverage 0.793, width 0.122.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 -0.0226 [-0.0449, -0.0011], p_Holm=0.0832; union_minus_bm25 +0.0229 [+0.0142, +0.0326], p_Holm=0.0000; adaptive_minus_bm25 +0.0184 [+0.0105, +0.0271], p_Holm=0.0000; oracle_minus_bm25 +0.0295 [+0.0216, +0.0386], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0160 [+0.0096, +0.0233], p_Holm=0.0000; gain_router_lambda_minus_bm25 +0.0129 [+0.0065, +0.0201], p_Holm=0.0010.

## BEIR NFCorpus x all-MiniLM-L6-v2 (3633 docs; tuning dev qrels, 324 queries; test test qrels, 323 queries)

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

Calibration (held-out): base rate helps 0.402; raw ECE 0.0559 / Brier 0.2324 / AUROC 0.6181; Platt ECE 0.0428 / Brier 0.2333; isotonic ECE 0.0492. Prob. threshold 0.223 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.882, width 0.463; level_80% coverage 0.774, width 0.304.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 +0.0082 [-0.0155, +0.0309], p_Holm=0.9788; union_minus_bm25 +0.0352 [+0.0169, +0.0526], p_Holm=0.0016; adaptive_minus_bm25 +0.0301 [+0.0132, +0.0463], p_Holm=0.0036; oracle_minus_bm25 +0.0664 [+0.0537, +0.0798], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0352 [+0.0169, +0.0526], p_Holm=0.0016; gain_router_lambda_minus_bm25 +0.0301 [+0.0126, +0.0470], p_Holm=0.0060.

Latency (single-query, 320 test queries): BM25 mean 2.01 ms (p95 3.81); query encode 14.08 ms (p95 73.07); dense scan 8.44 ms; fusion 0.61 ms; end-to-end always-fuse 24.69 ms (p95 76.61); adaptive 18.16 ms (p95 72.58). Batch-amortised query encoding 7.39 ms/query (batch 128), reported separately.

## BEIR NFCorpus x bge-small-en-v1.5 (3633 docs; tuning dev qrels, 324 queries; test test qrels, 323 queries)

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

Calibration (held-out): base rate helps 0.396; raw ECE 0.0876 / Brier 0.2389 / AUROC 0.6008; Platt ECE 0.0871 / Brier 0.2426; isotonic ECE 0.0903. Prob. threshold 0.403 (tuned on OOF tuning predictions). Conformal gain intervals: level_90% coverage 0.898, width 0.544; level_80% coverage 0.774, width 0.317.

Paired bootstrap vs BM25 (nDCG@10): dense_minus_bm25 +0.0370 [+0.0145, +0.0597], p_Holm=0.0024; union_minus_bm25 +0.0505 [+0.0317, +0.0697], p_Holm=0.0000; adaptive_minus_bm25 +0.0458 [+0.0277, +0.0639], p_Holm=0.0000; oracle_minus_bm25 +0.0775 [+0.0629, +0.0932], p_Holm=0.0000; calibrated_router_platt_minus_bm25 +0.0505 [+0.0317, +0.0697], p_Holm=0.0000; gain_router_lambda_minus_bm25 +0.0486 [+0.0299, +0.0673], p_Holm=0.0000.

Latency (single-query, 320 test queries): BM25 mean 1.68 ms (p95 3.68); query encode 50.65 ms (p95 90.35); dense scan 3.66 ms; fusion 0.61 ms; end-to-end always-fuse 53.64 ms (p95 103.13); adaptive 46.90 ms (p95 101.77). Batch-amortised query encoding 23.50 ms/query (batch 128), reported separately.

## Transfer (source-tuned settings applied unchanged)

| Model | Source -> target | alpha (src/native) | tau (src/native) | Union nDCG@10 | Adaptive nDCG@10 (esc.) | Calibrated router nDCG@10 (esc.) |
|---|---|---|---|---|---|---|
| lsa-256 | scifact -> nfcorpus | 0.75/0.65 | 0.000/0.284 | 0.3266 | 0.3086 (12.4%) | 0.3102 (8.4%) |
| lsa-256 | nfcorpus -> scifact | 0.65/0.75 | 0.284/0.000 | 0.6708 | 0.6680 (65.3%) | 0.6737 (70.3%) |
| minilm-l6-v2 | scifact -> nfcorpus | 0.30/0.15 | 0.544/0.284 | 0.3510 | 0.3496 (98.5%) | 0.3489 (97.5%) |
| minilm-l6-v2 | nfcorpus -> scifact | 0.15/0.30 | 0.284/0.544 | 0.7002 | 0.7023 (65.3%) | 0.7002 (100.0%) |
| bge-small-en-v1.5 | scifact -> nfcorpus | 0.05/0.05 | 0.544/0.284 | 0.3596 | 0.3579 (98.5%) | 0.3564 (93.2%) |
| bge-small-en-v1.5 | nfcorpus -> scifact | 0.05/0.05 | 0.284/0.544 | 0.7251 | 0.7290 (65.3%) | 0.7251 (100.0%) |

Machine: Linux-7.0.0-58-generic-x86_64-with-glibc2.39, 4 logical CPUs, Python 3.12.3, numpy 1.26.4, onnxruntime 1.32.0. Latencies are machine-specific; cost units are not. Full run wall clock 551.5 s (embedding cache hits excluded from re-encoding).
