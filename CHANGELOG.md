# Changelog

## 1.2.0 — 2026-12-28

- Study 5 (`evaluate_extended.py`, `adaptive-retrieval extended`,
  `results/beir_extended.*`): third BEIR dataset ArguAna (8,674 docs;
  seeded half/half split of its 1,406 test queries, 703 tuning / 703
  held-out, disclosed as not the official BEIR test set) alongside
  SciFact and NFCorpus for all three dense stages, with transfer
  between all three datasets.
- Cross-encoder reranking stage: `cross-encoder/ms-marco-MiniLM-L6-v2`
  (Apache-2.0, pinned revision, ONNX backend, 192-token pair budget)
  reranking union-fusion candidates; always-rerank, adaptive
  margin-routed rerank, and oracle bound per dataset. Depth/threshold
  tuned on a deterministic subsample of at most 250 tuning queries per
  dataset. Pair scores cached under `data/rerank-cache/` (git-ignored,
  resumable in chunks).
- Ablations: union candidate depth, fusion-weight sensitivity,
  escalation-penalty (lambda) sweep, BM25 (k1, b) grid, rerank depth,
  rerank candidate source. Latency/cost Pareto frontier per dataset
  with reranked-pair cost sensitivity. Reranker per-query error
  analysis (win/loss/tie, top-10/top-1 categories, examples).
- Offline demo (`adaptive-retrieval demo`, built-in corpus, no
  downloads), example notebook (`examples/demo.ipynb`),
  `docs/reproducibility.md`, three new figures (three-dataset nDCG,
  rerank depth, Pareto frontier).
- Test suite expanded to 121 tests (reranking mechanics, Pareto
  dominance, ArguAna split, score cache, demo), still fully offline.

## 1.1.0 — 2026-12-28

- Cross-dataset generalisation (Study 4): BEIR NFCorpus (3,633 docs; dev
  324 tuning queries, test 323 held-out) alongside SciFact, for three dense
  stages (TF-IDF/LSA-256, all-MiniLM-L6-v2, and the stronger
  BAAI/bge-small-en-v1.5, MIT, CLS pooling with query instruction prefix,
  pinned revision, ONNX backend). Union-candidate blend fusion throughout.
  Transfer evaluation applies each dataset's tuned alpha/tau and calibrated
  router unchanged to the other dataset's test split
  (`evaluate_cross_dataset.py`, `adaptive-retrieval cross`,
  `results/beir_cross_dataset.*`).
- Calibration/uncertainty for routing: logistic router predicting
  P(fusion helps) from pre-dense features, Platt/isotonic calibration fitted
  on out-of-fold tuning predictions, ECE/MCE/Brier/log-loss/AUROC/AP and
  reliability bins on the held-out split; ridge gain regressor with
  expected-utility routing and split-conformal gain intervals with measured
  held-out coverage (`src/efficient_adaptive_retrieval/calibration.py`).
- Latency profiling: single-query (batch=1) per-stage and end-to-end
  latencies (mean/p50/p90/p95/p99) with machine context, batch-amortised
  encoding reported separately, index build time and memory
  (`src/efficient_adaptive_retrieval/profiling.py`).
- Generalised ONNX encoder (mean/CLS pooling, query/document instruction
  prefixes; `OnnxMiniLMEncoder` kept as a backwards-compatible alias),
  embedding cache under `data/embedding-cache/` (git-ignored).
- Dockerfile + .dockerignore (default CMD runs the offline test suite);
  three new figures (cross-dataset nDCG, calibration
  reliability, latency profile) generated from the result JSON.
- Test suite expanded to 111 tests (calibration, profiling, cross-dataset
  mechanics, config presets, CLS pooling), still fully offline.

## 0.3.0 — 2026-12-28

- Installable package (`pyproject.toml`, `src/efficient_adaptive_retrieval/`)
  with a typed configuration module, structured logging, and an
  `adaptive-retrieval` CLI (`info`, `synthetic`, `beir`, `neural`, `figures`).
  The original flat modules and scripts remain importable/runnable.
- Neural dense baseline: `sentence-transformers/all-MiniLM-L6-v2`
  (pinned revision) with two backends — sentence-transformers, or the ONNX
  export from the same model repository with mean pooling implemented here —
  evaluated on BEIR SciFact under the same tune-on-train / test-once
  protocol, including union-candidate blend fusion, adaptive routing and an
  oracle bound (`evaluate_neural.py`, `results/beir_scifact_neural.*`).
- Statistics: 5-fold cross-validation inside the tuning split, Holm-adjusted
  p-values and paired Cohen's d alongside the paired bootstrap.
- Figures generated from the result JSONs (`results/figures/`), Makefile,
  CI matrix (Python 3.10–3.12) with lint, and an expanded test suite.

## 0.2.0 — 2026-12-28

- Real-data BEIR SciFact benchmark: BM25 vs TF-IDF/LSA dense, blend/RRF
  fusion, adaptive and oracle routing, paired bootstrap, routing-feature
  ablation, error analysis, cross-domain (NFCorpus) abstention.

## 0.1.0 — 2026-12-28

- Initial public release: synthetic adaptive-retrieval prototype with
  impact-ordered postings, resumable two-stage traversal, exact upper-bound
  certificates, evidence-based abstention, tests and documented limits.
