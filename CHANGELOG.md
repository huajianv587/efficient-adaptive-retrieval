# Changelog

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
