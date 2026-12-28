# Reproducibility

Every number in the README comes from a recorded run whose
machine-readable output is committed under `results/`. Data and model
weights are downloaded at run time into the git-ignored `data/`
directory and are never committed.

## Commands

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"     # package, tests, figures
.venv/bin/pip install -e ".[neural-onnx]"     # MiniLM / bge / reranker via ONNX

make test        # offline test suite, no network or model download
make demo        # offline demo on a built-in corpus
make synthetic   # Study 3 -> results/results.*
make beir        # Study 1 (SciFact, LSA) -> results/beir_scifact.*
make neural      # Study 2 (SciFact, MiniLM) -> results/beir_scifact_neural.*
make cross       # Study 4 (SciFact+NFCorpus) -> results/beir_cross_dataset.*
make extended    # Study 5 (+ArguAna, reranking, ablations, Pareto)
                 #   -> results/beir_extended.*
make figures     # render results/figures/*.png from the result JSONs
```

The installed CLI (`adaptive-retrieval {info,demo,synthetic,beir,neural,
cross,extended,figures}`) and the flat scripts (`evaluate.py`,
`evaluate_real.py`, `evaluate_neural.py`, `evaluate_cross_dataset.py`,
`evaluate_extended.py`) are equivalent entry points. Experiment
configuration lives in `config.example.toml`; unknown keys are rejected.

## Protocol invariants

- Hyperparameters (fusion weight, routing thresholds, calibrators,
  rerank depth/threshold) are tuned on each dataset's tuning split and
  frozen before the held-out split is evaluated.
- SciFact: train 809 tuning / test 300 held-out. NFCorpus: dev 324 /
  test 323. ArguAna ships only test qrels (1,406 queries), so Study 5
  uses a deterministic seeded half/half split (703 / 703); those
  held-out numbers are **not** comparable to published ArguAna test
  results.
- Reranker depth/threshold tuning uses a deterministic subsample of at
  most 250 tuning queries per dataset (compute budget, disclosed in
  the result JSON).
- Model revisions are pinned in
  `src/efficient_adaptive_retrieval/config.py`; the recorded JSONs
  include model-file SHA-256 hashes, machine context, and wall clock.
- Embeddings cache under `data/embedding-cache/` and reranker pair
  scores under `data/rerank-cache/`; both validate against the
  requested ids and resume after interruption. Delete them to force
  re-encoding/re-scoring from scratch.

## Determinism

Seeds are fixed (`seed = 0` by default): LSA randomized SVD, bootstrap
resampling (10,000 resamples), calibration folds, the ArguAna split,
and the reranker tuning subsample. Latencies are machine-specific and
reported with machine context; deterministic cost units (BM25 postings
visited + dense documents scored, plus reranked pairs reported
separately) are not.

## Docker

```bash
docker build -t efficient-adaptive-retrieval .
docker run --rm efficient-adaptive-retrieval                # offline tests
docker run --rm -v "$PWD/results:/app/results" \
    efficient-adaptive-retrieval adaptive-retrieval extended
```
