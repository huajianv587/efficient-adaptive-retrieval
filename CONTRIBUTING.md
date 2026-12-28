# Contributing

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"
.venv/bin/pip install -e ".[neural-onnx]"   # MiniLM/bge/reranker runs (ONNX, no PyTorch)
```

Or use Docker: `docker build -t efficient-adaptive-retrieval .` then
`docker run --rm efficient-adaptive-retrieval` (runs the offline tests).

Or `make install install-neural-onnx`.

## Checks before opening a pull request

```bash
make lint    # ruff
make test    # pytest; no network or model download required
```

## Evaluation protocol (please preserve it)

- Hyperparameters are tuned on the tuning split only (SciFact train qrels,
  NFCorpus dev qrels, ArguAna seeded half split; synthetic dev split) and
  frozen before the held-out split is evaluated. Calibrators and conformal
  quantiles are fitted on out-of-fold tuning predictions, never on
  held-out labels. Transfer settings are applied unchanged across
  datasets. Reranker depth/threshold tuning uses at most 250 tuning
  queries per dataset (disclosed subsample).
- Report negative and non-significant results as measured; do not tune on
  the test split to make a policy look better.
- Numbers in the README must come from a recorded run in `results/`
  (JSON + generated Markdown). Regenerate figures with `make figures`
  rather than editing images by hand.
- Data and model weights are downloaded at run time and never committed
  (`data/` is git-ignored); check upstream dataset licences before reuse.
