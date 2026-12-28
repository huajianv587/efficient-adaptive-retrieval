# Efficient Adaptive Retrieval — Budget-Aware Hybrid Search

**English** | [中文版（完整翻译）](#中文版完整翻译)

When is it worth paying for a dense retrieval stage on top of BM25, and can a
cheap per-query confidence signal decide that adaptively? This repository
studies that question on **real-data benchmarks (BEIR SciFact, NFCorpus
and ArguAna)** with three dense stages of very different strength —
TF-IDF/LSA, `sentence-transformers/all-MiniLM-L6-v2` and
`BAAI/bge-small-en-v1.5` — plus a cross-encoder reranking stage and a
controlled **synthetic prototype** with exact cost certificates.
Hyperparameters are tuned on each dataset's tuning split (SciFact train
809 queries; NFCorpus dev 324; ArguAna seeded half split 703) and frozen
before the held-out qrels (300 / 323 / 703 queries) are evaluated; every
number below comes from a recorded run in [`results/`](results/).
Version 1.1.0 adds the second dataset, the stronger bge model,
calibration/uncertainty-aware routing, cross-dataset transfer,
single-query latency profiling, and a Dockerfile. Version 1.2.0 adds
the third dataset (ArguAna), cross-encoder reranking with adaptive
rerank routing, ablations, latency/cost Pareto analysis, an offline
demo CLI and notebook, and reproducibility docs.

The answer depends on dense-stage quality, and both regimes are measured
here. With the weak LSA stage, always-on blend fusion gains only +0.0027
nDCG@10 over BM25 (not significant, paired bootstrap p = 0.58), so a
cost-aware router tuned at the stated penalty rationally disables escalation.
With MiniLM, union-candidate blend fusion gains **+0.0434 nDCG@10**
(0.7100 vs 0.6666, 95% CI [+0.0221, +0.0651], Holm-adjusted p < 0.001), the
tuned router escalates 90.7% of test queries and reaches 0.7121 — a
difference from always-on fusion that is *not* significant (p = 0.74) — and
an oracle router bounds per-query routing at 0.7309 while escalating only
20.7% of queries. The gap between the tuned router and the oracle is the
open problem this benchmark exposes: a single BM25-confidence threshold
captures almost none of the available routing headroom once fusion is
genuinely better than BM25. Study 4 (1.1.0) replicates the pattern on
NFCorpus and with bge-small (SciFact union fusion 0.7251, calibrated
router 0.7289 at 72.0% escalation, oracle 0.7726 at 25.3%; NFCorpus union
0.3596 vs BM25 0.3091): a calibrated learned router captures a little of
the headroom on SciFact, none reliably on NFCorpus, and tuned routing
settings do not transfer reliably across datasets. Study 5 (1.2.0)
extends this to ArguAna (bge union fusion 0.4415 vs BM25 0.3191 on the
held-out half) and adds a cross-encoder reranking stage — which, as
measured here, does *not* help: always reranking the union top-5 with
`ms-marco-MiniLM-L6-v2` significantly hurts SciFact (0.7008 vs 0.7251,
Holm-adjusted p = 0.032) and ArguAna (0.4316 vs 0.4415, p = 0.010) and
is neutral on NFCorpus, while the tuned adaptive rerank router mostly
learns not to rerank. The oracle rerank bound (0.7498 / 0.3735 /
0.4644) shows headroom exists, but the margin signal does not capture
it.

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Headline Results (BEIR SciFact test, 300 queries, frozen thresholds)](#headline-results-beir-scifact-test-300-queries-frozen-thresholds)
- [Real-Data Benchmark: BEIR SciFact](#real-data-benchmark-beir-scifact) — weak LSA dense stage
- [Neural Dense Baseline: all-MiniLM-L6-v2 on BEIR SciFact](#neural-dense-baseline-all-minilm-l6-v2-on-beir-scifact) — strong neural dense stage
- [Cross-Dataset Generalisation, Calibrated Routing and Latency (1.1.0)](#cross-dataset-generalisation-calibrated-routing-and-latency-110) — NFCorpus, bge-small-en-v1.5, calibration/uncertainty, transfer, profiling, Docker
- [Third Dataset, Cross-Encoder Reranking, Ablations and Pareto (1.2.0)](#third-dataset-cross-encoder-reranking-ablations-and-pareto-120) — ArguAna, ms-marco-MiniLM-L6-v2 reranker, adaptive rerank routing, ablations, Pareto frontier, demo
- [Synthetic Prototype (Secondary)](#synthetic-prototype-secondary)
  - [What This Prototype Implements](#what-this-prototype-implements)
  - [Evaluation Protocol](#evaluation-protocol)
  - [Results (Actual Run, Seed 20261228)](#results-actual-run-seed-20261228)
- [Project Files, Contributing and Licence](#project-files-contributing-and-licence)
- [中文版（完整翻译）](#中文版完整翻译)

## Overview

Hybrid search systems commonly run a cheap lexical retriever (BM25) and a
more expensive dense retriever for every query, then fuse the two rankings.
That is simple, but it pays the dense-stage cost even on queries where BM25
is already confident and correct. The alternative — running the dense stage
only when it is likely to help — is *adaptive routing*: decide per query,
from a cheap confidence signal, whether to escalate from BM25-only ranking
to hybrid fusion. Whether that trade is worth making depends on three
quantities that are often assumed rather than measured: how much fusion
actually gains over BM25, how much of that gain a simple routing signal can
capture, and what the dense stage costs relative to the gain.

This repository measures those quantities directly, under a strict
tune-on-train / test-once protocol, in five complementary studies:

| Study | Data | Dense stage | What it isolates |
|---|---|---|---|
| 1. Real-data benchmark | BEIR SciFact (5,183 abstracts; 809 tuning / 300 test queries) | TF-IDF/LSA-256 (weak, numpy only) | Routing economics when fusion barely helps: the tuned router rationally switches escalation off |
| 2. Neural dense baseline | BEIR SciFact, identical protocol | `all-MiniLM-L6-v2` (384-dim, exact cosine) | Routing economics when fusion genuinely helps: the tuned router escalates almost everything, and the oracle shows the headroom a better router could capture |
| 3. Synthetic prototype | Generated corpus (320 documents, 8 topics) | Hashing vectors (standard library only) | Exact, verifiable mechanics: impact-ordered postings, resumable two-stage traversal, MaxScore/WAND-style upper-bound certificates, evidence-based abstention |
| 4. Cross-dataset generalisation (1.1.0) | BEIR SciFact + NFCorpus (3,633 docs; dev 324 tuning / test 323 held-out) | LSA-256, MiniLM-L6-v2, bge-small-en-v1.5 | Whether conclusions travel: stronger dense model, calibrated/uncertainty-aware routing, cross-dataset transfer of tuned settings, single-query latency profiling |
| 5. Third dataset + reranking (1.2.0) | BEIR SciFact + NFCorpus + ArguAna (8,674 docs; seeded 703 tuning / 703 held-out half split) | LSA-256, MiniLM-L6-v2, bge-small-en-v1.5, plus `ms-marco-MiniLM-L6-v2` cross-encoder reranker | A third domain, a third (reranking) stage with its own adaptive routing, ablations, and latency/cost Pareto frontiers |

Design principles applied throughout:

- **No test-set tuning.** Blend weights, routing thresholds and abstention
  thresholds are selected on the tuning split only and frozen before the
  held-out split is evaluated once. Design choices made on the tuning split
  are disclosed as such.
- **Cost is measured, not asserted.** Every policy reports deterministic
  cost units (BM25 postings visited + dense documents scored) alongside
  quality metrics and latency, so quality/cost trade-offs are read off the
  same table. The escalation penalty `lambda` is an explicit, stated
  preference, and sensitivity to it is reported.
- **Uncertainty is reported.** Paired bootstrap confidence intervals
  (10,000 resamples) accompany the headline comparisons, with Holm-adjusted
  p-values and paired effect sizes in the neural study, plus 5-fold
  cross-validation of the tuned hyperparameters inside the tuning split.
- **Negative and non-significant results are reported as measured**,
  including where the adaptive policy degenerates to never-escalate or
  almost-always-escalate, and where abstention separation is weak.
- **Everything reproduces from recorded runs.** Machine-readable results
  live in [`results/`](results/) as JSON with generated Markdown tables;
  figures are rendered from those JSON files. Data and model weights are
  downloaded at run time into the git-ignored `data/` directory and are
  never committed.

Key findings, stated compactly (full tables and caveats below):

1. With the weak LSA stage, blend fusion gains +0.0027 nDCG@10 over BM25
   (not significant, p = 0.58); at `lambda = 0.01` no single-feature routing
   threshold pays for itself on the tuning split, so the tuned router never
   escalates and matches BM25 quality at 64.1% lower cost units than
   always-on fusion. The oracle ceiling in this regime is small (+0.0135
   nDCG@10 at 9.3% escalation).
2. With MiniLM, union-candidate blend fusion gains +0.0434 nDCG@10 over BM25
   (0.7100 vs 0.6666, Holm-adjusted p < 0.001), even though MiniLM alone
   does not beat BM25 (0.6451 vs 0.6666, p = 0.28) — the two rankers make
   different errors, which is exactly where fusion helps.
3. In the MiniLM regime the tuned single-threshold router escalates 90.7% of
   test queries and is statistically indistinguishable from always-on
   fusion (0.7121 vs 0.7100, p = 0.74), saving only 6.0% of cost units,
   while an oracle router reaches 0.7309 escalating only 20.7% of queries.
   The routing signal, not the fusion, is the bottleneck.
4. Cross-domain abstention by vocabulary presence is weak on real data
   (in-scope coverage 0.9600, out-of-scope abstention 0.3622), much weaker
   than on the synthetic out-of-scope queries — reported as measured, with
   no stronger claim.
5. Cross-dataset (1.1.0): bge-small dense-only beats BM25 on both datasets
   (SciFact 0.7005, NFCorpus 0.3461 vs BM25 0.6666 / 0.3091) and tuned
   fusion weight shifts to 95% dense; margin routing still escalates
   ~90% of queries with neural stages on both datasets. The calibrated
   router (Platt, out-of-fold fitted) reaches 0.7289 on SciFact × bge at
   72.0% escalation (not significant vs always-on) but degenerates to
   100% escalation on NFCorpus neural stages; held-out ECE is
   0.012–0.087 and conformal 90% gain intervals cover 0.88–0.92 at
   widths up to 0.89 nDCG. Query encoding dominates single-query latency
   (SciFact mean 32 ms MiniLM / 94 ms bge vs BM25 ~7–8 ms, dense scan
   ~2–3 ms, this contended machine).
6. Third dataset and reranking (1.2.0): on ArguAna's held-out half,
   bge dense-only (0.4374) and union fusion (0.4415) far exceed BM25
   (0.3191), margin routing *hurts* (0.4225 at 88.6% escalation — the
   non-escalated queries are exactly where BM25 is worst), and
   transferred margin thresholds fail badly in both directions.
   Cross-encoder reranking of the union top-5 does not help on any
   dataset as configured here (significantly negative on SciFact and
   ArguAna, neutral on NFCorpus); the tuned rerank router escalates
   0.0% / 12.4% / 13.4% of queries and matches union fusion. On the
   cost/quality Pareto frontier, reranking appears only on NFCorpus
   (by +0.0001 nDCG@10).
7. In the synthetic prototype, impact-ordered postings are the largest win
   (5-seed held-out Top-1 0.965 ± 0.013 vs 0.887 ± 0.025 for `doc_id` order
   at a 60-posting budget), and exact upper-bound certificates trim
   escalations at identical accuracy with zero false positives in tests.

## Architecture

The system has one online path — BM25 first, escalate to dense fusion only
when a confidence signal says so, and (Study 5) escalate further to
cross-encoder reranking only when the margin signal says so — and one
offline path that tunes the fusion weight and routing thresholds on the
tuning split, freezes them, and evaluates the held-out split once. The synthetic prototype shares the same
two-stage shape, with posting budgets and exact upper-bound certificates in
place of the dense scan.

```mermaid
flowchart TD
    subgraph offline["Offline: tuning and evaluation (no test-set tuning)"]
        TUNE["Tuning split<br/>SciFact train 809 / NFCorpus dev 324 /<br/>ArguAna half 703 queries (synthetic: dev split)"]
        TUNE -->|"grid-search alpha and tau<br/>maximise nDCG@10 - lambda x escalation rate"| PARAMS["Frozen parameters<br/>alpha, tau, abstention threshold<br/>calibrated router (Platt/isotonic, OOF-fitted)<br/>rerank depth + tau_rerank (Study 5)"]
        PARAMS --> EVAL["Held-out evaluation, once<br/>SciFact test 300 / NFCorpus test 323 /<br/>ArguAna held-out half 703 queries<br/>+ transfer: source settings on other datasets"]
        EVAL --> OUT["results/*.json + generated *.md<br/>figures rendered from JSON"]
    end

    subgraph online["Online: per-query adaptive retrieval"]
        Q["Query"] --> BM25["Stage 1: BM25<br/>inverted index, k1=1.2, b=0.75<br/>cost = postings visited"]
        BM25 --> CONF{"Routing decision<br/>margin (s1-s2)/s1 vs tau, or calibrated<br/>P(fusion helps) vs tuned threshold"}
        CONF -->|"margin at least tau:<br/>BM25 is confident"| R1["Return BM25 ranking"]
        CONF -->|"margin below tau: escalate"| DENSE["Stage 2: dense scan, exact cosine<br/>LSA-256, MiniLM-L6-v2 or bge-small (384-dim)<br/>cost = documents scored"]
        DENSE --> FUSE["Fusion<br/>score blend (alpha) or RRF (k=60)<br/>BM25-candidate or union-candidate"]
        FUSE --> RCONF{"Rerank routing (Study 5)<br/>BM25 margin vs tau_rerank"}
        RCONF -->|"confident"| R2["Return fused ranking"]
        RCONF -->|"uncertain: escalate"| RERANK["Stage 3: cross-encoder rerank<br/>ms-marco-MiniLM-L6-v2, top-depth pairs<br/>cost = pairs scored + measured latency"]
        RERANK --> R3["Return reranked ranking"]
        BM25 -.->|"seen-term fraction<br/>below threshold"| ABSTAIN["Abstain<br/>(out-of-scope)"]
    end

    PARAMS -.->|"alpha, tau"| CONF
    PARAMS -.->|"alpha"| FUSE
    PARAMS -.->|"depth, tau_rerank"| RCONF
```

Components and where they live:

| Component | Location | Role |
|---|---|---|
| BM25 index, TF-IDF/LSA index, blend/RRF fusion, routing, oracle, bootstrap, error analysis, abstention | [`beir_real.py`](beir_real.py) | Real-data benchmark core (pinned numpy only) |
| MiniLM/bge encoders (ONNX or sentence-transformers, mean/CLS pooling, instruction prefixes), exact dense index, union fusion | [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py) | Neural dense stage |
| Neural evaluation protocol (tuning, CV, significance, reporting) | [`src/efficient_adaptive_retrieval/neural_eval.py`](src/efficient_adaptive_retrieval/neural_eval.py) | Study 2 runner |
| Cross-dataset runner, transfer, embedding cache | [`src/efficient_adaptive_retrieval/cross_dataset.py`](src/efficient_adaptive_retrieval/cross_dataset.py) | Study 4 runner (SciFact + NFCorpus); ArguAna split for Study 5 |
| Cross-encoder reranker (ONNX pair scoring) | [`src/efficient_adaptive_retrieval/reranker.py`](src/efficient_adaptive_retrieval/reranker.py) | Stage-3 reranking (Study 5) |
| ArguAna combos, rerank study, ablations, Pareto, reranker error analysis | [`src/efficient_adaptive_retrieval/extended.py`](src/efficient_adaptive_retrieval/extended.py) | Study 5 runner |
| Offline demo on a built-in corpus | [`src/efficient_adaptive_retrieval/demo.py`](src/efficient_adaptive_retrieval/demo.py) | `adaptive-retrieval demo`, notebook in `examples/` |
| Logistic/gain routers, Platt/isotonic calibration, ECE/Brier/AUROC, conformal intervals | [`src/efficient_adaptive_retrieval/calibration.py`](src/efficient_adaptive_retrieval/calibration.py) | Calibration/uncertainty for routing |
| Single-query latency profiling, machine context, index memory | [`src/efficient_adaptive_retrieval/profiling.py`](src/efficient_adaptive_retrieval/profiling.py) | Latency/resource profiling |
| Typed configuration, logging, statistics (K-fold CV, Holm, effect sizes), figures, CLI | [`src/efficient_adaptive_retrieval/`](src/efficient_adaptive_retrieval/) | Installable package (`adaptive-retrieval` command) |
| Synthetic corpus, impact-ordered index, resumable traversal, bound certificates, abstention | [`adaptive_retrieval.py`](adaptive_retrieval.py) | Study 3 prototype (standard library only) |
| Single-command runners | [`evaluate.py`](evaluate.py), [`evaluate_real.py`](evaluate_real.py), [`evaluate_neural.py`](evaluate_neural.py), [`evaluate_cross_dataset.py`](evaluate_cross_dataset.py), [`evaluate_extended.py`](evaluate_extended.py) | Reproduce each study |
| Recorded results and figures | [`results/`](results/) | JSON + generated Markdown + PNG figures |
| Tests (121, no network or model download) | [`tests/`](tests/) | Mechanics, determinism and protocol checks |

Repository layout:

```text
efficient-adaptive-retrieval/
├── README.md                  # this file (English + full Chinese translation)
├── CHANGELOG.md               # version history (current: 1.2.0)
├── Dockerfile                 # reproducible image; default CMD runs offline tests
├── CONTRIBUTING.md            # setup, checks, evaluation-protocol rules
├── LICENSE                    # MIT
├── Makefile                   # test / demo / synthetic / beir / neural / cross / extended / figures / docker
├── pyproject.toml             # package metadata, extras, CLI entry point
├── requirements.txt           # pinned numpy for the recorded runs
├── config.example.toml        # experiment configuration (defaults = recorded runs)
├── adaptive_retrieval.py      # synthetic prototype (Study 3)
├── beir_real.py               # BEIR loading, BM25, LSA, fusion, routing (Study 1)
├── evaluate.py                # synthetic evaluation runner
├── evaluate_real.py           # BEIR SciFact + LSA runner
├── evaluate_neural.py         # BEIR SciFact + MiniLM runner (Study 2)
├── evaluate_cross_dataset.py  # SciFact+NFCorpus, calibrated routing (Study 4)
├── evaluate_extended.py       # +ArguAna, reranking, ablations, Pareto (Study 5)
├── docs/reproducibility.md    # commands, protocol invariants, determinism
├── examples/demo.ipynb        # offline demo + recorded-results inspection
├── src/efficient_adaptive_retrieval/
│   ├── cli.py                 # adaptive-retrieval {info,demo,synthetic,beir,neural,cross,extended,figures}
│   ├── config.py              # typed experiment/neural configuration
│   ├── dense.py               # MiniLM/bge encoders, exact index, union fusion
│   ├── cross_dataset.py       # Study 4: NFCorpus, transfer, embedding cache; ArguAna split
│   ├── reranker.py            # cross-encoder reranking stage (Study 5)
│   ├── extended.py            # Study 5: ArguAna, reranking, ablations, Pareto
│   ├── demo.py                # offline demo on a built-in corpus
│   ├── calibration.py         # calibrated routing, conformal uncertainty
│   ├── profiling.py           # single-query latency profiling
│   ├── neural_eval.py         # neural-study protocol and reporting
│   ├── stats.py               # K-fold CV, Holm adjustment, effect sizes
│   ├── figures.py             # render results/figures/*.png from result JSONs
│   └── logging_utils.py       # structured logging
├── tests/                     # 121 tests, offline
├── results/                   # recorded JSON + Markdown tables + figures/
└── data/                      # downloaded at run time, git-ignored, never committed
```

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"        # package, tests, figures
.venv/bin/pip install -e ".[neural-onnx]"        # MiniLM/bge/reranker via ONNX (no PyTorch)
# or: .venv/bin/pip install -e ".[neural]"       # MiniLM via sentence-transformers

make test          # 121 tests, no network or model download
make demo          # offline demo on a built-in corpus (no downloads)
make beir          # BEIR SciFact, LSA dense stage   -> results/beir_scifact.*
make neural        # BEIR SciFact, MiniLM dense stage -> results/beir_scifact_neural.*
make cross         # SciFact+NFCorpus, LSA/MiniLM/bge, calibrated routing, profiling
                   #   -> results/beir_cross_dataset.* (embeddings cached in data/)
make extended      # Study 5: +ArguAna, reranking, ablations, Pareto
                   #   -> results/beir_extended.* (pair scores cached in data/)
make synthetic     # synthetic prototype             -> results/results.*
make figures       # render results/figures/*.png from the result JSONs
```

Equivalently, the installed CLI is
`adaptive-retrieval {info,demo,synthetic,beir,neural,cross,extended,figures}`
(with `--config config.toml`, see [`config.example.toml`](config.example.toml)),
and the flat scripts `evaluate.py` / `evaluate_real.py` /
`evaluate_neural.py` / `evaluate_cross_dataset.py` / `evaluate_extended.py` remain runnable directly.
See [`docs/reproducibility.md`](docs/reproducibility.md) for the full
command list and protocol invariants, and
[`examples/demo.ipynb`](examples/demo.ipynb) for a notebook version of
the demo plus recorded-results inspection.
BEIR data and model weights are downloaded at run time into the git-ignored
`data/` directory and are never committed.

Docker (no local Python setup; the default command runs the offline tests):

```bash
docker build -t efficient-adaptive-retrieval .
docker run --rm efficient-adaptive-retrieval                 # 121 offline tests
docker run --rm -v "$PWD/results:/app/results" \
    efficient-adaptive-retrieval adaptive-retrieval extended  # Study 5 (downloads data/models)
```

## Headline Results (BEIR SciFact test, 300 queries, frozen thresholds)

| Policy | Dense stage | nDCG@10 | Recall@10 | Recall@100 | Dense stage used | Mean cost units |
|---|---|---|---|---|---|---|
| BM25 only | — | 0.6666 | 0.7866 | 0.8826 | 0.0% | 2906.4 |
| Dense only | LSA-256 | 0.4767 | 0.6371 | 0.8893 | 100.0% | 5183.0 |
| Blend fusion (alpha=0.75) | LSA-256 | 0.6693 | 0.7981 | 0.8826 | 100.0% | 8089.4 |
| Adaptive routing | LSA-256 | 0.6666 | 0.7866 | 0.8826 | 0.0% | 2906.4 |
| Oracle routing (upper bound) | LSA-256 | 0.6801 | 0.8048 | 0.8826 | 9.3% | 3390.1 |
| Dense only | MiniLM-L6-v2 | 0.6451 | 0.7833 | 0.9250 | 100.0% | 5183.0 |
| RRF fusion | MiniLM-L6-v2 | 0.6883 | 0.8119 | 0.9577 | 100.0% | 8089.4 |
| Union blend fusion (alpha=0.30) | MiniLM-L6-v2 | 0.7100 | 0.8189 | 0.9383 | 100.0% | 8089.4 |
| Adaptive routing | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 90.7% | 7605.6 |
| Oracle routing (upper bound) | MiniLM-L6-v2 | 0.7309 | 0.8389 | 0.8950 | 20.7% | 3977.5 |
| Dense only | bge-small-en-v1.5 | 0.7005 | 0.8279 | 0.9500 | 100.0% | 5183.0 |
| Union blend fusion (alpha=0.05) | bge-small-en-v1.5 | 0.7251 | 0.8512 | 0.9500 | 100.0% | 8089.4 |
| Adaptive routing | bge-small-en-v1.5 | 0.7272 | 0.8546 | 0.9500 | 90.7% | 7605.6 |
| Calibrated router (Platt) | bge-small-en-v1.5 | 0.7289 | 0.8512 | 0.9533 | 72.0% | 6638.1 |
| Oracle routing (upper bound) | bge-small-en-v1.5 | 0.7726 | 0.8779 | 0.9117 | 25.3% | 4219.4 |
| Union + cross-encoder rerank top-5, always (1.2.0) | bge + ms-marco-MiniLM-L6-v2 | 0.7008 | 0.8512 | 0.9500 | 100.0% reranked | 8089.4 + 5 pairs |
| Union + adaptive rerank routing (1.2.0) | bge + ms-marco-MiniLM-L6-v2 | 0.7251 | 0.8512 | 0.9500 | 0.0% reranked | 8089.4 + 0 pairs |

Cost units are deterministic operation counts (BM25 postings visited + dense
documents scored), defined in the Methods section; they are not FLOPs and
exclude query-encoding cost, which is reported separately in the neural
section. Oracle rows use the labels per query and are upper bounds on
routing, not deployable systems.

![Cost vs quality by policy and dense stage](results/figures/cost_vs_ndcg.png)

*Figure 1 — Cost vs quality on the SciFact test split, from
`results/beir_scifact.json` and `results/beir_scifact_neural.json`
(regenerate with `make figures`). BM25 and adaptive-LSA coincide because the
tuned LSA router never escalates.*

![Paired-bootstrap differences vs BM25 for MiniLM-stage policies](results/figures/bootstrap_diffs_neural.png)

*Figure 2 — Mean nDCG@10 differences vs BM25 with 95% paired-bootstrap CIs
(10,000 resamples over test queries, seed 0), MiniLM stage.*

## Real-Data Benchmark: BEIR SciFact

### Data and licence

- **Corpus/queries:** BEIR SciFact — 5,183 scientific abstracts, 1,109 claim
  queries. Downloaded at run time from the official BEIR distribution
  (`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`,
  sha256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`
  in the recorded run); data is **not committed** to this repository
  (`data/` is git-ignored).
- **Out-of-scope source:** BEIR NFCorpus queries (nutrition/medical) searched
  against the SciFact corpus as real cross-domain OOS queries
  (`nfcorpus.zip`, sha256 `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`).
- **Licence — read before reuse.** These datasets do not carry one clean
  licence. The BEIR paper lists SciFact as CC BY-NC 2.0; upstream SciFact
  (https://github.com/allenai/scifact) releases claims/annotations under
  CC BY 4.0 and abstracts via Semantic Scholar S2ORC under ODC-By 1.0; the
  Hugging Face BEIR card tags the copy CC BY-SA 4.0. NFCorpus is tagged
  CC BY-SA 4.0 in BEIR/Hugging Face, while its original site states free use
  for academic purposes. Because the statements conflict, this repository
  redistributes no data, downloads from the upstream BEIR host, and should be
  treated as research/non-commercial use unless you verify terms upstream.

### Protocol (no test-set tuning)

- SciFact has no BEIR dev split, so the **tuning split is the BEIR train
  qrels (809 queries)** and the **held-out test split is the BEIR test qrels
  (300 queries)**, evaluated once with frozen hyperparameters.
- Tuned on the tuning split only: blend weight `alpha = 0.75`, routing
  threshold `tau`, abstention threshold (the latter also uses NFCorpus dev
  queries, 324, as OOS; abstention is then evaluated on NFCorpus test
  queries, 323, and SciFact test coverage).
- Design choices also made on the tuning split only and disclosed here:
  stopword removal (~5x fewer postings, no nDCG loss), LSA dimension 256
  (128 and 512 were worse on tuning-split blend nDCG), score-blend fusion
  instead of equal-weight RRF (RRF is reported as a baseline below), and
  seen-term fraction as the abstention score (tuning balanced accuracy 0.666
  vs 0.622 for the BM25 evidence ratio).

### Methods

All implemented in [`beir_real.py`](beir_real.py); the only dependency is
pinned numpy (`requirements.txt`). No neural embedding model, no external
API, no learned router.

- **BM25** over an inverted index built here (k1 = 1.2, b = 0.75, small
  English stopword list, title + abstract text).
- **Dense** = TF-IDF (sublinear tf, min_df = 2, 18,698 terms) + truncated
  SVD to 256 dimensions (randomized SVD, fixed seed 0, 2 power iterations),
  cosine similarity over the full corpus. This is LSA, not a transformer
  embedding; its weakness relative to BM25 is part of the result.
- **Hybrid blend fusion** = `alpha * (bm25 / top_bm25) + (1 - alpha) *
  max(dense_cosine, 0)` over the BM25 top-100 candidate set.
- **Hybrid RRF** = reciprocal-rank fusion (k = 60) of BM25 top-100 and dense
  top-100, as a standard baseline.
- **Adaptive routing** = BM25 first; escalate to blend fusion only when a
  confidence feature is below a tuned threshold (primary feature: normalised
  top-1 margin `(s1 - s2) / s1`). Threshold selected by maximising
  `nDCG@10 - lambda * escalation_rate` with `lambda = 0.01` on the tuning
  split; sensitivity to lambda is reported below.
- **Oracle routing** = per query, whichever of BM25 / blend fusion has higher
  nDCG@10 under the labels. An upper bound on routing between these rankers,
  not a deployable system.
- **Cost units** are deterministic operation counts: BM25 postings visited +
  dense documents scored (5,183 per dense scan). They are not FLOPs and the
  two terms are not equal-cost operations; latency is reported separately.
  BM25 here is pure Python and dense scoring is numpy, so latency compares
  these implementations, not the algorithms in the abstract.
- **Abstention** score = fraction of distinct query terms present in the
  corpus vocabulary; abstain below the tuned threshold.

### Results (held-out SciFact test, 300 queries, frozen thresholds)

Full machine-readable output: [`results/beir_scifact.json`](results/beir_scifact.json);
generated tables: [`results/beir_scifact.md`](results/beir_scifact.md).

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Dense stage used | Mean cost units | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25_only | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| dense_lsa_only | 0.4767 | 0.6371 | 0.8893 | 0.3200 | 0.4345 | 0.0% | 5183.0 | 2.39 | 2.18 |
| hybrid_rrf | 0.5770 | 0.7489 | 0.9217 | 0.4267 | 0.5335 | 0.0% | 8089.4 | 11.09 | 50.77 |
| always_fusion_blend_a=0.75 | 0.6693 | 0.7981 | 0.8826 | 0.5367 | 0.6346 | 0.0% | 8089.4 | 11.09 | 50.77 |
| adaptive_margin_tau=0.0002 | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| oracle_routing_upper_bound | 0.6801 | 0.8048 | 0.8826 | 0.5567 | 0.6471 | 9.3% | 3390.1 | 8.85 | 39.33 |

Reading the table honestly:

1. **The tuned adaptive policy never escalates** (tau = 0.0002, the
   never-escalate grid point). At `lambda = 0.01` — i.e. valuing a full
   escalation of every query at 0.01 nDCG — no routing threshold on the
   tuning split pays for itself, for any of the five routing features tried
   (ablation below). It therefore matches BM25 quality at **64.1% lower cost
   units than always-fusion** (2,906 vs 8,089) and 43.9% lower than
   always-dense, giving up the fusion gain of +0.0027 nDCG@10.
2. **That fusion gain is not statistically significant** (below), and the
   **oracle ceiling is small**: perfect per-query routing between BM25 and
   blend fusion would add +0.0135 nDCG@10 while escalating only 9.3% of
   queries. The bottleneck is the dense stage's quality and its overlap with
   BM25, not the routing signal alone.
3. **Equal-weight RRF is a poor hybrid here** (0.5770): it promotes the much
   weaker LSA ranking too aggressively, although it has the best Recall@100
   (0.9217). Score blending with a BM25-heavy weight is the right hybrid form
   when ranker quality is this asymmetric.
4. **Sensitivity to lambda (tuning split):** lambda = 0–0.002 selects
   tau = 0.544 (90% escalation, train nDCG@10 0.6735); lambda = 0.005 selects
   tau = 0.083 (30% escalation, 0.6716); lambda >= 0.01 selects never
   escalate (0.6698). Descriptively on test (not used for selection),
   tau = 0.02 escalates 8.0% of queries for nDCG@10 0.6690 at 3,321 cost
   units — near always-fusion quality (0.6693) at 59% lower cost — but this
   operating point was not the one the tuning protocol selected, and is
   reported only as a Pareto observation.

### Statistical significance (paired bootstrap over test queries)

10,000 resamples, seed 0. Policy nDCG@10 95% CIs: BM25 0.6666
[0.6209, 0.7125]; dense 0.4767 [0.4306, 0.5227]; RRF 0.5770
[0.5313, 0.6220]; blend fusion 0.6693 [0.6242, 0.7136]; adaptive = BM25;
oracle 0.6801 [0.6351, 0.7247].

| Comparison (nDCG@10) | Mean diff | 95% CI | p |
|---|---|---|---|
| fusion_minus_bm25 | +0.0027 | [-0.0070, +0.0121] | 0.5768 |
| adaptive_minus_fusion | -0.0027 | [-0.0121, +0.0070] | 0.5768 |
| dense_minus_bm25 | -0.1899 | [-0.2338, -0.1457] | 0.0000 |
| rrf_minus_bm25 | -0.0896 | [-0.1238, -0.0566] | 0.0000 |
| oracle_minus_bm25 | +0.0135 | [+0.0076, +0.0203] | 0.0000 |

### Routing-feature ablation (threshold tuned on train, frozen for test)

| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |
|---|---|---|---|---|---|
| margin | 0.0002 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| evidence | 0.2178 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| seen_fraction | 0.3333 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| neg_query_len | -24.0000 | 0.0% | 0.6666 | 0.3% | 2923.7 |
| margin_x_evidence | 0.0001 | 0.0% | 0.6666 | 0.0% | 2906.4 |

No single scalar confidence feature makes escalation pay at lambda = 0.01 on
the tuning split. This is a statement about this dense stage and cost
penalty, not about adaptive routing in general.

### Error analysis (held-out test)

BM25 failure categories (best relevant document position; mutually exclusive):

| Category | Queries | Rate |
|---|---|---|
| success@1 | 164 | 54.7% |
| relevant_top10_not_top1 | 79 | 26.3% |
| relevant_top100_not_top10 | 24 | 8.0% |
| no_relevant_top100 | 33 | 11.0% |

Blend fusion vs BM25 per query: helps 28, hurts 16, neutral 256 of 300.
None of the 33 candidate-generation failures (no relevant doc in BM25
top-100) had a relevant doc in the dense top-10, so candidate-set expansion
from this LSA stage would not rescue them; the fusion gains come from
re-ranking within the BM25 candidate set. The largest recoverable slice is
ranking, not recall: 26.3% of queries already have a relevant doc in the
top-10 but not at rank 1.

### Abstention (cross-domain OOS)

Seen-term-fraction threshold 0.8182, tuned on SciFact train + NFCorpus dev
(balanced accuracy 0.6663). Held-out: **in-scope coverage 0.9600** (SciFact
test) and **OOS abstention 0.3622** (NFCorpus test). This is weak
separation: median seen-term fraction is 1.0000 for both in-scope and OOS
queries, because NFCorpus nutrition/medical vocabulary largely exists in
scientific abstracts. Cross-domain OOS with overlapping vocabulary is much
harder than the synthetic OOS below, and a vocabulary-presence score is not
sufficient for it. Reported as measured; no stronger claim is made.

### Limits of the real-data study

- One benchmark (SciFact), one corpus size (5,183 docs), binary relevance,
  ~1.1 relevant docs per query. Results need not transfer to larger corpora,
  graded relevance, or neural dense retrievers, where the dense stage is
  typically far stronger relative to BM25 and routing economics differ.
- The dense stage is LSA, chosen because it is reproducible with pinned
  numpy only and no model download. It is a weak dense baseline by modern
  standards (nDCG@10 0.4767 vs BM25 0.6666).
- Blend fusion re-ranks the BM25 top-100 only; dense-only candidates cannot
  enter. RRF (which can) is reported for comparison.
- Cost units mix posting visits and dense dot products as equal units;
  latency is implementation-dependent (pure-Python BM25 vs numpy dense) and
  machine-dependent. The recorded full run took 95.3 s wall clock including
  indexing and 10,000-resample bootstraps.
- The routing utility lambda is a stated preference, not a measured price;
  the sensitivity analysis shows the selected policy flips with it.

### Reproduce (one command)

```bash
pip install -r requirements.txt   # numpy==1.26.4 (pinned)
python3 evaluate_real.py          # downloads BEIR data to data/ if absent,
                                  # tunes on train, evaluates test once,
                                  # writes results/beir_scifact.{json,md}
python3 -m pytest tests/ -q       # 121 tests (incl. package/CLI/neural/calibration/reranking mechanics)
```

Seeds are fixed (LSA randomized SVD seed 0; bootstrap seed 0). Deterministic
quantities (metrics, cost units, thresholds) reproduce exactly; latencies
vary by machine.

### Layout (real-data part)

- `src/efficient_adaptive_retrieval/` — installable package: typed config
  (`config.py`), logging (`logging_utils.py`), statistics (`stats.py`:
  K-fold CV, Holm adjustment, paired effect sizes), dense encoders
  (`dense.py`: MiniLM via ONNX or sentence-transformers, exact search,
  union fusion), neural evaluation (`neural_eval.py`), figures
  (`figures.py`) and the `adaptive-retrieval` CLI (`cli.py`).
- `evaluate_neural.py` — neural-baseline run (MiniLM) as a single command.
- `beir_real.py` — BEIR download/loader, BM25 index, TF-IDF/LSA dense index,
  blend/RRF fusion, adaptive + oracle routing, metrics, paired bootstrap,
  error analysis, abstention threshold tuning.
- `evaluate_real.py` — the protocol above as a single reproducible run.
- `tests/test_beir_real.py` — loader, BM25/LSA, fusion, routing, oracle,
  bootstrap determinism, error-analysis and ablation-mechanics tests.
- `results/beir_scifact.json` / `results/beir_scifact.md` — recorded run.

## Neural Dense Baseline: all-MiniLM-L6-v2 on BEIR SciFact

The LSA stage above is deliberately weak. This section repeats the identical
protocol with a modern sentence-embedding model, which changes the routing
economics qualitatively. Full machine-readable output:
[`results/beir_scifact_neural.json`](results/beir_scifact_neural.json);
generated tables: [`results/beir_scifact_neural.md`](results/beir_scifact_neural.md).

### Model and backend (exact provenance)

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), pinned
  revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-dimensional
  embeddings, maximum sequence length 256 tokens (longer abstracts are
  truncated; mean corpus length is ~215 words, so truncation affects a
  minority of documents).
- **Recorded backend:** the `onnx/model.onnx` export shipped in the same
  model repository (file sha256 recorded in the results JSON), run with
  ONNX Runtime; attention-masked mean pooling and L2 normalisation — the
  pooling configuration published for this model — are implemented in
  [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py).
  This avoids a multi-gigabyte PyTorch install. The sentence-transformers
  library is supported as an interchangeable backend
  (`pip install -e ".[neural]"`, then `evaluate_neural.py --backend
  sentence-transformers`); it was **not** the backend that produced the
  recorded numbers, and small numeric differences between backends are
  possible.
- **Search:** exact brute-force cosine over all 5,183 documents, matching
  the LSA protocol (no approximate index, so recall differences are model
  differences, not ANN artefacts).
- **Fusion variants:** BM25-candidate blend (as in the LSA study),
  *union-candidate* blend (dense-only documents can enter the fused
  ranking), and equal-weight RRF. Blend weight alpha is grid-searched over
  0.00–1.00 in steps of 0.05 on the tuning split only; both blends select
  alpha = 0.30 (i.e. 70% weight on the dense score — the opposite asymmetry
  from the LSA stage, which selected alpha = 0.75).
- **Adaptive routing:** escalate from BM25 to union fusion when the
  normalised BM25 top-1 margin is below tau, with tau tuned on the tuning
  split at lambda = 0.01 (tau = 0.5438). The oracle chooses per query
  between BM25 and union fusion using the labels.

### Results and interpretation

Held-out test results are in the headline table above. Reading them
honestly:

1. **MiniLM alone does not beat BM25 on SciFact** (0.6451 vs 0.6666;
   difference -0.0215, 95% CI [-0.0614, +0.0179], p = 0.28). Its
   Recall@100 is higher (0.9250 vs 0.8826) and it has fewer
   candidate-generation failures (22 vs 33 queries with no relevant
   document in the top-100), but its top-1 precision is lower
   (Success@1 0.5033 vs 0.5467). The two rankers make different errors,
   which is exactly the situation where fusion helps.
2. **Fusion is where the gain is.** Union blend reaches 0.7100
   (+0.0434 over BM25, Holm-adjusted p < 0.001, paired Cohen's d = +0.23)
   and beats the BM25-candidate blend (0.7081) and RRF (0.6883, not
   significant vs BM25 after Holm adjustment, p = 0.19). Per query, union
   fusion helps 62 queries, hurts 23 and is neutral on 215; 15 of BM25's
   33 candidate-generation failures have a relevant document in the dense
   top-10, so candidate-set expansion — impossible with the LSA stage —
   now contributes.
3. **The tuned router escalates almost everything** (90.7% of test
   queries, 90.0% on the tuning split) because fusion's gain is large
   relative to lambda = 0.01. It saves only 6.0% of cost units versus
   always-on union fusion (7,606 vs 8,089), and its test nDCG@10 (0.7121)
   is statistically indistinguishable from always-on fusion (difference
   +0.0021, p = 0.74). At lambda = 0.02 / 0.05 the tuning split selects
   70% / 60% escalation (train nDCG@10 0.7180 / 0.7157 vs 0.7202 at 90%).
4. **Routing headroom remains large.** The oracle reaches 0.7309 while
   escalating only 20.7% of queries (3,978 cost units). A single
   BM25-margin threshold does not identify the queries where BM25 already
   suffices; the routing-feature ablation (all thresholds tuned on train,
   frozen for test) shows the same pattern for evidence, seen-term
   fraction, query length and margin x evidence, although margin x
   evidence descriptively reaches 0.7119 at 70.0% escalation on test —
   reported as an ablation observation, not as the selected policy.
5. **Hyperparameters are stable under cross-validation.** In 5-fold CV
   inside the tuning split (alpha and tau re-tuned per fold), held-fold
   nDCG@10 is 0.7192 +/- 0.0328 for union fusion, 0.7180 +/- 0.0327 for
   adaptive routing and 0.6698 +/- 0.0379 for BM25; tuned alpha is
   0.29 +/- 0.02 and tuned tau 0.45 +/- 0.09 (escalation 80.9% +/- 10.1%).

![Lambda sensitivity](results/figures/lambda_sensitivity.png)

*Figure 3 — Tuned escalation rate vs the cost penalty lambda (tuning split),
for both dense stages. The LSA router switches off entirely by
lambda = 0.01; the MiniLM router still escalates 60% of queries at
lambda = 0.05.*

![Failure categories](results/figures/error_categories.png)

*Figure 4 — Best-relevant-document position for BM25 vs MiniLM dense on the
test split. MiniLM fails less at candidate generation
(`no_relevant_top100`: 7.3% vs 11.0%) and more at top-1 ranking
(`success@1`: 50.3% vs 54.7%).*

### Timing (recorded run, this machine)

Corpus encoding took 880.2 s wall clock on a shared CPU (169.8 ms/document,
batch-amortised, batch size 64); query encoding 20.9 ms/query and dense
scan 2.3 ms/query, both batch-amortised on the test split; BM25 mean
13.3 ms (p95 65.2 ms, pure Python). These latencies describe these
implementations on this machine, not the algorithms in the abstract, and
the deterministic cost units above exclude encoding. Any deployment
comparison must add query-encoding cost to the dense stage and indexing
cost to both stages.

### Limits of the neural study

- One small benchmark (5,183 documents, binary relevance, ~1.1 relevant
  documents per query) and one embedding model, chosen for size and
  licence clarity, not state-of-the-art quality. Larger or
  domain-tuned retrievers, graded relevance, or larger corpora (where
  ANN indexing changes dense-stage cost) may change every conclusion.
- Exact search is used throughout; at larger corpus sizes the dense cost
  model (one unit per document scored) would need an ANN recall/latency
  trade-off that is not measured here.
- The router in this study is a single scalar threshold on BM25
  confidence. Study 4 below tests a learned, calibrated router on both
  datasets; it captures only a little of the oracle headroom, and not
  reliably.
- Abstracts are truncated at 256 tokens for the dense stage while BM25
  sees full text; this asymmetry is part of the measured system.

## Cross-Dataset Generalisation, Calibrated Routing and Latency (1.1.0)

Studies 1–2 tuned and tested on SciFact only, with one neural model and a
single-threshold router. Study 4 (added in 1.1.0) asks whether those
conclusions travel. Full machine-readable output:
[`results/beir_cross_dataset.json`](results/beir_cross_dataset.json);
generated tables: [`results/beir_cross_dataset.md`](results/beir_cross_dataset.md).
Reproduce with `make cross` / `adaptive-retrieval cross` /
`python3 evaluate_cross_dataset.py`.

### Design

- **Second dataset.** BEIR NFCorpus — 3,633 nutrition/medical documents,
  graded relevance (grades 1–2 in dev/test qrels; nDCG uses gain
  `2^rel - 1`, the same implementation as SciFact, where relevance is
  binary so the gain convention does not matter). Tuning split is the
  BEIR **dev** qrels (324 queries); held-out test is the BEIR **test**
  qrels (323 queries), evaluated once with frozen settings — the same
  protocol as SciFact (train 809 → test 300). NFCorpus is much denser
  than SciFact: ~38 judged relevant documents per test query vs ~1.1, so
  Recall@10 is structurally low (~0.15) and not comparable across datasets.
  Dataset licence notes are in the real-data section above; no data is
  redistributed.
- **Three dense stages on both datasets**, union-candidate blend fusion
  throughout (alpha grid 0.00–1.00 by 0.05, tuned per combination on the
  tuning split): TF-IDF/LSA-256, `all-MiniLM-L6-v2`, and the stronger
  **`BAAI/bge-small-en-v1.5`** (MIT licence, 384-dim, pinned revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, ONNX export from the model
  repository, **CLS pooling** per its published `1_Pooling/config.json`,
  and the model-card query instruction prefix
  `"Represent this sentence for searching relevant passages: "` applied to
  queries only). Both neural models use the same 256-token truncation
  budget as the recorded MiniLM run (bge accepts 512; the cap is a
  comparability choice, disclosed here). Exact cosine search throughout.
  Embeddings are cached under `data/embedding-cache/` (git-ignored) with
  model revision/pooling/prefix/encoding-time metadata, so reruns do not
  re-encode; the cache is validated against the requested document/query
  id lists before reuse.
- **Calibrated routing.** A logistic-regression router (numpy, L2-regularised,
  deterministic) predicts `P(union fusion nDCG@10 > BM25 nDCG@10)` from six
  features available *before* the dense stage runs: BM25 margin, evidence,
  seen-term fraction, log query length, log top BM25 score, log postings
  visited. Platt and isotonic calibrators, the probability threshold
  (chosen by the same utility `nDCG@10 - lambda * escalation_rate`,
  lambda = 0.01), and split-conformal residual quantiles are all fitted on
  **5-fold out-of-fold predictions inside the tuning split**; the router is
  then refit on the full tuning split and the frozen pipeline evaluated
  once on the held-out split. A ridge regressor predicting the signed
  nDCG gain supports expected-utility routing (escalate iff predicted gain
  exceeds lambda) and conformal gain intervals. Implementation:
  [`calibration.py`](src/efficient_adaptive_retrieval/calibration.py).
- **Transfer.** Each dataset's tuned alpha, tau and calibrated router are
  applied **unchanged** to the other dataset's test split (same dense
  stage), and compared with natively tuned settings.
- **Latency profiling.** Single-query (batch = 1) per-stage and end-to-end
  latencies on the held-out test queries (warm-up discarded), plus
  batch-amortised encoding throughput reported separately, index build
  times and index memory, with machine context. Implementation:
  [`profiling.py`](src/efficient_adaptive_retrieval/profiling.py).

### Results: SciFact (held-out test, 300 queries)

| Policy | Dense stage | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|---|
| BM25 only | — | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| Dense only | LSA-256 | 0.4767 | 0.6371 | 0.8893 | 0.4345 | 100.0% | 5183.0 |
| Union fusion (alpha=0.75) | LSA-256 | 0.6693 | 0.7981 | 0.8826 | 0.6346 | 100.0% | 8089.4 |
| Adaptive (margin) | LSA-256 | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| Calibrated router (Platt) | LSA-256 | 0.6679 | 0.7866 | 0.8826 | 0.6373 | 5.3% | 3182.8 |
| Gain router (lambda) | LSA-256 | 0.6685 | 0.7866 | 0.8826 | 0.6379 | 24.3% | 4167.6 |
| Oracle (upper bound) | LSA-256 | 0.6801 | 0.8048 | 0.8826 | 0.6471 | 9.3% | 3390.1 |
| Dense only | MiniLM-L6-v2 | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 100.0% | 5183.0 |
| Union fusion (alpha=0.30) | MiniLM-L6-v2 | 0.7100 | 0.8189 | 0.9383 | 0.6793 | 100.0% | 8089.4 |
| Adaptive (margin) | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 90.7% | 7605.6 |
| Calibrated router (Platt) | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 85.7% | 7346.5 |
| Gain router (lambda) | MiniLM-L6-v2 | 0.7116 | 0.8222 | 0.9450 | 0.6809 | 79.3% | 7018.2 |
| Oracle (upper bound) | MiniLM-L6-v2 | 0.7309 | 0.8389 | 0.8950 | 0.7004 | 20.7% | 3977.5 |
| Dense only | bge-small-en-v1.5 | 0.7005 | 0.8279 | 0.9500 | 0.6669 | 100.0% | 5183.0 |
| Union fusion (alpha=0.05) | bge-small-en-v1.5 | 0.7251 | 0.8512 | 0.9500 | 0.6920 | 100.0% | 8089.4 |
| Adaptive (margin) | bge-small-en-v1.5 | 0.7272 | 0.8546 | 0.9500 | 0.6937 | 90.7% | 7605.6 |
| Calibrated router (Platt) | bge-small-en-v1.5 | 0.7289 | 0.8512 | 0.9533 | 0.6972 | 72.0% | 6638.1 |
| Gain router (lambda) | bge-small-en-v1.5 | 0.7293 | 0.8546 | 0.9533 | 0.6964 | 83.0% | 7208.3 |
| Oracle (upper bound) | bge-small-en-v1.5 | 0.7726 | 0.8779 | 0.9117 | 0.7456 | 25.3% | 4219.4 |

### Results: NFCorpus (held-out test, 323 queries)

| Policy | Dense stage | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Escalated | Mean cost units |
|---|---|---|---|---|---|---|---|
| BM25 only | — | 0.3091 | 0.1518 | 0.2328 | 0.5141 | 0.0% | 521.4 |
| Dense only | LSA-256 | 0.2865 | 0.1439 | 0.2864 | 0.4479 | 100.0% | 3633.0 |
| Union fusion (alpha=0.65) | LSA-256 | 0.3320 | 0.1699 | 0.2856 | 0.5284 | 100.0% | 4154.4 |
| Adaptive (margin) | LSA-256 | 0.3275 | 0.1661 | 0.2779 | 0.5272 | 90.1% | 3794.5 |
| Calibrated router (Platt) | LSA-256 | 0.3251 | 0.1662 | 0.2817 | 0.5242 | 56.7% | 2579.7 |
| Gain router (lambda) | LSA-256 | 0.3220 | 0.1630 | 0.2829 | 0.5232 | 51.7% | 2399.8 |
| Oracle (upper bound) | LSA-256 | 0.3386 | 0.1724 | 0.2666 | 0.5407 | 30.7% | 1634.9 |
| Dense only | MiniLM-L6-v2 | 0.3173 | 0.1550 | 0.3115 | 0.5077 | 100.0% | 3633.0 |
| Union fusion (alpha=0.15) | MiniLM-L6-v2 | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| Adaptive (margin) | MiniLM-L6-v2 | 0.3392 | 0.1662 | 0.3115 | 0.5419 | 90.1% | 3794.5 |
| Calibrated router (Platt) | MiniLM-L6-v2 | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| Gain router (lambda) | MiniLM-L6-v2 | 0.3392 | 0.1642 | 0.3106 | 0.5325 | 90.4% | 3805.7 |
| Oracle (upper bound) | MiniLM-L6-v2 | 0.3755 | 0.1833 | 0.2863 | 0.5824 | 40.2% | 1983.6 |
| Dense only | bge-small-en-v1.5 | 0.3461 | 0.1628 | 0.2967 | 0.5364 | 100.0% | 3633.0 |
| Union fusion (alpha=0.05) | bge-small-en-v1.5 | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| Adaptive (margin) | bge-small-en-v1.5 | 0.3549 | 0.1694 | 0.2923 | 0.5597 | 90.1% | 3794.5 |
| Calibrated router (Platt) | bge-small-en-v1.5 | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| Gain router (lambda) | bge-small-en-v1.5 | 0.3577 | 0.1685 | 0.2957 | 0.5572 | 97.2% | 4053.2 |
| Oracle (upper bound) | bge-small-en-v1.5 | 0.3866 | 0.1845 | 0.2760 | 0.6062 | 39.6% | 1961.1 |

![Cross-dataset nDCG by stage and policy](results/figures/cross_dataset_ndcg.png)

*Figure 5 — Held-out test nDCG@10 by dataset, dense stage and policy, from
`results/beir_cross_dataset.json` (regenerate with `make figures`).*

Reading the two tables together, honestly:

1. **The stronger dense model helps everywhere, and changes the fusion
   asymmetry.** bge-small dense-only beats BM25 on both datasets
   (SciFact 0.7005 vs 0.6666; NFCorpus 0.3461 vs 0.3091), where MiniLM
   dense-only did not beat BM25 on SciFact (0.6451) and only edged it on
   NFCorpus (0.3173). Tuned alpha falls monotonically with dense-stage
   strength on both datasets (SciFact 0.75 → 0.30 → 0.05; NFCorpus
   0.65 → 0.15 → 0.05): with bge, union fusion is 95% dense score. Union
   fusion gains over BM25 are significant for every neural combination
   (SciFact bge +0.0584, 95% CI [+0.0278, +0.0904], Holm p = 0.0024;
   NFCorpus bge +0.0505, CI [+0.0317, +0.0697], Holm p < 0.001; NFCorpus
   MiniLM +0.0352, Holm p = 0.0016) and for LSA on NFCorpus (+0.0229,
   Holm p < 0.001) — unlike LSA on SciFact (+0.0027, p = 0.58), where the
   weak stage barely helps. Macro-averaged across the two datasets
   (unweighted mean of dataset nDCG@10), union fusion is 0.5006 (LSA),
   0.5271 (MiniLM) and 0.5423 (bge) vs 0.4879 for BM25.
2. **Margin routing still escalates almost everything when fusion helps.**
   With neural stages the tuned margin router escalates 90.7% (SciFact)
   and 90.1% (NFCorpus) of test queries and is statistically
   indistinguishable from always-on union fusion, replicating Study 2 on a
   second dataset. The oracle headroom also replicates and grows with
   dense quality (SciFact bge oracle 0.7726 at 25.3% escalation;
   NFCorpus bge oracle 0.3866 at 39.6%).
3. **The calibrated router captures a little of that headroom on SciFact,
   none on NFCorpus.** On SciFact × bge it escalates 72.0% of queries
   (vs 90.7% margin) at nDCG@10 0.7289 — above always-on union (0.7251)
   and margin routing (0.7272), at 18% lower mean cost units than
   always-on — but neither difference is significant (vs union
   +0.0038, p = 0.36; vs margin +0.0017, p = 0.64). On SciFact × MiniLM
   it matches margin routing's nDCG (0.7121) at lower escalation
   (85.7% vs 90.7%). On SciFact × LSA, where the margin router never
   escalates, the calibrated router escalates 5.3% and gains +0.0013
   (p = 0.038 unadjusted, Holm p = 0.27 — not significant after
   correction). On NFCorpus × neural stages the tuned probability
   threshold is so low that the calibrated router escalates 100% of test
   queries and exactly reproduces always-on union fusion; on
   NFCorpus × LSA it escalates 56.7% but *loses* to always-on fusion
   (0.3251 vs 0.3320, Holm p = 0.039). The gain router behaves similarly
   (best case SciFact × bge 0.7293 at 83.0% escalation). A learned router
   on ~300–800 tuning queries is therefore **not** shown to beat the
   single-threshold router reliably; the oracle gap remains mostly
   uncaptured.
4. **Calibration quality is reasonable; discrimination is the limit.**
   Held-out ECE after Platt scaling is 0.012–0.087 across combinations
   and AUROC for predicting whether fusion helps is 0.58–0.78 (highest
   where the dense stage is strongest, SciFact × bge 0.781; near chance
   for NFCorpus × LSA, 0.579). Platt/isotonic scaling fitted on
   out-of-fold tuning predictions does not consistently improve held-out
   ECE over the raw logistic probabilities — the raw model is already
   roughly calibrated at these sample sizes, and bin counts at high
   predicted probabilities are small (see reliability bins in the JSON).

| Dataset x stage | Base rate helps | AUROC | ECE raw→Platt→isotonic | Brier (Platt) | Prob. threshold | Conformal 90% coverage (width) |
|---|---|---|---|---|---|---|
| SciFact × LSA-256 | 0.093 | 0.645 | 0.027→0.012→0.038 | 0.083 | 0.206 | 0.890 (0.082) |
| SciFact × MiniLM-L6-v2 | 0.207 | 0.742 | 0.033→0.039→0.033 | 0.147 | 0.053 | 0.920 (0.728) |
| SciFact × bge-small-en-v1.5 | 0.253 | 0.781 | 0.044→0.046→0.042 | 0.157 | 0.128 | 0.880 (0.885) |
| NFCorpus × LSA-256 | 0.307 | 0.579 | 0.062→0.054→0.061 | 0.208 | 0.307 | 0.895 (0.200) |
| NFCorpus × MiniLM-L6-v2 | 0.402 | 0.618 | 0.056→0.043→0.049 | 0.233 | 0.223 | 0.882 (0.463) |
| NFCorpus × bge-small-en-v1.5 | 0.396 | 0.601 | 0.088→0.087→0.090 | 0.243 | 0.403 | 0.898 (0.544) |

![Calibration reliability diagram](results/figures/calibration_reliability.png)

*Figure 6 — Reliability diagram for P(fusion helps) on the held-out test
splits, neural stages, raw vs Platt-calibrated. High-probability bins
contain few queries, so their observed rates are noisy; bin counts are in
`results/beir_cross_dataset.json`.*

5. **Conformal intervals cover at close to the nominal rate, but are wide
   where it matters.** Split-conformal 90% gain intervals (quantile from
   out-of-fold tuning residuals) achieve 0.88–0.92 empirical coverage on
   the held-out splits. Their width is the honest part: 0.082 nDCG for
   SciFact × LSA (gain is almost always ~0) but 0.73–0.89 for SciFact
   neural stages — per-query fusion gain is genuinely hard to pin down
   from pre-dense features, and the interval says so.
6. **Transfer is asymmetric and not reliably safe.** Settings tuned on
   SciFact transfer to NFCorpus surprisingly well for neural stages
   (MiniLM union with SciFact alpha = 0.30 reaches 0.3510 on NFCorpus
   test, *above* the natively tuned alpha = 0.15 union at 0.3443 —
   dev-split tuning is itself noisy at 324 queries), while
   NFCorpus → SciFact transfer loses ~0.01 nDCG for MiniLM
   (adaptive 0.7023 vs native 0.7121) and the LSA router tuned to
   never-escalate on SciFact collapses NFCorpus adaptive quality to
   0.3086 (vs 0.3275 native). Transferred calibrated routers show the
   same pattern, including degenerate 100% escalation in the
   NFCorpus → SciFact direction. Tuned routing settings should be
   re-tuned per dataset/corpus; alpha transfers better than tau.

| Model | Source → target | alpha src/native | tau src/native | Union (src alpha) | Adaptive transferred (esc.) | Adaptive native | Calibrated transferred (esc.) | Calibrated native |
|---|---|---|---|---|---|---|---|---|
| lsa-256 | scifact → nfcorpus | 0.75/0.65 | 0.000/0.284 | 0.3266 | 0.3086 (12.4%) | 0.3275 | 0.3102 (8.4%) | 0.3251 |
| lsa-256 | nfcorpus → scifact | 0.65/0.75 | 0.284/0.000 | 0.6708 | 0.6680 (65.3%) | 0.6666 | 0.6737 (70.3%) | 0.6679 |
| minilm-l6-v2 | scifact → nfcorpus | 0.30/0.15 | 0.544/0.284 | 0.3510 | 0.3496 (98.5%) | 0.3392 | 0.3489 (97.5%) | 0.3443 |
| minilm-l6-v2 | nfcorpus → scifact | 0.15/0.30 | 0.284/0.544 | 0.7002 | 0.7023 (65.3%) | 0.7121 | 0.7002 (100.0%) | 0.7121 |
| bge-small-en-v1.5 | scifact → nfcorpus | 0.05/0.05 | 0.544/0.284 | 0.3596 | 0.3579 (98.5%) | 0.3549 | 0.3564 (93.2%) | 0.3596 |
| bge-small-en-v1.5 | nfcorpus → scifact | 0.05/0.05 | 0.284/0.544 | 0.7251 | 0.7290 (65.3%) | 0.7272 | 0.7251 (100.0%) | 0.7289 |

### Latency profile (single-query, held-out test queries)

Mean (p95) milliseconds per query, batch = 1, warm-up discarded. Machine:
Linux x86_64, 4 logical CPUs (shared/contended — load average at profile
time is recorded in the JSON), Python 3.12.3, numpy 1.26.4, ONNX Runtime
1.32.0. **These latencies describe this implementation on this contended
machine, not the algorithms**; several means exceed their p95 because of
contention spikes, which is reported as measured rather than cleaned up.
Batch-amortised encoding (batch 128) is a different regime and is never
mixed into the single-query numbers.

| Dataset x model | BM25 | Query encode (single) | Dense scan | Fusion | E2E always-fuse | E2E adaptive | Batch-amortised encode/query |
|---|---|---|---|---|---|---|---|
| SciFact × MiniLM-L6-v2 | 6.77 (p95 32.26) | 32.34 (p95 80.53) | 2.42 (p95 3.96) | 0.67 (p95 0.39) | 53.19 (p95 99.25) | 47.83 (p95 93.86) | 17.71 |
| SciFact × bge-small-en-v1.5 | 8.18 (p95 34.47) | 93.89 (p95 168.93) | 2.93 (p95 3.68) | 0.39 (p95 0.21) | 96.97 (p95 178.99) | 88.92 (p95 190.14) | 47.32 |
| NFCorpus × MiniLM-L6-v2 | 2.01 (p95 3.81) | 14.08 (p95 73.07) | 8.44 (p95 64.38) | 0.61 (p95 0.38) | 24.69 (p95 76.61) | 18.16 (p95 72.58) | 7.39 |
| NFCorpus × bge-small-en-v1.5 | 1.68 (p95 3.68) | 50.65 (p95 90.35) | 3.66 (p95 6.52) | 0.61 (p95 0.21) | 53.64 (p95 103.13) | 46.90 (p95 101.77) | 23.50 |

![Latency profile by stage](results/figures/latency_profile.png)

*Figure 7 — Mean single-query latency by stage (log scale), from
`results/beir_cross_dataset.json`.*

What the profile shows: **query encoding dominates end-to-end latency**
for neural stages (SciFact single-query encode mean 32.3 ms MiniLM /
93.9 ms bge, vs BM25 6.8–8.2 ms, exact dense scan 2.4–2.9 ms over 5,183
documents, fusion < 1 ms). Adaptive routing therefore saves latency only
in proportion to queries it does *not* escalate: at ~90% escalation the
end-to-end saving vs always-fuse is ~10% (SciFact MiniLM 47.8 vs 53.2 ms;
bge 88.9 vs 97.0 ms), mirroring the cost-unit saving. Corpus encoding is
the offline price of the stronger model: batch-amortised document encoding
took 734 s (MiniLM) vs 1,553 s (bge) for SciFact and 486 s vs 837 s for
NFCorpus on this machine; BM25 index build is ~1–2 s and the dense matrix
is 8.0 MB (SciFact) / 5.6 MB (NFCorpus) at 384 dims. At larger corpus
sizes the exact scan and encoding economics change (ANN indexing is not
measured here).

### Limits of Study 4

- Two small BEIR datasets, one stronger model, 256-token truncation for
  both neural models, exact search, and tuning splits of 324–809 queries.
  Calibration/conformal estimates at these sizes have wide uncertainty;
  ECE in particular is binning-sensitive.
- The calibrated router's features are all BM25/query-side; dense-side
  signals (e.g. dense score dispersion) would require running the dense
  stage and so cannot decide whether to run it, though they could decide
  fusion weights — not tested here.
- Latencies are single-machine, contended-CPU measurements of a Python +
  ONNX Runtime implementation; they rank stages within this system and
  should not be quoted as model/hardware benchmarks.
- Transfer is tested between two biomedical-adjacent BEIR datasets only;
  nothing here measures transfer to other domains, languages, or corpus
  scales.

## Third Dataset, Cross-Encoder Reranking, Ablations and Pareto (1.2.0)

Study 5 asks two further questions. First, do the conclusions travel to
a third, structurally different dataset — BEIR ArguAna, where queries
are long argumentative paragraphs and the relevant document is a
counter-argument? Second, what happens when a third, much more
expensive stage — a cross-encoder reranker scoring query/document
pairs jointly — is added on top of union fusion, with its own adaptive
routing decision? Full machine-readable output:
[`results/beir_extended.json`](results/beir_extended.json); generated
tables: [`results/beir_extended.md`](results/beir_extended.md).
Reproduce with `make extended` (embeddings and reranker pair scores
are cached under the git-ignored `data/`; the recorded run's wall
clock was 6830 s including cache hits, on the machine
recorded in the JSON).

### Design and protocol disclosures

- **ArguAna split.** ArguAna (8,674 documents, 1,406 queries) ships
  only test qrels, so tuning/held-out are a deterministic seeded
  (seed 0) half/half split of those queries: 703 tuning, 703 held-out,
  disjoint. Held-out numbers below are therefore **not comparable to
  published ArguAna test results**; they are comparable across policies
  within this study, which is what the routing question needs.
  SciFact/NFCorpus keep their official splits, and their Study 5
  numbers reproduce Study 4 exactly (same protocol, cached embeddings).
- **Reranker.** `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0,
  pinned revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, ONNX
  export, raw relevance logit), 192-token query+document pair budget,
  batch 128. It reranks the top-`depth` union-fusion candidates
  (bge stage, alpha frozen from the full tuning split); candidates
  below the depth keep their order, so Recall@100 is unchanged by
  construction. Depth (grid 5/10/20) and the margin threshold
  `tau_rerank` are tuned on a deterministic subsample of at most 250
  tuning queries per dataset (compute budget, disclosed); on all three
  datasets the tuner chose depth 5, the shallowest option — an early
  sign the reranker was not helping on tuning data either.
- **Cost accounting.** Base cost units are unchanged (BM25 postings +
  dense documents scored). A reranked pair is not one cost unit in any
  meaningful sense, so rerank policies report pairs/query and measured
  single-query latency separately; Pareto conversions state the
  assumed units-per-pair and are checked at 1/10/50/100.
- **Latency profiling cap.** ArguAna single-query profiling covers the
  first 200 held-out queries (197 after warmup; long queries make BM25
  search itself slow), SciFact/NFCorpus their full test splits. The
  profiled count is recorded in the JSON.

### ArguAna results (held-out half, 703 queries)

| Dense stage | alpha | BM25 | Dense | RRF | Union | Adaptive (esc.) | Calibrated (esc.) | Oracle (esc.) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF/LSA-256 | 0.25 | 0.3191 | 0.3459 | 0.3480 | 0.3486 | 0.3436 (88.6%) | 0.3486 (100.0%) | 0.3873 (34.1%) |
| all-MiniLM-L6-v2 | 0.50 | 0.3191 | 0.3633 | 0.3775 | 0.3895 | 0.3785 (88.6%) | 0.3897 (97.2%) | 0.4136 (41.5%) |
| bge-small-en-v1.5 | 0.20 | 0.3191 | 0.4374 | 0.4042 | 0.4415 | 0.4225 (88.6%) | 0.4415 (100.0%) | 0.4640 (53.2%) |

![Three-dataset nDCG@10 by dense stage and policy](results/figures/three_dataset_ndcg.png)

*Figure — Held-out nDCG@10 for SciFact, NFCorpus and ArguAna by dense
stage and policy, from `results/beir_extended.json` (regenerate with
`make figures`). ArguAna is the seeded held-out half, not the official
test set.*

ArguAna is a dense-dominant regime, more extreme than SciFact: bge
dense-only reaches 0.4374 against BM25's 0.3191, tuned alpha shifts
back toward BM25 relative to SciFact/NFCorpus (0.20 vs 0.05) because
lexical overlap still carries signal, and union fusion reaches 0.4415.
Margin routing is actively harmful here (0.4225 at 88.6% escalation):
the 11.4% of queries where BM25 looks confident are precisely where
falling back to BM25-only costs the most, because a confident lexical
match on a long argumentative query is often a same-stance document
rather than the counter-argument. The calibrated router degenerates to
100% escalation and matches union; the gain router reaches 0.4423.
Macro-averaged over the three datasets (bge stage), union fusion is
0.5087, calibrated routing 0.5100, oracle 0.5411 — the routing
headroom persists, the simple signals still capture almost none of it.

Transfer involving ArguAna is the clearest failure yet. Margin
thresholds tuned on SciFact/NFCorpus (tau = 0.5438 / 0.2842) escalate
only 6.3% / 2.1% of ArguAna held-out queries (ArguAna BM25 margins are
large), collapsing adaptive quality to 0.3217 / 0.3184 — BM25 level —
even though the transferred alpha alone would give union 0.4392.
In the other direction, ArguAna's tau = 0.8384 escalates 100% of
SciFact/NFCorpus queries. The margin distribution is a property of
the dataset's query style, not a portable confidence scale; any
deployed threshold needs per-collection recalibration. (Full transfer
matrix for all dataset pairs and stages is in the JSON.)

ArguAna latency (197 profiled held-out queries, bge stage, this
contended machine): BM25 search mean 128.2 ms (long queries visit
~64k postings on average — BM25 is no longer the cheap stage here),
single-query encoding 233.9 ms, exact dense scan 6.2 ms mean
(p50 1.8 ms). The cost-unit accounting shows the same inversion:
mean BM25 cost is ~64,244 units/query against 8,674 for the dense
scan, so on ArguAna the dense stage is cheaper than BM25 by this
measure — one reason dense-only sits on the Pareto frontier below.

### Cross-encoder reranking: a negative result, as configured

| Dataset | Union (no rerank) | Rerank always (depth 5) | Adaptive rerank (rate) | Oracle rerank (rate) | Always − union [95% CI], Holm p |
|---|---|---|---|---|---|
| SciFact test (300) | 0.7251 | 0.7008 | 0.7251 (0.0%) | 0.7498 (9.3%) | -0.0242 [-0.0435, -0.0056], p = 0.032 |
| NFCorpus test (323) | 0.3596 | 0.3597 | 0.3582 (12.4%) | 0.3735 (19.8%) | +0.0001 [-0.0080, +0.0076], p = 1.000 |
| ArguAna held-out half (703) | 0.4415 | 0.4316 | 0.4427 (13.4%) | 0.4644 (17.1%) | -0.0098 [-0.0169, -0.0029], p = 0.010 |

![Reranking quality vs pairs scored](results/figures/rerank_depth.png)

*Figure — Always-rerank nDCG@10 by depth (0 = union fusion) with
adaptive and oracle rerank points, per dataset, from
`results/beir_extended.json`.*

Always reranking the union top-5 **hurts** SciFact
(-0.0242 nDCG@10, 95% CI [-0.0435, -0.0056], Holm p = 0.032) and
ArguAna (-0.0098, [-0.0169, -0.0029], p = 0.010), and is neutral on
NFCorpus (+0.0001, p = 1.0). Deeper reranking is worse, monotonically
on SciFact (depth 10: 0.6934; 20: 0.6804) and ArguAna (0.4153;
0.3934); NFCorpus peaks trivially at depth 10 (0.3600). Candidate
source matters in the expected order (union > dense > BM25 candidates
at depth 5 on all three datasets), but even the best source does not
beat not reranking. The tuned adaptive rerank router responds
rationally: it escalates 0.0% of SciFact queries (exactly matching
union), 12.4% on NFCorpus (0.3582, slightly below union, not
significant) and 13.4% on ArguAna (0.4427, +0.0012 over union, not
significant, p = 0.20). The oracle rerank bound — rerank only where
it helps — is 0.7498 / 0.3735 / 0.4644 at 9.3% / 19.8% / 17.1%
rerank rates, so per-query headroom exists; the BM25 margin does not
identify those queries.

Per-query error analysis (always-rerank vs union, depth 5): SciFact
28 wins / 48 losses / 224 ties, mean gain when winning +0.2655, mean
loss when losing -0.3063, top-1 fixed 14 times and broken 30 times.
ArguAna: 120 / 161 / 422, +0.1342 / -0.1430. NFCorpus: 64 / 54 / 205,
+0.0700 / -0.0825, top-1 fixed 27, broken 20 — the only dataset where
the reranker's top-1 judgement is net positive, consistent with its
neutral overall effect there. (At depth 5 the top-10 set cannot
change, so all movement is reordering within the head.) Largest
gain/loss examples with relevance patterns are in the JSON.

Measured rerank latency (single query, depth 5, 40 held-out queries,
all 5 pairs in batched ONNX calls): mean 302.0 ms SciFact, 262.1 ms
NFCorpus, 334.2 ms ArguAna (p95 387–487 ms) on this contended
machine — roughly an order of magnitude more than the dense stage's
query encoding, for negative measured benefit here. Batch-amortised
scoring throughput in the recorded run was ~17 pairs/s.

Why might an MS MARCO cross-encoder hurt here? Plausible, untested
contributors, stated as hypotheses rather than findings: domain shift
(MS MARCO web passages vs scientific abstracts / nutrition / argument
counter-stance relevance), the 192-token pair budget truncating long
documents and ArguAna's long queries, depth limited to 20 by compute
budget (reranking deeper candidate pools is where cross-encoders
usually earn their cost, but depth 20 was already worse than depth 5
here), and a strong bge union ranking leaving mostly hard cases in
the head. A reranker fine-tuned in-domain, a larger pair budget, or
score interpolation with the fusion score instead of pure reordering
could change the sign; none is tested here, and the negative result
is reported for the configuration actually run.

### Ablations

- **Union candidate depth** (per-stage top-k truncated before fusion,
  frozen alpha, held-out): SciFact 0.7165 / 0.7190 / 0.7264 / 0.7251
  at depth 10 / 20 / 50 / 100; NFCorpus 0.3542 / 0.3583 / 0.3583 /
  0.3596; ArguAna 0.4329 / 0.4401 / 0.4424 / 0.4415. Depth 50 captures
  essentially all of the fusion gain; depth 10 loses 0.006–0.009.
  Recall@100 rises with depth as expected (e.g. SciFact 0.8862 at
  depth 10 to 0.9650 at depth 50).
- **Escalation penalty lambda** (tau retuned per lambda on tuning,
  held-out reported, bge stage): SciFact is flat at 0.7272 until
  lambda = 0.02, then *improves* slightly as escalation falls
  (0.7277 at 72.3%, 0.7278 at 60.7% for lambda = 0.05) — the margin
  router's non-escalated queries are not where fusion helps most.
  NFCorpus and ArguAna are completely flat across the lambda grid:
  the tuned tau does not move, so the penalty has no effect within
  the tested range.
- **Fusion weight alpha** (descriptive held-out curve): the tuned
  alpha is also the held-out optimum on SciFact (0.05) and NFCorpus
  (0.05); on ArguAna the held-out curve peaks at alpha = 0.15
  (0.4429) vs the tuned 0.20 (0.4415), a small tuning/held-out gap.
- **BM25 (k1, b) grid** (selection on tuning split, held-out
  reported; the default (1.2, 0.75) is what every other study uses
  and is not changed post hoc): SciFact's tuning-best is exactly the
  default. NFCorpus tuning prefers (2.0, 0.4) (held-out 0.3114 vs
  default 0.3091). ArguAna is strongly length-normalisation
  sensitive: tuning-best (2.0, 1.0) reaches held-out 0.3675 vs the
  default's 0.3191 — a +0.048 gap that says the default BM25
  configuration, not BM25 itself, is part of ArguAna's lexical
  weakness. Any ArguAna BM25 comparison should state (k1, b).

### Latency/cost Pareto frontier

Non-dominated deployable policies per dataset in (mean cost units,
nDCG@10); oracle policies excluded (label-dependent). Reranker pairs
converted at 50 units/pair; the frontier is unchanged at 1/10/100
units/pair except for the cost coordinate of the two rerank points,
because reranking is not quality-competitive here.

**SciFact** (pair weight 50 units/pair; exact duplicates collapsed):

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 2906.4 | 0.6666 |
| lsa-256:calibrated_router_platt | 3182.8 | 0.6679 |
| lsa-256:gain_router_lambda | 4167.6 | 0.6685 |
| bge-small-en-v1.5:dense | 5183.0 | 0.7005 |
| bge-small-en-v1.5:calibrated_router_isotonic | 6603.6 | 0.7289 |
| bge-small-en-v1.5:gain_router_lambda | 7208.3 | 0.7293 |

**NFCorpus** (pair weight 50 units/pair; exact duplicates collapsed):

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 521.4 | 0.3091 |
| lsa-256:gain_router_lambda | 2399.8 | 0.3220 |
| lsa-256:calibrated_router_platt | 2579.7 | 0.3251 |
| lsa-256:gain_router_positive | 3277.1 | 0.3302 |
| bge-small-en-v1.5:dense | 3633.0 | 0.3461 |
| bge-small-en-v1.5:adaptive | 3794.5 | 0.3549 |
| bge-small-en-v1.5:gain_router_lambda | 4053.2 | 0.3577 |
| bge-small-en-v1.5:gain_router_positive | 4098.2 | 0.3589 |
| bge-small-en-v1.5:union | 4154.4 | 0.3596 |
| bge-small-en-v1.5:rerank_always | 4404.4 | 0.3597 |

**ArguAna held-out half** (pair weight 50 units/pair; exact duplicates collapsed):

| Policy | Mean cost units | nDCG@10 |
|---|---|---|
| bge-small-en-v1.5:dense | 8674.0 | 0.4374 |
| bge-small-en-v1.5:calibrated_router_isotonic | 72917.6 | 0.4380 |
| bge-small-en-v1.5:gain_router_lambda | 73300.1 | 0.4423 |
| bge-small-en-v1.5:rerank_adaptive_margin | 73506.3 | 0.4427 |

![Pareto frontier by dataset](results/figures/pareto_frontier.png)

*Figure — Cost/quality Pareto frontier per dataset (pair weight 50
units/pair), from `results/beir_extended.json`.*

Reading: on SciFact the frontier runs BM25 → LSA calibrated/gain
routers → bge dense-only → bge calibrated/gain routers (0.7293 at
7,208 units); always-on union fusion (0.7251 at 8,089) is dominated.
On NFCorpus the frontier is longer and rerank-always appears at the
top end by +0.0001 nDCG@10 at +250 units — a tie for practical
purposes. On ArguAna, BM25-based policies are dominated outright
(BM25's ~64k postings/query make it the expensive stage): the
frontier is bge dense-only (0.4374 at 8,674 units) → calibrated/gain
routers → adaptive rerank (0.4427 at 73,506 units, of which the
rerank pairs are 34). The practical sweet spot differs by dataset
by an order of magnitude in cost units, which is the argument for
measuring cost per collection rather than assuming BM25 is cheap.

### Demo and notebook

`adaptive-retrieval demo` (or `make demo`) runs the routing mechanics
offline on a 16-document built-in corpus — margin vs tau, escalation,
cost accounting — with `--query`, `--tau` and `--alpha` options.
[`examples/demo.ipynb`](examples/demo.ipynb) shows the same demo plus
inspection of the recorded Study 5 JSON. Neither produces benchmark
numbers; they illustrate mechanics only.

### Limits of Study 5

- ArguAna held-out numbers come from a seeded half split of the test
  queries, not the official test set; absolute values are not
  comparable to published ArguAna results, and the tuning half is
  drawn from the same distribution as the held-out half by
  construction.
- The reranker result is for one MS MARCO cross-encoder, depth ≤ 20,
  192-token pair budget, pure reordering of a bge union head, tuned
  on ≤ 250 tuning queries per dataset. It does not show that
  reranking in general, in-domain rerankers, deeper pools, or score
  interpolation would not help.
- Latencies are single-machine, contended-CPU measurements (load
  average recorded in the JSON); rerank latency covers 40 queries per
  dataset at depth 5. Cost units exclude query encoding and reranker
  pair compute except where the pair conversion is stated.
- Three small BEIR datasets, exact search, 256-token dense truncation
  and tuning splits of 324–809 queries (703 for ArguAna) bound every
  conclusion above; calibration and bootstrap intervals at these
  sizes are wide.

## Synthetic Prototype (Secondary)

The original controlled study: a pure-Python (standard library only)
prototype of impact-ordered postings, resumable two-stage traversal, exact
MaxScore/WAND-style upper-bound certificates, and evidence-based abstention
on a generated corpus where cost and certificates can be verified exactly.
Its numbers describe that synthetic setting only; the real-data section
above is the evidence about real text.

### Synthetic-prototype limits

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
python3 evaluate.py          # regenerates synthetic results/ tables
```

## Layout

- `adaptive_retrieval.py` — synthetic benchmark generator (with disjoint dev/held-out splits and two OOS difficulty tiers), impact-ordered inverted index, sparse hashing-vector fusion, resumable incremental traversal, exact upper-bound certificates, and confidence-adaptive policy.
- `evaluate.py` — dev-only threshold tuning, separate dev vs. held-out evaluation, Pareto flagging, evidence distribution diagnostics, and 5-seed robustness check.
- `tests/test_adaptive_retrieval.py` — synthetic-prototype tests (validation, split zero-overlap, `oos_mixed` non-triviality, impact ordering bias fix, sparse-vs-dense cosine equivalence, incremental Stage-2 equivalence, zero-false-positive bound certificates, abstention, exhaustion guard, evaluation helpers).
- `results/` — generated Markdown summary (`results/results.md`) and JSON payload (`results/results.json`).

## Project Files, Contributing and Licence

- [`CHANGELOG.md`](CHANGELOG.md) — version history; current version 1.2.0.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — setup, checks (`make lint`,
  `make test`), and the evaluation-protocol rules contributors are asked to
  preserve (tune on the tuning split only, report negative results as
  measured, README numbers must come from a recorded run in `results/`).
- [`config.example.toml`](config.example.toml) — experiment configuration;
  every value shown is the default that reproduces the recorded runs. Pass
  it with `adaptive-retrieval --config config.toml <command>` or
  `python3 evaluate_neural.py --config config.toml`.
- [`results/`](results/) — recorded runs: `beir_scifact.{json,md}` (LSA
  study), `beir_scifact_neural.{json,md}` (MiniLM study),
  `beir_cross_dataset.{json,md}` (cross-dataset / calibrated-routing /
  latency study, 1.1.0), `beir_extended.{json,md}` (ArguAna /
  reranking / ablations / Pareto study, 1.2.0), `results.{json,md}`
  (synthetic prototype), and `figures/*.png` rendered from the JSON
  files with `make figures`.
- [`Dockerfile`](Dockerfile) — reproducible image (Python 3.12 slim,
  non-root user); the default command runs the 121 offline tests, and
  `adaptive-retrieval extended` inside the image reproduces Study 5.
- Data and model weights are downloaded at run time into the git-ignored
  `data/` directory and are never committed; see the data-and-licence notes
  in the real-data section before reusing any dataset.
- Licence: [MIT](LICENSE) for the code in this repository. Dataset and
  model licences are separate and are documented where they are used
  (BEIR SciFact / NFCorpus / ArguAna above; `all-MiniLM-L6-v2` and
  `ms-marco-MiniLM-L6-v2` are Apache-2.0, `bge-small-en-v1.5` is MIT).

---

# 中文版（完整翻译）

# 高效自适应检索 —— 预算感知的混合搜索

[English](#efficient-adaptive-retrieval--budget-aware-hybrid-search) | **中文版**

在 BM25 之上再付费运行一个稠密（dense）检索阶段，什么时候值得？一个廉价的
逐查询置信度信号，能否自适应地做出这个决定？本仓库在**真实数据基准
（BEIR SciFact、NFCorpus 与 ArguAna）**上研究这个问题，使用了三个强度
差异很大的稠密阶段——TF-IDF/LSA、`sentence-transformers/all-MiniLM-L6-v2`
与 `BAAI/bge-small-en-v1.5`——外加一个交叉编码器重排序阶段和一个带精确
成本证书的受控**合成原型**。超参数在每个数据集的调优集上调优（SciFact
训练集 809 条查询；NFCorpus dev 324 条；ArguAna 种子半集划分 703 条），
并在评估留出 qrels（300 / 323 / 703 条查询）之前冻结；下文每一个数字都
来自 [`results/`](results/) 中记录的一次运行。1.1.0 版新增第二个数据集、
更强的 bge 模型、校准/不确定性感知路由、跨数据集迁移、单查询延迟剖析与
Dockerfile。1.2.0 版新增第三个数据集（ArguAna）、带自适应重排序路由的
交叉编码器重排序、消融、延迟/成本 Pareto 分析、离线演示 CLI 与笔记本、
以及可复现性文档。

答案取决于稠密阶段的质量，两种情形在这里都被实测了。使用弱的 LSA 阶段时，
常开的混合融合（blend fusion）相对 BM25 仅提升 +0.0027 nDCG@10（不显著，
配对自助法 p = 0.58），因此在给定惩罚下调优的成本感知路由器会理性地关闭
升级（escalation）。使用 MiniLM 时，并集候选混合融合提升
**+0.0434 nDCG@10**（0.7100 vs 0.6666，95% CI [+0.0221, +0.0651]，
Holm 校正后 p < 0.001），调优后的路由器对 90.7% 的测试查询升级、达到
0.7121——与常开融合的差异*不*显著（p = 0.74）——而预言机（oracle）路由器
把逐查询路由的上限界定在 0.7309，且只对 20.7% 的查询升级。调优路由器与
预言机之间的差距，正是这个基准暴露出的开放问题：一旦融合确实优于 BM25，
单一的 BM25 置信度阈值几乎抓不住可用的路由提升空间。研究 4（1.1.0）在
NFCorpus 上和 bge-small 下复现了这一模式（SciFact 并集融合 0.7251、校准
路由器在 72.0% 升级率下 0.7289、预言机在 25.3% 升级率下 0.7726；NFCorpus
并集 0.3596 vs BM25 0.3091）：校准的学习型路由器在 SciFact 上抓到一点
提升空间，在 NFCorpus 上不可靠，且调优的路由设置不能可靠地跨数据集迁移。
研究 5（1.2.0）把结论扩展到 ArguAna（留出半集上 bge 并集融合 0.4415，
BM25 为 0.3191），并新增交叉编码器重排序阶段——而实测表明它*没有*
帮助：用 `ms-marco-MiniLM-L6-v2` 常开重排序并集 top-5 会显著损害
SciFact（0.7008 vs 0.7251，Holm 校正后 p = 0.032）和 ArguAna
（0.4316 vs 0.4415，p = 0.010），在 NFCorpus 上中性；调优后的自适应
重排序路由器大多学会不重排序。预言机重排序上限（0.7498 / 0.3735 /
0.4644）表明提升空间存在，但间隔信号抓不住它。

## 目录

- [概述](#概述)
- [架构](#架构)
- [快速开始](#快速开始)
- [核心结果（BEIR SciFact 测试集，300 条查询，阈值已冻结）](#核心结果beir-scifact-测试集300-条查询阈值已冻结)
- [真实数据基准：BEIR SciFact](#真实数据基准beir-scifact)——弱 LSA 稠密阶段
- [神经稠密基线：BEIR SciFact 上的 all-MiniLM-L6-v2](#神经稠密基线beir-scifact-上的-all-minilm-l6-v2)——强神经稠密阶段
- [跨数据集泛化、校准路由与延迟（1.1.0）](#跨数据集泛化校准路由与延迟110)——NFCorpus、bge-small-en-v1.5、校准/不确定性、迁移、性能剖析、Docker
- [第三个数据集、交叉编码器重排序、消融与 Pareto 分析（1.2.0）](#第三个数据集交叉编码器重排序消融与-pareto-分析120)——ArguAna、ms-marco-MiniLM-L6-v2 重排序器、自适应重排序路由、消融、Pareto 前沿、演示
- [合成原型（次要）](#合成原型次要)
  - [该原型实现了什么](#该原型实现了什么)
  - [评估协议](#评估协议)
  - [结果（实际运行，种子 20261228）](#结果实际运行种子-20261228)
- [项目文件、贡献与许可](#项目文件贡献与许可)

## 概述

混合搜索系统通常对每条查询都运行一个廉价的词法检索器（BM25）和一个更
昂贵的稠密检索器，再融合两者的排序。这样做简单，但即使 BM25 已经自信
且正确，也要为稠密阶段付费。替代方案——只在稠密阶段可能有帮助时才运行
它——就是*自适应路由*：逐查询地、根据一个廉价的置信度信号，决定是否从
纯 BM25 排序升级到混合融合。这笔交易是否值得，取决于三个常常被假设而非
实测的量：融合相对 BM25 实际提升多少、一个简单的路由信号能抓住其中
多少、以及稠密阶段的成本相对收益有多大。

本仓库在严格的「训练集调优 / 测试集只评估一次」协议下，直接实测这些量，
包含五项互补的研究：

| 研究 | 数据 | 稠密阶段 | 它隔离出的结论 |
|---|---|---|---|
| 1. 真实数据基准 | BEIR SciFact（5,183 篇摘要；809 条调优 / 300 条测试查询） | TF-IDF/LSA-256（弱，仅用 numpy） | 融合几乎无帮助时的路由经济学：调优后的路由器理性地关闭升级 |
| 2. 神经稠密基线 | BEIR SciFact，完全相同的协议 | `all-MiniLM-L6-v2`（384 维，精确余弦） | 融合确实有帮助时的路由经济学：调优后的路由器几乎对所有查询升级，而预言机显示更好的路由器能抓住的提升空间 |
| 3. 合成原型 | 生成语料（320 篇文档，8 个主题） | 哈希向量（仅标准库） | 精确、可验证的机制：影响力排序的倒排表、可恢复的两阶段遍历、MaxScore/WAND 式上界证书、基于证据的弃权 |
| 4. 跨数据集泛化（1.1.0） | BEIR SciFact + NFCorpus（3,633 篇文档；dev 324 条调优 / test 323 条留出） | LSA-256、MiniLM-L6-v2、bge-small-en-v1.5 | 结论能否迁移：更强的稠密模型、校准/不确定性感知路由、调优设置的跨数据集迁移、单查询延迟剖析 |
| 5. 第三个数据集 + 重排序（1.2.0） | BEIR SciFact + NFCorpus + ArguAna（8,674 篇文档；种子 703 条调优 / 703 条留出半集划分） | LSA-256、MiniLM-L6-v2、bge-small-en-v1.5，外加 `ms-marco-MiniLM-L6-v2` 交叉编码器重排序器 | 第三个领域、带自身自适应路由的第三（重排序）阶段、消融、延迟/成本 Pareto 前沿 |

贯穿全程的设计原则：

- **不在测试集上调优。** 融合权重、路由阈值和弃权阈值只在调优集上选取，
  并在留出集只评估一次之前冻结。在调优集上做出的设计选择会被如实披露。
- **成本是实测的，不是断言的。** 每个策略都同时报告确定性的成本单位
  （BM25 访问的倒排项数 + 稠密阶段打分的文档数）、质量指标和延迟，因此
  质量/成本权衡可以在同一张表里读出。升级惩罚 `lambda` 是一个明确声明
  的偏好，其敏感性分析也会报告。
- **报告不确定性。** 核心比较附有配对自助法置信区间（10,000 次重采样）；
  神经研究还附有 Holm 校正后的 p 值和配对效应量，以及在调优集内部对
  调优超参数做的 5 折交叉验证。
- **负结果和不显著结果都按实测报告**，包括自适应策略退化为「从不升级」
  或「几乎总是升级」之处，以及弃权分离度很弱之处。
- **一切都可从记录的运行中复现。** 机器可读的结果以 JSON 形式存放在
  [`results/`](results/) 中，并附生成的 Markdown 表格；图由这些 JSON
  文件渲染。数据和模型权重在运行时下载到被 git 忽略的 `data/` 目录，
  从不提交到仓库。

核心发现，简要陈述（完整表格与注意事项见下文）：

1. 使用弱 LSA 阶段时，混合融合相对 BM25 提升 +0.0027 nDCG@10（不显著，
   p = 0.58）；在 `lambda = 0.01` 时，没有任何单特征路由阈值能在调优集上
   覆盖其成本，因此调优后的路由器从不升级，以比常开融合低 64.1% 的成本
   单位达到与 BM25 相同的质量。该情形下的预言机上限也很小（9.3% 升级率
   下 +0.0135 nDCG@10）。
2. 使用 MiniLM 时，并集候选混合融合相对 BM25 提升 +0.0434 nDCG@10
   （0.7100 vs 0.6666，Holm 校正后 p < 0.001），尽管 MiniLM 单独使用并
   不胜过 BM25（0.6451 vs 0.6666，p = 0.28）——两个排序器犯的错误不同，
   这正是融合有帮助的情形。
3. 在 MiniLM 情形下，调优后的单阈值路由器对 90.7% 的测试查询升级，与
   常开融合在统计上不可区分（0.7121 vs 0.7100，p = 0.74），只节省 6.0%
   的成本单位；而预言机路由器只对 20.7% 的查询升级就达到 0.7309。
   瓶颈在路由信号，不在融合。
4. 基于词表存在性的跨域弃权在真实数据上很弱（域内覆盖率 0.9600，域外
   弃权率 0.3622），远弱于合成域外查询上的表现——按实测报告，不做更强
   的宣称。
5. 跨数据集（1.1.0）：bge-small 仅稠密在两个数据集上都胜过 BM25
   （SciFact 0.7005、NFCorpus 0.3461，BM25 为 0.6666 / 0.3091），调优的
   融合权重移至 95% 稠密；神经阶段下间隔路由在两个数据集上仍对约 90%
   的查询升级。校准路由器（Platt、折外拟合）在 SciFact × bge 上以
   72.0% 升级率达到 0.7289（与常开相比不显著），但在 NFCorpus 神经
   阶段退化为 100% 升级；留出集 ECE 为 0.012–0.087，共形 90% 增益
   区间覆盖率 0.88–0.92、宽度最高 0.89 nDCG。查询编码主导单查询
   延迟（SciFact 平均 MiniLM 32 ms / bge 94 ms，BM25 约 7–8 ms，稠密
   扫描约 2–3 ms，本机有争用）。
6. 第三个数据集与重排序（1.2.0）：ArguAna 留出半集上，bge 仅稠密
   （0.4374）与并集融合（0.4415）远超 BM25（0.3191），间隔路由反而
   *有害*（88.6% 升级率下 0.4225——未升级的查询正是 BM25 最差之处），
   迁移的间隔阈值在两个方向上都严重失败。交叉编码器重排序并集
   top-5 在此处配置下对任何数据集都没有帮助（SciFact 与 ArguAna
   显著为负，NFCorpus 中性）；调优后的重排序路由器对 0.0% / 12.4% /
   13.4% 的查询升级，与并集融合持平。在成本/质量 Pareto 前沿上，
   重排序只出现在 NFCorpus（以 +0.0001 nDCG@10）。
7. 在合成原型中，影响力排序的倒排表是最大的收益点（60 个倒排项预算下，
   5 个种子的留出集 Top-1 为 0.965 ± 0.013，而 `doc_id` 顺序为
   0.887 ± 0.025），精确上界证书能在相同准确率下减少升级次数，且在测试
   中零假阳性。

## 架构

系统有一条在线路径——先跑 BM25，仅当置信度信号表明需要时才升级到稠密
融合，（研究 5）仅当间隔信号表明需要时才进一步升级到交叉编码器
重排序——和一条离线路径：在调优集上调优融合权重与路由阈值，冻结它们，
然后对留出集只评估一次。合成原型共享同样的两阶段形态，只是用倒排项预算
和精确上界证书替代稠密扫描。

```mermaid
flowchart TD
    subgraph offline["离线：调优与评估（不在测试集上调优）"]
        TUNE["调优集<br/>SciFact 训练集 809 / NFCorpus dev 324 /<br/>ArguAna 半集 703 条查询（合成原型：dev 集）"]
        TUNE -->|"网格搜索 alpha 与 tau<br/>最大化 nDCG@10 - lambda x 升级率"| PARAMS["冻结的参数<br/>alpha、tau、弃权阈值<br/>校准路由器（Platt/等渗，OOF 拟合）<br/>重排序深度 + tau_rerank（研究 5）"]
        PARAMS --> EVAL["留出集评估，仅一次<br/>SciFact 测试集 300 / NFCorpus 测试集 323 /<br/>ArguAna 留出半集 703 条查询<br/>+ 迁移：源设置用于其他数据集"]
        EVAL --> OUT["results/*.json + 生成的 *.md<br/>图由 JSON 渲染"]
    end

    subgraph online["在线：逐查询自适应检索"]
        Q["查询"] --> BM25["阶段 1：BM25<br/>倒排索引，k1=1.2，b=0.75<br/>成本 = 访问的倒排项数"]
        BM25 --> CONF{"路由决策<br/>间隔 (s1-s2)/s1 与 tau 比较，或校准的<br/>P(融合有帮助) 与调优阈值比较"}
        CONF -->|"间隔不低于 tau：<br/>BM25 已自信"| R1["返回 BM25 排序"]
        CONF -->|"间隔低于 tau：升级"| DENSE["阶段 2：稠密扫描，精确余弦<br/>LSA-256、MiniLM-L6-v2 或 bge-small（384 维）<br/>成本 = 打分的文档数"]
        DENSE --> FUSE["融合<br/>分数混合（alpha）或 RRF（k=60）<br/>BM25 候选或并集候选"]
        FUSE --> RCONF{"重排序路由（研究 5）<br/>BM25 间隔与 tau_rerank 比较"}
        RCONF -->|"自信"| R2["返回融合排序"]
        RCONF -->|"不确定：升级"| RERANK["阶段 3：交叉编码器重排序<br/>ms-marco-MiniLM-L6-v2，top-depth 对<br/>成本 = 打分的查询-文档对数 + 实测延迟"]
        RERANK --> R3["返回重排序后的排序"]
        BM25 -.->|"已见词比例<br/>低于阈值"| ABSTAIN["弃权<br/>（域外查询）"]
    end

    PARAMS -.->|"alpha、tau"| CONF
    PARAMS -.->|"alpha"| FUSE
    PARAMS -.->|"depth, tau_rerank"| RCONF
```

组件及其位置：

| 组件 | 位置 | 作用 |
|---|---|---|
| BM25 索引、TF-IDF/LSA 索引、混合/RRF 融合、路由、预言机、自助法、错误分析、弃权 | [`beir_real.py`](beir_real.py) | 真实数据基准核心（仅用固定版本的 numpy） |
| MiniLM/bge 编码器（ONNX 或 sentence-transformers，均值/CLS 池化、指令前缀）、精确稠密索引、并集融合 | [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py) | 神经稠密阶段 |
| 神经评估协议（调优、交叉验证、显著性、报告） | [`src/efficient_adaptive_retrieval/neural_eval.py`](src/efficient_adaptive_retrieval/neural_eval.py) | 研究 2 的运行器 |
| 跨数据集运行器、迁移、嵌入缓存 | [`src/efficient_adaptive_retrieval/cross_dataset.py`](src/efficient_adaptive_retrieval/cross_dataset.py) | 研究 4 运行器（SciFact + NFCorpus）；研究 5 的 ArguAna 划分 |
| 交叉编码器重排序器（ONNX 对打分） | [`src/efficient_adaptive_retrieval/reranker.py`](src/efficient_adaptive_retrieval/reranker.py) | 阶段 3 重排序（研究 5） |
| ArguAna 组合、重排序研究、消融、Pareto、重排序器错误分析 | [`src/efficient_adaptive_retrieval/extended.py`](src/efficient_adaptive_retrieval/extended.py) | 研究 5 运行器 |
| 内置语料上的离线演示 | [`src/efficient_adaptive_retrieval/demo.py`](src/efficient_adaptive_retrieval/demo.py) | `adaptive-retrieval demo`，笔记本在 `examples/` |
| 逻辑/增益路由器、Platt/等渗校准、ECE/Brier/AUROC、共形区间 | [`src/efficient_adaptive_retrieval/calibration.py`](src/efficient_adaptive_retrieval/calibration.py) | 路由的校准/不确定性 |
| 单查询延迟剖析、机器上下文、索引内存 | [`src/efficient_adaptive_retrieval/profiling.py`](src/efficient_adaptive_retrieval/profiling.py) | 延迟/资源剖析 |
| 类型化配置、日志、统计（K 折交叉验证、Holm、效应量）、绘图、CLI | [`src/efficient_adaptive_retrieval/`](src/efficient_adaptive_retrieval/) | 可安装的包（`adaptive-retrieval` 命令） |
| 合成语料、影响力排序索引、可恢复遍历、上界证书、弃权 | [`adaptive_retrieval.py`](adaptive_retrieval.py) | 研究 3 原型（仅标准库） |
| 单命令运行器 | [`evaluate.py`](evaluate.py)、[`evaluate_real.py`](evaluate_real.py)、[`evaluate_neural.py`](evaluate_neural.py)、[`evaluate_cross_dataset.py`](evaluate_cross_dataset.py)、[`evaluate_extended.py`](evaluate_extended.py) | 复现每项研究 |
| 记录的结果与图 | [`results/`](results/) | JSON + 生成的 Markdown + PNG 图 |
| 测试（121 个，无需网络或模型下载） | [`tests/`](tests/) | 机制、确定性与协议检查 |

仓库布局：

```text
efficient-adaptive-retrieval/
├── README.md                  # 本文件（英文 + 完整中文翻译）
├── CHANGELOG.md               # 版本历史（当前：1.2.0）
├── Dockerfile                 # 可复现镜像；默认 CMD 运行离线测试
├── CONTRIBUTING.md            # 环境搭建、检查、评估协议规则
├── LICENSE                    # MIT
├── Makefile                   # test / demo / synthetic / beir / neural / cross / extended / figures / docker
├── pyproject.toml             # 包元数据、可选依赖、CLI 入口
├── requirements.txt           # 记录运行所用的固定版本 numpy
├── config.example.toml        # 实验配置（默认值 = 记录的运行）
├── adaptive_retrieval.py      # 合成原型（研究 3）
├── beir_real.py               # BEIR 加载、BM25、LSA、融合、路由（研究 1）
├── evaluate.py                # 合成评估运行器
├── evaluate_real.py           # BEIR SciFact + LSA 运行器
├── evaluate_neural.py         # BEIR SciFact + MiniLM 运行器（研究 2）
├── evaluate_cross_dataset.py  # SciFact+NFCorpus、校准路由（研究 4）
├── evaluate_extended.py       # +ArguAna、重排序、消融、Pareto（研究 5）
├── docs/reproducibility.md    # 命令、协议不变量、确定性
├── examples/demo.ipynb        # 离线演示 + 记录结果查看
├── src/efficient_adaptive_retrieval/
│   ├── cli.py                 # adaptive-retrieval {info,demo,synthetic,beir,neural,cross,extended,figures}
│   ├── config.py              # 类型化的实验/神经配置
│   ├── dense.py               # MiniLM/bge 编码器、精确索引、并集融合
│   ├── cross_dataset.py       # 研究 4：NFCorpus、迁移、嵌入缓存；ArguAna 划分
│   ├── reranker.py            # 交叉编码器重排序阶段（研究 5）
│   ├── extended.py            # 研究 5：ArguAna、重排序、消融、Pareto
│   ├── demo.py                # 内置语料上的离线演示
│   ├── calibration.py         # 校准路由、共形不确定性
│   ├── profiling.py           # 单查询延迟剖析
│   ├── neural_eval.py         # 神经研究协议与报告
│   ├── stats.py               # K 折交叉验证、Holm 校正、效应量
│   ├── figures.py             # 由结果 JSON 渲染 results/figures/*.png
│   └── logging_utils.py       # 结构化日志
├── tests/                     # 121 个测试，离线运行
├── results/                   # 记录的 JSON + Markdown 表格 + figures/
└── data/                      # 运行时下载，git 忽略，从不提交
```

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"        # 包、测试、绘图
.venv/bin/pip install -e ".[neural-onnx]"        # 经 ONNX 使用 MiniLM/bge/重排序器（无需 PyTorch）
# 或：.venv/bin/pip install -e ".[neural]"       # 经 sentence-transformers 使用 MiniLM

make test          # 121 个测试，无需网络或模型下载
make demo          # 内置语料上的离线演示（无需下载）
make beir          # BEIR SciFact，LSA 稠密阶段   -> results/beir_scifact.*
make neural        # BEIR SciFact，MiniLM 稠密阶段 -> results/beir_scifact_neural.*
make cross         # SciFact+NFCorpus，LSA/MiniLM/bge、校准路由、剖析
                   #   -> results/beir_cross_dataset.*（嵌入缓存在 data/）
make extended      # 研究 5：+ArguAna、重排序、消融、Pareto
                   #   -> results/beir_extended.*（对打分缓存在 data/）
make synthetic     # 合成原型                     -> results/results.*
make figures       # 由结果 JSON 渲染 results/figures/*.png
```

等价地，安装后的 CLI 是
`adaptive-retrieval {info,demo,synthetic,beir,neural,cross,extended,figures}`
（可用 `--config config.toml`，见 [`config.example.toml`](config.example.toml)），
扁平脚本 `evaluate.py` / `evaluate_real.py` / `evaluate_neural.py` /
`evaluate_cross_dataset.py` / `evaluate_extended.py` 也可以直接运行。
完整命令列表与协议不变量见 [`docs/reproducibility.md`](docs/reproducibility.md)，
演示与记录结果查看的笔记本版本见 [`examples/demo.ipynb`](examples/demo.ipynb)。
BEIR 数据和模型权重在运行时
下载到被 git 忽略的 `data/` 目录，从不提交到仓库。

Docker（无需本地 Python 环境；默认命令运行离线测试）：

```bash
docker build -t efficient-adaptive-retrieval .
docker run --rm efficient-adaptive-retrieval                 # 121 个离线测试
docker run --rm -v "$PWD/results:/app/results" \
    efficient-adaptive-retrieval adaptive-retrieval extended  # 研究 5（下载数据/模型）
```

## 核心结果（BEIR SciFact 测试集，300 条查询，阈值已冻结）

| Policy | Dense stage | nDCG@10 | Recall@10 | Recall@100 | Dense stage used | Mean cost units |
|---|---|---|---|---|---|---|
| BM25 only | — | 0.6666 | 0.7866 | 0.8826 | 0.0% | 2906.4 |
| Dense only | LSA-256 | 0.4767 | 0.6371 | 0.8893 | 100.0% | 5183.0 |
| Blend fusion (alpha=0.75) | LSA-256 | 0.6693 | 0.7981 | 0.8826 | 100.0% | 8089.4 |
| Adaptive routing | LSA-256 | 0.6666 | 0.7866 | 0.8826 | 0.0% | 2906.4 |
| Oracle routing (upper bound) | LSA-256 | 0.6801 | 0.8048 | 0.8826 | 9.3% | 3390.1 |
| Dense only | MiniLM-L6-v2 | 0.6451 | 0.7833 | 0.9250 | 100.0% | 5183.0 |
| RRF fusion | MiniLM-L6-v2 | 0.6883 | 0.8119 | 0.9577 | 100.0% | 8089.4 |
| Union blend fusion (alpha=0.30) | MiniLM-L6-v2 | 0.7100 | 0.8189 | 0.9383 | 100.0% | 8089.4 |
| Adaptive routing | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 90.7% | 7605.6 |
| Oracle routing (upper bound) | MiniLM-L6-v2 | 0.7309 | 0.8389 | 0.8950 | 20.7% | 3977.5 |
| Dense only | bge-small-en-v1.5 | 0.7005 | 0.8279 | 0.9500 | 100.0% | 5183.0 |
| Union blend fusion (alpha=0.05) | bge-small-en-v1.5 | 0.7251 | 0.8512 | 0.9500 | 100.0% | 8089.4 |
| Adaptive routing | bge-small-en-v1.5 | 0.7272 | 0.8546 | 0.9500 | 90.7% | 7605.6 |
| Calibrated router (Platt) | bge-small-en-v1.5 | 0.7289 | 0.8512 | 0.9533 | 72.0% | 6638.1 |
| Oracle routing (upper bound) | bge-small-en-v1.5 | 0.7726 | 0.8779 | 0.9117 | 25.3% | 4219.4 |
| Union + cross-encoder rerank top-5, always (1.2.0) | bge + ms-marco-MiniLM-L6-v2 | 0.7008 | 0.8512 | 0.9500 | 100.0% reranked | 8089.4 + 5 pairs |
| Union + adaptive rerank routing (1.2.0) | bge + ms-marco-MiniLM-L6-v2 | 0.7251 | 0.8512 | 0.9500 | 0.0% reranked | 8089.4 + 0 pairs |

成本单位是确定性的操作计数（BM25 访问的倒排项数 + 稠密阶段打分的文档数），
定义见方法一节；它们不是 FLOPs，也不包含查询编码成本（编码成本在神经
一节中单独报告）。预言机行逐查询使用了标签，是路由的上界，不是可部署的
系统。

![各策略与稠密阶段的成本 vs 质量](results/figures/cost_vs_ndcg.png)

*图 1 —— SciFact 测试集上的成本 vs 质量，数据来自
`results/beir_scifact.json` 与 `results/beir_scifact_neural.json`
（用 `make figures` 重新生成）。BM25 与自适应-LSA 重合，因为调优后的 LSA
路由器从不升级。*

![MiniLM 阶段各策略相对 BM25 的配对自助法差异](results/figures/bootstrap_diffs_neural.png)

*图 2 —— nDCG@10 相对 BM25 的平均差异及 95% 配对自助法置信区间
（对测试查询重采样 10,000 次，种子 0），MiniLM 阶段。*

## 真实数据基准：BEIR SciFact

### 数据与许可

- **语料/查询：** BEIR SciFact——5,183 篇科学摘要，1,109 条论断查询。
  运行时从 BEIR 官方分发地址下载
  （`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`，
  记录运行中的 sha256 为 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`）；
  数据**不提交**到本仓库（`data/` 被 git 忽略）。
- **域外来源：** BEIR NFCorpus 查询（营养/医学）在 SciFact 语料上检索，
  作为真实的跨域域外（OOS）查询（`nfcorpus.zip`，sha256 为
  `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`）。
- **许可——复用前请阅读。** 这些数据集没有一份干净统一的许可。BEIR 论文
  将 SciFact 列为 CC BY-NC 2.0；上游 SciFact
  （https://github.com/allenai/scifact）以 CC BY 4.0 发布论断/标注，摘要
  经 Semantic Scholar S2ORC 以 ODC-By 1.0 发布；Hugging Face 的 BEIR
  数据卡将该副本标注为 CC BY-SA 4.0。NFCorpus 在 BEIR/Hugging Face 中
  标注为 CC BY-SA 4.0，而其原始站点声明可免费用于学术目的。由于这些
  声明互相冲突，本仓库不分发任何数据、从上游 BEIR 主机下载，除非你向上游
  核实条款，否则应将其视为研究/非商业用途。

### 协议（不在测试集上调优）

- SciFact 没有 BEIR dev 集，因此**调优集是 BEIR 训练集 qrels（809 条
  查询）**，**留出测试集是 BEIR 测试集 qrels（300 条查询）**，用冻结的
  超参数只评估一次。
- 只在调优集上调优：混合权重 `alpha = 0.75`、路由阈值 `tau`、弃权阈值
  （后者还使用 NFCorpus dev 查询 324 条作为域外样本；然后在 NFCorpus
  测试查询 323 条和 SciFact 测试覆盖率上评估弃权）。
- 同样只在调优集上做出并在此披露的设计选择：去除停用词（倒排项减少约
  5 倍，nDCG 无损失）、LSA 维度 256（128 和 512 在调优集混合 nDCG 上
  更差）、用分数混合融合而非等权 RRF（RRF 在下文作为基线报告）、以及用
  已见词比例作为弃权分数（调优集平衡准确率 0.666，而 BM25 证据比为
  0.622）。

### 方法

全部实现于 [`beir_real.py`](beir_real.py)；唯一依赖是固定版本的 numpy
（`requirements.txt`）。没有神经嵌入模型、没有外部 API、没有学习型路由器。

- **BM25**：在此自建的倒排索引（k1 = 1.2，b = 0.75，小型英文停用词表，
  标题 + 摘要文本）。
- **稠密（Dense）** = TF-IDF（次线性 tf，min_df = 2，18,698 个词）+
  截断 SVD 到 256 维（随机化 SVD，固定种子 0，2 次幂迭代），在全语料上
  计算余弦相似度。这是 LSA，不是 Transformer 嵌入；它相对 BM25 的弱势
  本身就是结果的一部分。
- **混合分数融合（Hybrid blend fusion）** = `alpha * (bm25 / top_bm25) +
  (1 - alpha) * max(dense_cosine, 0)`，在 BM25 top-100 候选集上计算。
- **混合 RRF** = BM25 top-100 与稠密 top-100 的倒数排名融合（k = 60），
  作为标准基线。
- **自适应路由** = 先跑 BM25；仅当置信度特征低于调优阈值时才升级到混合
  融合（主要特征：归一化 top-1 间隔 `(s1 - s2) / s1`）。阈值通过在调优集
  上最大化 `nDCG@10 - lambda * escalation_rate` 选取，其中
  `lambda = 0.01`；下文报告对 lambda 的敏感性。
- **预言机路由** = 逐查询地，在 BM25 / 混合融合中取标签下 nDCG@10 更高
  者。这是这两个排序器之间路由的上界，不是可部署的系统。
- **成本单位**是确定性的操作计数：BM25 访问的倒排项数 + 稠密阶段打分的
  文档数（每次稠密扫描 5,183）。它们不是 FLOPs，两项也不是等成本操作；
  延迟单独报告。这里的 BM25 是纯 Python、稠密打分用 numpy，因此延迟
  比较的是这些实现，而不是抽象意义上的算法。
- **弃权**分数 = 查询中不同词出现在语料词表中的比例；低于调优阈值则弃权。

### 结果（留出 SciFact 测试集，300 条查询，阈值已冻结）

完整的机器可读输出：[`results/beir_scifact.json`](results/beir_scifact.json)；
生成的表格：[`results/beir_scifact.md`](results/beir_scifact.md)。

| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | Dense stage used | Mean cost units | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25_only | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| dense_lsa_only | 0.4767 | 0.6371 | 0.8893 | 0.3200 | 0.4345 | 0.0% | 5183.0 | 2.39 | 2.18 |
| hybrid_rrf | 0.5770 | 0.7489 | 0.9217 | 0.4267 | 0.5335 | 0.0% | 8089.4 | 11.09 | 50.77 |
| always_fusion_blend_a=0.75 | 0.6693 | 0.7981 | 0.8826 | 0.5367 | 0.6346 | 0.0% | 8089.4 | 11.09 | 50.77 |
| adaptive_margin_tau=0.0002 | 0.6666 | 0.7866 | 0.8826 | 0.5467 | 0.6355 | 0.0% | 2906.4 | 8.71 | 39.33 |
| oracle_routing_upper_bound | 0.6801 | 0.8048 | 0.8826 | 0.5567 | 0.6471 | 9.3% | 3390.1 | 8.85 | 39.33 |

诚实地解读这张表：

1. **调优后的自适应策略从不升级**（tau = 0.0002，即从不升级的网格点）。
   在 `lambda = 0.01` 时——即把「对每条查询都升级」估值为 0.01 nDCG——
   调优集上没有任何路由阈值能覆盖其成本，尝试的五个路由特征无一例外
   （消融见下文）。因此它以比常开融合**低 64.1% 的成本单位**
   （2,906 vs 8,089）、比常开稠密低 43.9% 的成本达到与 BM25 相同的质量，
   代价是放弃 +0.0027 nDCG@10 的融合收益。
2. **该融合收益不具统计显著性**（见下文），且**预言机上限很小**：BM25 与
   混合融合之间的完美逐查询路由只会增加 +0.0135 nDCG@10，且只对 9.3%
   的查询升级。瓶颈是稠密阶段的质量及其与 BM25 的重叠，而不仅仅是路由
   信号。
3. **等权 RRF 在这里是差的混合方式**（0.5770）：它过分激进地提升了弱得
   多的 LSA 排序，尽管它的 Recall@100 最好（0.9217）。当排序器质量如此
   不对称时，BM25 权重占优的分数混合才是正确的混合形式。
4. **对 lambda 的敏感性（调优集）：** lambda = 0–0.002 选取 tau = 0.544
   （90% 升级率，训练集 nDCG@10 0.6735）；lambda = 0.005 选取
   tau = 0.083（30% 升级率，0.6716）；lambda >= 0.01 选取从不升级
   （0.6698）。描述性地看测试集（未用于选取），tau = 0.02 对 8.0% 的
   查询升级，nDCG@10 为 0.6690、成本 3,321 单位——接近常开融合的质量
   （0.6693）而成本低 59%——但该工作点不是调优协议选中的那一个，在此
   仅作为 Pareto 观察报告。

### 统计显著性（对测试查询的配对自助法）

10,000 次重采样，种子 0。各策略 nDCG@10 的 95% 置信区间：BM25 0.6666
[0.6209, 0.7125]；稠密 0.4767 [0.4306, 0.5227]；RRF 0.5770
[0.5313, 0.6220]；混合融合 0.6693 [0.6242, 0.7136]；自适应 = BM25；
预言机 0.6801 [0.6351, 0.7247]。

| Comparison (nDCG@10) | Mean diff | 95% CI | p |
|---|---|---|---|
| fusion_minus_bm25 | +0.0027 | [-0.0070, +0.0121] | 0.5768 |
| adaptive_minus_fusion | -0.0027 | [-0.0121, +0.0070] | 0.5768 |
| dense_minus_bm25 | -0.1899 | [-0.2338, -0.1457] | 0.0000 |
| rrf_minus_bm25 | -0.0896 | [-0.1238, -0.0566] | 0.0000 |
| oracle_minus_bm25 | +0.0135 | [+0.0076, +0.0203] | 0.0000 |

### 路由特征消融（阈值在训练集调优，冻结后用于测试集）

| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |
|---|---|---|---|---|---|
| margin | 0.0002 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| evidence | 0.2178 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| seen_fraction | 0.3333 | 0.0% | 0.6666 | 0.0% | 2906.4 |
| neg_query_len | -24.0000 | 0.0% | 0.6666 | 0.3% | 2923.7 |
| margin_x_evidence | 0.0001 | 0.0% | 0.6666 | 0.0% | 2906.4 |

在 lambda = 0.01 时，没有任何单一标量置信度特征能让升级在调优集上覆盖
成本。这是关于这个稠密阶段和这个成本惩罚的结论，而不是关于自适应路由
的一般结论。

### 错误分析（留出测试集）

BM25 失败类别（最佳相关文档的位置；互斥）：

| Category | Queries | Rate |
|---|---|---|
| success@1 | 164 | 54.7% |
| relevant_top10_not_top1 | 79 | 26.3% |
| relevant_top100_not_top10 | 24 | 8.0% |
| no_relevant_top100 | 33 | 11.0% |

逐查询看混合融合 vs BM25：帮助 28 条、伤害 16 条、中性 256 条（共 300 条）。
33 条候选生成失败（BM25 top-100 中无相关文档）中，没有一条在稠密 top-10
中有相关文档，因此用这个 LSA 阶段扩大候选集救不了它们；融合收益来自
BM25 候选集内部的重排序。最大的可挽回部分是排序而非召回：26.3% 的查询
已经在 top-10 中有相关文档，只是不在第 1 位。

### 弃权（跨域域外）

已见词比例阈值 0.8182，在 SciFact 训练集 + NFCorpus dev 集上调优
（平衡准确率 0.6663）。留出集上：**域内覆盖率 0.9600**（SciFact 测试集）
和**域外弃权率 0.3622**（NFCorpus 测试集）。这是弱分离：域内和域外查询
的已见词比例中位数都是 1.0000，因为 NFCorpus 的营养/医学词汇大多存在于
科学摘要中。词汇重叠的跨域域外比下文的合成域外难得多，词表存在性分数
不足以应对。按实测报告；不做更强的宣称。

### 真实数据研究的局限

- 一个基准（SciFact）、一个语料规模（5,183 篇文档）、二值相关性、每条
  查询约 1.1 篇相关文档。结果未必能迁移到更大的语料、分级相关性或神经
  稠密检索器——在那些情形下稠密阶段相对 BM25 通常强得多，路由经济学
  也不同。
- 稠密阶段是 LSA，之所以选它，是因为它只需固定版本的 numpy、无需下载
  模型即可复现。按现代标准它是一个弱稠密基线（nDCG@10 0.4767 vs BM25
  0.6666）。
- 混合融合只重排序 BM25 top-100；纯稠密候选无法进入。RRF（可以进入）
  作为对照报告。
- 成本单位把倒排项访问和稠密点积混作等价单位；延迟依赖实现（纯 Python
  BM25 vs numpy 稠密）和机器。记录的完整运行耗时 95.3 秒墙钟时间，包括
  建索引和 10,000 次重采样的自助法。
- 路由效用 lambda 是一个声明的偏好，不是实测价格；敏感性分析表明选中的
  策略会随它翻转。

### 复现（一条命令）

```bash
pip install -r requirements.txt   # numpy==1.26.4（固定版本）
python3 evaluate_real.py          # 若缺失则下载 BEIR 数据到 data/，
                                  # 在训练集调优，测试集只评估一次，
                                  # 写出 results/beir_scifact.{json,md}
python3 -m pytest tests/ -q       # 121 个测试（含包/CLI/神经/校准/重排序机制）
```

种子固定（LSA 随机化 SVD 种子 0；自助法种子 0）。确定性量（指标、成本
单位、阈值）可精确复现；延迟随机器变化。

### 布局（真实数据部分）

- `src/efficient_adaptive_retrieval/` —— 可安装的包：类型化配置
  （`config.py`）、日志（`logging_utils.py`）、统计（`stats.py`：K 折
  交叉验证、Holm 校正、配对效应量）、稠密编码器（`dense.py`：经 ONNX 或
  sentence-transformers 的 MiniLM、精确搜索、并集融合）、神经评估
  （`neural_eval.py`）、绘图（`figures.py`）和 `adaptive-retrieval` CLI
  （`cli.py`）。
- `evaluate_neural.py` —— 神经基线运行（MiniLM），一条命令。
- `beir_real.py` —— BEIR 下载/加载器、BM25 索引、TF-IDF/LSA 稠密索引、
  混合/RRF 融合、自适应 + 预言机路由、指标、配对自助法、错误分析、
  弃权阈值调优。
- `evaluate_real.py` —— 上述协议作为一次可复现的运行。
- `tests/test_beir_real.py` —— 加载器、BM25/LSA、融合、路由、预言机、
  自助法确定性、错误分析与消融机制测试。
- `results/beir_scifact.json` / `results/beir_scifact.md` —— 记录的运行。

## 神经稠密基线：BEIR SciFact 上的 all-MiniLM-L6-v2

上文的 LSA 阶段是故意做弱的。本节用一个现代句子嵌入模型重复完全相同的
协议，这会定性地改变路由经济学。完整的机器可读输出：
[`results/beir_scifact_neural.json`](results/beir_scifact_neural.json)；
生成的表格：[`results/beir_scifact_neural.md`](results/beir_scifact_neural.md)。

### 模型与后端（精确出处）

- **模型：** `sentence-transformers/all-MiniLM-L6-v2`（Apache-2.0），
  固定版本 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`，384 维嵌入，
  最大序列长度 256 个 token（更长的摘要会被截断；语料平均长度约 215 个
  词，因此截断只影响少数文档）。
- **记录的后端：** 同一模型仓库中附带的 `onnx/model.onnx` 导出文件
  （文件 sha256 记录在结果 JSON 中），用 ONNX Runtime 运行；注意力掩码
  平均池化和 L2 归一化——该模型公布的池化配置——实现于
  [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py)。
  这样避免了数 GB 的 PyTorch 安装。sentence-transformers 库作为可互换
  后端受支持（`pip install -e ".[neural]"`，然后
  `evaluate_neural.py --backend sentence-transformers`）；它**不是**产生
  记录数字的后端，后端之间可能存在小的数值差异。
- **搜索：** 对全部 5,183 篇文档做精确暴力余弦，与 LSA 协议一致（没有
  近似索引，因此召回差异是模型差异，不是 ANN 伪影）。
- **融合变体：** BM25 候选混合（如 LSA 研究）、*并集候选*混合（纯稠密
  文档可以进入融合排序）和等权 RRF。混合权重 alpha 只在调优集上以 0.05
  步长在 0.00–1.00 上网格搜索；两种混合都选中 alpha = 0.30（即稠密分数
  占 70% 权重——与 LSA 阶段选中 alpha = 0.75 的不对称方向相反）。
- **自适应路由：** 当归一化 BM25 top-1 间隔低于 tau 时，从 BM25 升级到
  并集融合，tau 在调优集上以 lambda = 0.01 调优（tau = 0.5438）。
  预言机逐查询用标签在 BM25 与并集融合之间选择。

### 结果与解读

留出测试集结果见上文核心结果表。诚实地解读：

1. **MiniLM 单独使用在 SciFact 上不胜过 BM25**（0.6451 vs 0.6666；
   差异 -0.0215，95% CI [-0.0614, +0.0179]，p = 0.28）。它的
   Recall@100 更高（0.9250 vs 0.8826），候选生成失败更少（top-100 中
   无相关文档的查询 22 条 vs 33 条），但 top-1 精确率更低
   （Success@1 0.5033 vs 0.5467）。两个排序器犯的错误不同，这正是融合
   有帮助的情形。
2. **收益在融合。** 并集混合达到 0.7100（相对 BM25 +0.0434，Holm 校正
   后 p < 0.001，配对 Cohen's d = +0.23），并胜过 BM25 候选混合
   （0.7081）和 RRF（0.6883，Holm 校正后相对 BM25 不显著，p = 0.19）。
   逐查询看，并集融合帮助 62 条、伤害 23 条、中性 215 条；BM25 的 33 条
   候选生成失败中有 15 条在稠密 top-10 中有相关文档，因此候选集扩大——
   在 LSA 阶段不可能——现在开始贡献收益。
3. **调优后的路由器几乎对所有查询升级**（测试查询的 90.7%，调优集上
   90.0%），因为融合收益相对 lambda = 0.01 很大。它相对常开并集融合
   只节省 6.0% 的成本单位（7,606 vs 8,089），其测试 nDCG@10（0.7121）
   与常开融合在统计上不可区分（差异 +0.0021，p = 0.74）。在
   lambda = 0.02 / 0.05 时，调优集选取 70% / 60% 升级率（训练集
   nDCG@10 0.7180 / 0.7157，而 90% 时为 0.7202）。
4. **路由提升空间依然很大。** 预言机只对 20.7% 的查询升级就达到 0.7309
   （3,978 成本单位）。单一 BM25 间隔阈值识别不出 BM25 已经够用的查询；
   路由特征消融（所有阈值在训练集调优、冻结后用于测试集）对证据、已见词
   比例、查询长度和间隔 x 证据显示了同样的模式，尽管间隔 x 证据在测试
   集上描述性地以 70.0% 升级率达到 0.7119——作为消融观察报告，而不是
   选中的策略。
5. **超参数在交叉验证下稳定。** 在调优集内部的 5 折交叉验证中（每折重新
   调优 alpha 和 tau），留出折 nDCG@10 为：并集融合 0.7192 +/- 0.0328、
   自适应路由 0.7180 +/- 0.0327、BM25 0.6698 +/- 0.0379；调优的 alpha
   为 0.29 +/- 0.02，调优的 tau 为 0.45 +/- 0.09（升级率
   80.9% +/- 10.1%）。

![Lambda 敏感性](results/figures/lambda_sensitivity.png)

*图 3 —— 调优升级率 vs 成本惩罚 lambda（调优集），两个稠密阶段。LSA
路由器在 lambda = 0.01 时完全关闭；MiniLM 路由器在 lambda = 0.05 时仍
对 60% 的查询升级。*

![失败类别](results/figures/error_categories.png)

*图 4 —— 测试集上 BM25 vs MiniLM 稠密的最佳相关文档位置。MiniLM 在候选
生成上失败更少（`no_relevant_top100`：7.3% vs 11.0%），在 top-1 排序上
失败更多（`success@1`：50.3% vs 54.7%）。*

### 计时（记录的运行，本机）

语料编码在共享 CPU 上耗时 880.2 秒墙钟时间（169.8 ms/文档，批摊销，批
大小 64）；查询编码 20.9 ms/查询、稠密扫描 2.3 ms/查询，均为测试集上的
批摊销；BM25 平均 13.3 ms（p95 65.2 ms，纯 Python）。这些延迟描述的是
这些实现在这台机器上的表现，而不是抽象意义上的算法，且上文的确定性成本
单位不包含编码。任何部署比较都必须给稠密阶段加上查询编码成本、给两个
阶段都加上建索引成本。

### 神经研究的局限

- 一个小基准（5,183 篇文档，二值相关性，每条查询约 1.1 篇相关文档）和
  一个嵌入模型，其选择是出于规模和许可清晰，而非最先进的质量。更大或
  领域调优的检索器、分级相关性，或更大的语料（在那里 ANN 索引会改变
  稠密阶段成本）都可能改变每一个结论。
- 全程使用精确搜索；在更大的语料规模下，稠密成本模型（每打分一篇文档
  一个单位）需要一个此处未测量的 ANN 召回/延迟权衡。
- 本研究中的路由器是 BM25 置信度上的单一标量阈值。下面的研究 4 在两个
  数据集上测试了学习型校准路由器；它只抓到预言机提升空间的一小部分，
  且不可靠。
- 稠密阶段将摘要截断在 256 个 token，而 BM25 看到全文；这种不对称是
  被测系统的一部分。

## 跨数据集泛化、校准路由与延迟（1.1.0）

研究 1–2 只在 SciFact 上调优与测试，使用一个神经模型和单阈值路由器。
研究 4（1.1.0 新增）问的是：这些结论能否迁移。完整机器可读输出：
[`results/beir_cross_dataset.json`](results/beir_cross_dataset.json)；
生成的表格：[`results/beir_cross_dataset.md`](results/beir_cross_dataset.md)。
用 `make cross` / `adaptive-retrieval cross` /
`python3 evaluate_cross_dataset.py` 复现。

### 设计

- **第二个数据集。** BEIR NFCorpus——3,633 篇营养/医学文档，分级相关性
  （dev/test qrels 为 1–2 级；nDCG 使用增益 `2^rel - 1`，与 SciFact
  同一实现，而 SciFact 相关性为二值，增益约定不影响结果）。调优集为
  BEIR **dev** qrels（324 条查询）；留出测试集为 BEIR **test** qrels
  （323 条查询），冻结设置后只评估一次——与 SciFact（训练集 809 →
  测试集 300）同一协议。NFCorpus 比 SciFact 稠密得多：每条测试查询约
  38 篇判定相关文档，SciFact 约 1.1 篇，因此 Recall@10 结构性偏低
  （约 0.15），不可跨数据集比较。数据集许可说明见上文真实数据一节；
  本仓库不重新分发任何数据。
- **两个数据集上各三个稠密阶段**，全程使用并集候选混合融合（alpha
  网格 0.00–1.00、步长 0.05，每个组合在调优集上调优）：TF-IDF/LSA-256、
  `all-MiniLM-L6-v2`，以及更强的 **`BAAI/bge-small-en-v1.5`**（MIT
  许可、384 维、固定版本 `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`、
  模型仓库的 ONNX 导出、按其发布的 `1_Pooling/config.json` 使用
  **CLS 池化**、仅对查询应用模型卡的查询指令前缀
  `"Represent this sentence for searching relevant passages: "`）。
  两个神经模型都使用与记录的 MiniLM 运行相同的 256 token 截断预算
  （bge 支持 512；该上限是可比性选择，在此明示）。全程精确余弦搜索。
  嵌入缓存在 `data/embedding-cache/`（git 忽略），带模型版本/池化/
  前缀/编码时间元数据，重跑无需重新编码；复用前按请求的文档/查询
  id 列表校验缓存。
- **校准路由。** 一个逻辑回归路由器（numpy、L2 正则、确定性）用稠密
  阶段运行*之前*可得的六个特征预测
  `P(并集融合 nDCG@10 > BM25 nDCG@10)`：BM25 间隔、证据、已见词
  比例、log 查询长度、log BM25 最高分、log 访问倒排项数。Platt 与
  等渗校准器、概率阈值（按同一效用
  `nDCG@10 - lambda * 升级率` 选择，lambda = 0.01）以及分拆共形残差
  分位数，全部在**调优集内部的 5 折折外（out-of-fold）预测**上拟合；
  然后路由器在完整调优集上重拟合，冻结的流水线在留出集上只评估
  一次。一个预测带符号 nDCG 增益的岭回归器支持期望效用路由（当预测
  增益超过 lambda 时升级）与共形增益区间。实现：
  [`calibration.py`](src/efficient_adaptive_retrieval/calibration.py)。
- **迁移。** 每个数据集调优得到的 alpha、tau 与校准路由器**原样**
  应用到另一数据集的测试集（同一稠密阶段），并与本机调优设置比较。
- **延迟剖析。** 留出测试查询上的单查询（batch = 1）逐阶段与端到端
  延迟（丢弃预热），另单独报告批量摊销编码吞吐、索引构建时间与索引
  内存，并附机器上下文。实现：
  [`profiling.py`](src/efficient_adaptive_retrieval/profiling.py)。

### 结果：SciFact（留出测试集，300 条查询）

| 策略 | 稠密阶段 | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | 升级率 | 平均成本单位 |
|---|---|---|---|---|---|---|---|
| 仅 BM25 | — | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| 仅稠密 | LSA-256 | 0.4767 | 0.6371 | 0.8893 | 0.4345 | 100.0% | 5183.0 |
| 并集融合 (alpha=0.75) | LSA-256 | 0.6693 | 0.7981 | 0.8826 | 0.6346 | 100.0% | 8089.4 |
| 自适应（间隔阈值） | LSA-256 | 0.6666 | 0.7866 | 0.8826 | 0.6355 | 0.0% | 2906.4 |
| 校准路由器（Platt） | LSA-256 | 0.6679 | 0.7866 | 0.8826 | 0.6373 | 5.3% | 3182.8 |
| 增益路由器（λ） | LSA-256 | 0.6685 | 0.7866 | 0.8826 | 0.6379 | 24.3% | 4167.6 |
| 预言机（上界） | LSA-256 | 0.6801 | 0.8048 | 0.8826 | 0.6471 | 9.3% | 3390.1 |
| 仅稠密 | MiniLM-L6-v2 | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 100.0% | 5183.0 |
| 并集融合 (alpha=0.30) | MiniLM-L6-v2 | 0.7100 | 0.8189 | 0.9383 | 0.6793 | 100.0% | 8089.4 |
| 自适应（间隔阈值） | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 90.7% | 7605.6 |
| 校准路由器（Platt） | MiniLM-L6-v2 | 0.7121 | 0.8222 | 0.9417 | 0.6810 | 85.7% | 7346.5 |
| 增益路由器（λ） | MiniLM-L6-v2 | 0.7116 | 0.8222 | 0.9450 | 0.6809 | 79.3% | 7018.2 |
| 预言机（上界） | MiniLM-L6-v2 | 0.7309 | 0.8389 | 0.8950 | 0.7004 | 20.7% | 3977.5 |
| 仅稠密 | bge-small-en-v1.5 | 0.7005 | 0.8279 | 0.9500 | 0.6669 | 100.0% | 5183.0 |
| 并集融合 (alpha=0.05) | bge-small-en-v1.5 | 0.7251 | 0.8512 | 0.9500 | 0.6920 | 100.0% | 8089.4 |
| 自适应（间隔阈值） | bge-small-en-v1.5 | 0.7272 | 0.8546 | 0.9500 | 0.6937 | 90.7% | 7605.6 |
| 校准路由器（Platt） | bge-small-en-v1.5 | 0.7289 | 0.8512 | 0.9533 | 0.6972 | 72.0% | 6638.1 |
| 增益路由器（λ） | bge-small-en-v1.5 | 0.7293 | 0.8546 | 0.9533 | 0.6964 | 83.0% | 7208.3 |
| 预言机（上界） | bge-small-en-v1.5 | 0.7726 | 0.8779 | 0.9117 | 0.7456 | 25.3% | 4219.4 |

### 结果：NFCorpus（留出测试集，323 条查询）

| 策略 | 稠密阶段 | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | 升级率 | 平均成本单位 |
|---|---|---|---|---|---|---|---|
| 仅 BM25 | — | 0.3091 | 0.1518 | 0.2328 | 0.5141 | 0.0% | 521.4 |
| 仅稠密 | LSA-256 | 0.2865 | 0.1439 | 0.2864 | 0.4479 | 100.0% | 3633.0 |
| 并集融合 (alpha=0.65) | LSA-256 | 0.3320 | 0.1699 | 0.2856 | 0.5284 | 100.0% | 4154.4 |
| 自适应（间隔阈值） | LSA-256 | 0.3275 | 0.1661 | 0.2779 | 0.5272 | 90.1% | 3794.5 |
| 校准路由器（Platt） | LSA-256 | 0.3251 | 0.1662 | 0.2817 | 0.5242 | 56.7% | 2579.7 |
| 增益路由器（λ） | LSA-256 | 0.3220 | 0.1630 | 0.2829 | 0.5232 | 51.7% | 2399.8 |
| 预言机（上界） | LSA-256 | 0.3386 | 0.1724 | 0.2666 | 0.5407 | 30.7% | 1634.9 |
| 仅稠密 | MiniLM-L6-v2 | 0.3173 | 0.1550 | 0.3115 | 0.5077 | 100.0% | 3633.0 |
| 并集融合 (alpha=0.15) | MiniLM-L6-v2 | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| 自适应（间隔阈值） | MiniLM-L6-v2 | 0.3392 | 0.1662 | 0.3115 | 0.5419 | 90.1% | 3794.5 |
| 校准路由器（Platt） | MiniLM-L6-v2 | 0.3443 | 0.1667 | 0.3168 | 0.5411 | 100.0% | 4154.4 |
| 增益路由器（λ） | MiniLM-L6-v2 | 0.3392 | 0.1642 | 0.3106 | 0.5325 | 90.4% | 3805.7 |
| 预言机（上界） | MiniLM-L6-v2 | 0.3755 | 0.1833 | 0.2863 | 0.5824 | 40.2% | 1983.6 |
| 仅稠密 | bge-small-en-v1.5 | 0.3461 | 0.1628 | 0.2967 | 0.5364 | 100.0% | 3633.0 |
| 并集融合 (alpha=0.05) | bge-small-en-v1.5 | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| 自适应（间隔阈值） | bge-small-en-v1.5 | 0.3549 | 0.1694 | 0.2923 | 0.5597 | 90.1% | 3794.5 |
| 校准路由器（Platt） | bge-small-en-v1.5 | 0.3596 | 0.1691 | 0.2967 | 0.5584 | 100.0% | 4154.4 |
| 增益路由器（λ） | bge-small-en-v1.5 | 0.3577 | 0.1685 | 0.2957 | 0.5572 | 97.2% | 4053.2 |
| 预言机（上界） | bge-small-en-v1.5 | 0.3866 | 0.1845 | 0.2760 | 0.6062 | 39.6% | 1961.1 |

![按阶段与策略的跨数据集 nDCG](results/figures/cross_dataset_ndcg.png)

*图 5 —— 按数据集、稠密阶段与策略的留出测试集 nDCG@10，数据来自
`results/beir_cross_dataset.json`（用 `make figures` 重新生成）。*

把两张表放在一起诚实地读：

1. **更强的稠密模型在各处都有帮助，并改变融合的不对称性。**
   bge-small 仅稠密在两个数据集上都胜过 BM25（SciFact 0.7005 vs
   0.6666；NFCorpus 0.3461 vs 0.3091），而 MiniLM 仅稠密在 SciFact
   上没有胜过 BM25（0.6451），在 NFCorpus 上仅略胜（0.3173）。调优
   alpha 随稠密阶段强度在两个数据集上单调下降（SciFact
   0.75 → 0.30 → 0.05；NFCorpus 0.65 → 0.15 → 0.05）：使用 bge 时，
   并集融合 95% 是稠密分数。并集融合相对 BM25 的增益在每个神经组合
   上都显著（SciFact bge +0.0584，95% CI [+0.0278, +0.0904]，Holm
   p = 0.0024；NFCorpus bge +0.0505，CI [+0.0317, +0.0697]，Holm
   p < 0.001；NFCorpus MiniLM +0.0352，Holm p = 0.0016），LSA 在
   NFCorpus 上也显著（+0.0229，Holm p < 0.001）——不同于 LSA 在
   SciFact 上（+0.0027，p = 0.58），弱阶段在那里几乎没有帮助。跨
   两个数据集宏平均（数据集 nDCG@10 的无权平均），并集融合为
   0.5006（LSA）、0.5271（MiniLM）、0.5423（bge），BM25 为 0.4879。
2. **当融合有帮助时，间隔路由仍几乎全部升级。** 神经阶段下调优的
   间隔路由器对 90.7%（SciFact）与 90.1%（NFCorpus）的测试查询升级，
   与常开并集融合统计上不可区分，在第二个数据集上复现了研究 2。
   预言机提升空间同样复现，并随稠密质量增大（SciFact bge 预言机
   0.7726、升级 25.3%；NFCorpus bge 预言机 0.3866、升级 39.6%）。
3. **校准路由器在 SciFact 上抓到一点提升空间，在 NFCorpus 上没有。**
   SciFact × bge 上它对 72.0% 的查询升级（间隔路由 90.7%），
   nDCG@10 为 0.7289——高于常开并集（0.7251）与间隔路由（0.7272），
   平均成本单位比常开低 18%——但两个差异都不显著（vs 并集 +0.0038，
   p = 0.36；vs 间隔 +0.0017，p = 0.64）。SciFact × MiniLM 上它以
   更低升级率（85.7% vs 90.7%）达到与间隔路由相同的 nDCG
   （0.7121）。SciFact × LSA 上间隔路由器从不升级，校准路由器升级
   5.3%、增益 +0.0013（未校正 p = 0.038，Holm p = 0.27——校正后不
   显著）。NFCorpus × 神经阶段上调优的概率阈值过低，校准路由器对
   100% 的测试查询升级、精确复现常开并集融合；NFCorpus × LSA 上它
   升级 56.7% 却*输给*常开融合（0.3251 vs 0.3320，Holm p = 0.039）。
   增益路由器表现类似（最好情形 SciFact × bge 0.7293、升级
   83.0%）。因此，在约 300–800 条调优查询上训练的学习型路由器
   **并未**被证明能可靠胜过单阈值路由器；预言机差距大多仍未被抓住。
4. **校准质量合理；判别力是上限。** Platt 缩放后留出集 ECE 在各组合
   为 0.012–0.087，预测融合是否有帮助的 AUROC 为 0.58–0.78（稠密
   阶段最强处最高，SciFact × bge 0.781；NFCorpus × LSA 接近随机，
   0.579）。在折外调优预测上拟合的 Platt/等渗缩放，并未一致改善
   留出集 ECE（相对原始逻辑概率）——在这一样本量下原始模型已经大致
   校准，且高预测概率区间的箱计数很小（见 JSON 中的可靠性箱）。

| 数据集 × 阶段 | 融合有帮助的基率 | AUROC | ECE 原始→Platt→等渗 | Brier（Platt） | 概率阈值 | 共形 90% 覆盖率（宽度） |
|---|---|---|---|---|---|---|
| SciFact × LSA-256 | 0.093 | 0.645 | 0.027→0.012→0.038 | 0.083 | 0.206 | 0.890 (0.082) |
| SciFact × MiniLM-L6-v2 | 0.207 | 0.742 | 0.033→0.039→0.033 | 0.147 | 0.053 | 0.920 (0.728) |
| SciFact × bge-small-en-v1.5 | 0.253 | 0.781 | 0.044→0.046→0.042 | 0.157 | 0.128 | 0.880 (0.885) |
| NFCorpus × LSA-256 | 0.307 | 0.579 | 0.062→0.054→0.061 | 0.208 | 0.307 | 0.895 (0.200) |
| NFCorpus × MiniLM-L6-v2 | 0.402 | 0.618 | 0.056→0.043→0.049 | 0.233 | 0.223 | 0.882 (0.463) |
| NFCorpus × bge-small-en-v1.5 | 0.396 | 0.601 | 0.088→0.087→0.090 | 0.243 | 0.403 | 0.898 (0.544) |

![校准可靠性图](results/figures/calibration_reliability.png)

*图 6 —— 留出测试集上 P(融合有帮助) 的可靠性图，神经阶段，原始 vs
Platt 校准。高概率箱包含的查询很少，其观测率噪声大；箱计数在
`results/beir_cross_dataset.json` 中。*

5. **共形区间覆盖率接近名义水平，但关键处很宽。** 分拆共形 90%
   增益区间（分位数来自折外调优残差）在留出集上达到 0.88–0.92 的
   经验覆盖率。其宽度是诚实的部分：SciFact × LSA 为 0.082 nDCG
   （增益几乎总是约 0），但 SciFact 神经阶段为 0.73–0.89——逐查询
   融合增益确实难以从稠密前特征确定，区间如实表明了这一点。
6. **迁移不对称，且不可靠地安全。** 在 SciFact 上调优的设置迁移到
   NFCorpus 时，神经阶段出人意料地好（MiniLM 并集使用 SciFact
   alpha = 0.30 在 NFCorpus 测试集达到 0.3510，*高于*本机调优
   alpha = 0.15 的并集 0.3443——324 条查询的 dev 集调优本身就有
   噪声），而 NFCorpus → SciFact 迁移使 MiniLM 损失约 0.01 nDCG
   （自适应 0.7023 vs 本机 0.7121），且在 SciFact 上调优为从不升级的
   LSA 路由器使 NFCorpus 自适应质量塌陷到 0.3086（本机 0.3275）。
   迁移的校准路由器呈现同样模式，包括 NFCorpus → SciFact 方向退化
   为 100% 升级。调优的路由设置应按数据集/语料重新调优；alpha 比
   tau 更可迁移。

| 模型 | 源 → 目标 | alpha 源/本机 | tau 源/本机 | 并集（源 alpha） | 自适应迁移（升级率） | 本机自适应 | 校准路由器迁移（升级率） | 本机校准路由器 |
|---|---|---|---|---|---|---|---|---|
| lsa-256 | scifact → nfcorpus | 0.75/0.65 | 0.000/0.284 | 0.3266 | 0.3086 (12.4%) | 0.3275 | 0.3102 (8.4%) | 0.3251 |
| lsa-256 | nfcorpus → scifact | 0.65/0.75 | 0.284/0.000 | 0.6708 | 0.6680 (65.3%) | 0.6666 | 0.6737 (70.3%) | 0.6679 |
| minilm-l6-v2 | scifact → nfcorpus | 0.30/0.15 | 0.544/0.284 | 0.3510 | 0.3496 (98.5%) | 0.3392 | 0.3489 (97.5%) | 0.3443 |
| minilm-l6-v2 | nfcorpus → scifact | 0.15/0.30 | 0.284/0.544 | 0.7002 | 0.7023 (65.3%) | 0.7121 | 0.7002 (100.0%) | 0.7121 |
| bge-small-en-v1.5 | scifact → nfcorpus | 0.05/0.05 | 0.544/0.284 | 0.3596 | 0.3579 (98.5%) | 0.3549 | 0.3564 (93.2%) | 0.3596 |
| bge-small-en-v1.5 | nfcorpus → scifact | 0.05/0.05 | 0.284/0.544 | 0.7251 | 0.7290 (65.3%) | 0.7272 | 0.7251 (100.0%) | 0.7289 |

### 延迟剖析（单查询，留出测试查询）

每查询平均（p95）毫秒，batch = 1，丢弃预热。机器：Linux x86_64、
4 个逻辑 CPU（共享/有争用——剖析时的负载均值记录在 JSON 中）、
Python 3.12.3、numpy 1.26.4、ONNX Runtime 1.32.0。**这些延迟描述
的是这一实现在这台有争用的机器上的表现，不是算法本身**；若干平均值
因争用尖峰超过其 p95，按实测报告而非清理。批量摊销编码（batch 128）
是另一 regime，从不混入单查询数字。

| 数据集 × 模型 | BM25 | 查询编码（单条） | 稠密扫描 | 融合 | 端到端常开 | 端到端自适应 | 批量摊销编码/查询 |
|---|---|---|---|---|---|---|---|
| SciFact × MiniLM-L6-v2 | 6.77 (p95 32.26) | 32.34 (p95 80.53) | 2.42 (p95 3.96) | 0.67 (p95 0.39) | 53.19 (p95 99.25) | 47.83 (p95 93.86) | 17.71 |
| SciFact × bge-small-en-v1.5 | 8.18 (p95 34.47) | 93.89 (p95 168.93) | 2.93 (p95 3.68) | 0.39 (p95 0.21) | 96.97 (p95 178.99) | 88.92 (p95 190.14) | 47.32 |
| NFCorpus × MiniLM-L6-v2 | 2.01 (p95 3.81) | 14.08 (p95 73.07) | 8.44 (p95 64.38) | 0.61 (p95 0.38) | 24.69 (p95 76.61) | 18.16 (p95 72.58) | 7.39 |
| NFCorpus × bge-small-en-v1.5 | 1.68 (p95 3.68) | 50.65 (p95 90.35) | 3.66 (p95 6.52) | 0.61 (p95 0.21) | 53.64 (p95 103.13) | 46.90 (p95 101.77) | 23.50 |

![按阶段的延迟剖析](results/figures/latency_profile.png)

*图 7 —— 按阶段的平均单查询延迟（对数尺度），数据来自
`results/beir_cross_dataset.json`。*

剖析表明：神经阶段**查询编码主导端到端延迟**（SciFact 单查询编码
平均 MiniLM 32.3 ms / bge 93.9 ms，BM25 6.8–8.2 ms，5,183 篇文档上
精确稠密扫描 2.4–2.9 ms，融合 < 1 ms）。因此自适应路由节省的延迟
只与它*不*升级的查询比例成正比：约 90% 升级时，端到端相对常开融合
的节省约 10%（SciFact MiniLM 47.8 vs 53.2 ms；bge 88.9 vs
97.0 ms），与成本单位的节省一致。语料编码是更强模型的离线代价：
本机上批量摊销文档编码 SciFact 用 734 s（MiniLM）vs 1,553 s（bge），
NFCorpus 用 486 s vs 837 s；BM25 索引构建约 1–2 s，384 维稠密矩阵
为 8.0 MB（SciFact）/ 5.6 MB（NFCorpus）。语料规模更大时，精确扫描
与编码的经济性会改变（此处未测 ANN 索引）。

### 研究 4 的局限

- 两个小型 BEIR 数据集、一个更强模型、两个神经模型都截断到 256
  token、精确搜索、调优集 324–809 条查询。这一规模下校准/共形估计
  不确定性宽；ECE 尤其对分箱敏感。
- 校准路由器的特征全部来自 BM25/查询侧；稠密侧信号（如稠密分数
  离散度）需要先运行稠密阶段，因此不能决定是否运行它，尽管可以
  决定融合权重——此处未测。
- 延迟是单机、有争用 CPU 上 Python + ONNX Runtime 实现的测量；它们
  在本系统内对阶段排序，不应被引用为模型/硬件基准。
- 迁移只在两个生物医学相邻的 BEIR 数据集之间测试；此处没有测量向
  其他领域、语言或语料规模的迁移。

## 第三个数据集、交叉编码器重排序、消融与 Pareto 分析（1.2.0）

研究 5 再问两个问题。第一，结论能否迁移到第三个结构不同的数据集——
BEIR ArguAna，其查询是长篇论证段落、相关文档是反方论点？第二，在并集
融合之上再加一个昂贵得多的第三阶段——逐对联合打分的交叉编码器
重排序器——并为它单独做自适应路由决策，会发生什么？完整机器可读
输出：[`results/beir_extended.json`](results/beir_extended.json)；
生成的表格：[`results/beir_extended.md`](results/beir_extended.md)。
用 `make extended` 复现（嵌入与重排序对打分缓存在被 git 忽略的
`data/` 下；记录运行的墙钟时间为 6830 秒，含缓存命中，
机器信息记录在 JSON 中）。

### 设计与协议披露

- **ArguAna 划分。** ArguAna（8,674 篇文档，1,406 条查询）只提供
  测试集 qrels，因此调优/留出是这些查询的确定性种子（种子 0）
  半集划分：703 条调优、703 条留出、不相交。下文留出数字因此
  **不能与已发表的 ArguAna 测试结果比较**；它们在本研究内部的
  策略之间可比，这正是路由问题所需要的。SciFact/NFCorpus 保留
  官方划分，其研究 5 数字与研究 4 完全一致（相同协议、缓存嵌入）。
- **重排序器。** `cross-encoder/ms-marco-MiniLM-L6-v2`（Apache-2.0，
  固定版本 `233902d25c440f23af6f7d6e94d2946bac0bee0a`，ONNX 导出，
  原始相关性 logit），192 token 查询+文档对预算，批大小 128。它
  重排序并集融合候选的 top-`depth`（bge 阶段，alpha 由完整调优集
  冻结）；深度之下的候选保持原序，因此 Recall@100 按构造不变。
  深度（网格 5/10/20）与间隔阈值 `tau_rerank` 在每个数据集至多
  250 条调优查询的确定性子样本上调优（计算预算，如实披露）；三个
  数据集上调优器都选择了深度 5——最浅的选项——这本身就是重排序器
  在调优数据上也没有帮助的早期迹象。
- **成本核算。** 基础成本单位不变（BM25 倒排项 + 稠密打分文档数）。
  一个重排序对在任何有意义的尺度上都不是一个成本单位，因此重排序
  策略单独报告每查询对数与实测单查询延迟；Pareto 换算声明所假设
  的每对单位数，并在 1/10/50/100 下核查。
- **延迟剖析上限。** ArguAna 单查询剖析覆盖前 200 条留出查询
  （预热后 197 条；长查询使 BM25 搜索本身就慢），SciFact/NFCorpus
  为完整测试集。剖析条数记录在 JSON 中。

### ArguAna 结果（留出半集，703 条查询）

| 稠密阶段 | alpha | BM25 | 仅稠密 | RRF | 并集 | 自适应（升级率） | 校准（升级率） | 预言机（升级率） |
|---|---|---|---|---|---|---|---|---|
| TF-IDF/LSA-256 | 0.25 | 0.3191 | 0.3459 | 0.3480 | 0.3486 | 0.3436 (88.6%) | 0.3486 (100.0%) | 0.3873 (34.1%) |
| all-MiniLM-L6-v2 | 0.50 | 0.3191 | 0.3633 | 0.3775 | 0.3895 | 0.3785 (88.6%) | 0.3897 (97.2%) | 0.4136 (41.5%) |
| bge-small-en-v1.5 | 0.20 | 0.3191 | 0.4374 | 0.4042 | 0.4415 | 0.4225 (88.6%) | 0.4415 (100.0%) | 0.4640 (53.2%) |

![三个数据集按稠密阶段与策略的 nDCG@10](results/figures/three_dataset_ndcg.png)

*图 — SciFact、NFCorpus 与 ArguAna 按稠密阶段与策略的留出 nDCG@10，
来自 `results/beir_extended.json`（用 `make figures` 重新生成）。
ArguAna 为种子留出半集，不是官方测试集。*

ArguAna 是稠密主导的情形，比 SciFact 更极端：bge 仅稠密达到 0.4374，
BM25 为 0.3191；调优 alpha 相对 SciFact/NFCorpus 向 BM25 回移
（0.20 vs 0.05），因为词法重叠仍携带信号；并集融合达到 0.4415。
间隔路由在这里主动有害（88.6% 升级率下 0.4225）：BM25 看似自信的
11.4% 查询，恰恰是退回纯 BM25 代价最大之处，因为长篇论证查询上的
自信词法匹配往往是同立场文档而非反方论点。校准路由器退化为 100%
升级、与并集持平；增益路由器达到 0.4423。三个数据集宏平均
（bge 阶段）：并集融合 0.5087，校准路由 0.5100，预言机 0.5411——
路由提升空间依然存在，简单信号依然几乎抓不住。

涉及 ArguAna 的迁移是迄今最清晰的失败。在 SciFact/NFCorpus 上调优的
间隔阈值（tau = 0.5438 / 0.2842）只对 6.3% / 2.1% 的 ArguAna 留出
查询升级（ArguAna 的 BM25 间隔很大），使自适应质量塌陷到
0.3217 / 0.3184——BM25 水平——尽管单独迁移 alpha 的并集本可达到
0.4392。反方向上，ArguAna 的 tau = 0.8384 对 100% 的
SciFact/NFCorpus 查询升级。间隔分布是数据集查询风格的属性，不是
可移植的置信尺度；任何部署的阈值都需要按集合重新校准。（全部数据集
对与阶段的完整迁移矩阵在 JSON 中。）

ArguAna 延迟（197 条剖析的留出查询，bge 阶段，本机有争用）：BM25
搜索平均 128.2 ms（长查询平均访问约 64k 个倒排项——在这里 BM25
不再是廉价阶段），单查询编码 233.9 ms，精确稠密扫描平均 6.2 ms
（p50 1.8 ms）。成本单位核算显示同样的反转：BM25 平均成本约
64,244 单位/查询，稠密扫描为 8,674，因此在 ArguAna 上按此度量
稠密阶段比 BM25 更便宜——这是仅稠密出现在下文 Pareto 前沿上的
原因之一。

### 交叉编码器重排序：此处配置下的负结果

| 数据集 | 并集（不重排序） | 常开重排序（深度 5） | 自适应重排序（比率） | 预言机重排序（比率） | 常开 − 并集 [95% CI]，Holm p |
|---|---|---|---|---|---|
| SciFact 测试集（300） | 0.7251 | 0.7008 | 0.7251 (0.0%) | 0.7498 (9.3%) | -0.0242 [-0.0435, -0.0056]，p = 0.032 |
| NFCorpus 测试集（323） | 0.3596 | 0.3597 | 0.3582 (12.4%) | 0.3735 (19.8%) | +0.0001 [-0.0080, +0.0076]，p = 1.000 |
| ArguAna 留出半集（703） | 0.4415 | 0.4316 | 0.4427 (13.4%) | 0.4644 (17.1%) | -0.0098 [-0.0169, -0.0029]，p = 0.010 |

![重排序质量与打分对数](results/figures/rerank_depth.png)

*图 — 按深度的常开重排序 nDCG@10（0 = 并集融合），含自适应与预言机
重排序点，按数据集，来自 `results/beir_extended.json`。*

常开重排序并集 top-5 **损害** SciFact（-0.0242 nDCG@10，95% CI
[-0.0435, -0.0056]，Holm p = 0.032）和 ArguAna（-0.0098，
[-0.0169, -0.0029]，p = 0.010），在 NFCorpus 上中性（+0.0001，
p = 1.0）。更深的重排序更差，在 SciFact（深度 10：0.6934；20：
0.6804）和 ArguAna（0.4153；0.3934）上单调变差；NFCorpus 在深度
10 处微不足道地见顶（0.3600）。候选来源的重要性顺序符合预期
（深度 5 时三个数据集上都是并集 > 稠密 > BM25 候选），但即使最好的
来源也不胜过不重排序。调优后的自适应重排序路由器理性地回应：
对 0.0% 的 SciFact 查询升级（与并集完全一致），NFCorpus 12.4%
（0.3582，略低于并集，不显著），ArguAna 13.4%（0.4427，相对并集
+0.0012，不显著，p = 0.20）。预言机重排序上限——只在有帮助处
重排序——为 0.7498 / 0.3735 / 0.4644，重排序率 9.3% / 19.8% /
17.1%，因此逐查询提升空间存在；BM25 间隔识别不出那些查询。

逐查询错误分析（常开重排序 vs 并集，深度 5）：SciFact 28 胜 /
48 负 / 224 平，获胜时平均增益 +0.2655，落败时平均损失 -0.3063，
top-1 修正 14 次、破坏 30 次。ArguAna：120 / 161 / 422，
+0.1342 / -0.1430。NFCorpus：64 / 54 / 205，+0.0700 / -0.0825，
top-1 修正 27 次、破坏 20 次——唯一重排序器 top-1 判断净为正的
数据集，与它在那里的中性总体效应一致。（深度 5 时 top-10 集合
不可能改变，因此所有变动都是头部内部的重排。）最大增益/损失
示例及相关性模式在 JSON 中。

实测重排序延迟（单查询，深度 5，40 条留出查询，5 对全部在批量
ONNX 调用中打分）：本机有争用下平均 SciFact 302.0 ms、NFCorpus
262.1 ms、ArguAna 334.2 ms（p95 387–487 ms）——约为稠密阶段查询
编码的十倍，而此处实测收益为负。记录运行中批量摊销的打分吞吐
约为 17 对/秒。

为什么 MS MARCO 交叉编码器会在这里有害？以下是未检验的可能因素，
作为假设而非发现陈述：领域偏移（MS MARCO 网页段落 vs 科学摘要 /
营养 / 论证反立场相关性）、192 token 对预算截断长文档与 ArguAna
的长查询、深度受计算预算限制在 20 以内（更深的候选池通常是交叉
编码器挣回成本之处，但这里深度 20 已比深度 5 更差）、以及强 bge
并集排序使头部只剩难例。域内微调的重排序器、更大的对预算、或与
融合分数插值而非纯重排，都可能改变符号；这些都没有在此检验，
负结果针对实际运行的配置报告。

### 消融

- **并集候选深度**（融合前截断每阶段 top-k，alpha 冻结，留出集）：
  SciFact 在深度 10 / 20 / 50 / 100 时为 0.7165 / 0.7190 / 0.7264 /
  0.7251；NFCorpus 0.3542 / 0.3583 / 0.3583 / 0.3596；ArguAna
  0.4329 / 0.4401 / 0.4424 / 0.4415。深度 50 基本抓住全部融合
  增益；深度 10 损失 0.006–0.009。Recall@100 随深度上升，符合
  预期（如 SciFact 深度 10 时 0.8862，深度 50 时 0.9650）。
- **升级惩罚 lambda**（每个 lambda 在调优集上重调 tau，报告留出集，
  bge 阶段）：SciFact 在 lambda = 0.02 之前平坦于 0.7272，之后随
  升级率下降反而略有*改善*（lambda = 0.05 时 72.3% 升级率下
  0.7277，60.7% 下 0.7278）——间隔路由器未升级的查询并不是融合
  帮助最大之处。NFCorpus 与 ArguAna 在整个 lambda 网格上完全
  平坦：调优的 tau 不移动，因此惩罚在测试范围内没有作用。
- **融合权重 alpha**（描述性留出曲线）：调优 alpha 同时也是
  SciFact（0.05）与 NFCorpus（0.05）的留出最优；ArguAna 留出曲线
  在 alpha = 0.15 见顶（0.4429），调优值为 0.20（0.4415），是
  小的调优/留出差距。
- **BM25 (k1, b) 网格**（在调优集上选择，报告留出集；默认值
  (1.2, 0.75) 是其他所有研究使用的配置，不事后更改）：SciFact 的
  调优最优恰好是默认值。NFCorpus 调优偏好 (2.0, 0.4)（留出
  0.3114 vs 默认 0.3091）。ArguAna 对长度归一化高度敏感：调优
  最优 (2.0, 1.0) 留出达到 0.3675，默认值为 0.3191——+0.048 的
  差距表明，默认 BM25 配置而非 BM25 本身，是 ArguAna 词法弱势的
  一部分。任何 ArguAna BM25 比较都应声明 (k1, b)。

### 延迟/成本 Pareto 前沿

每个数据集上在（平均成本单位，nDCG@10）中非支配的可部署策略；
预言机策略被排除（依赖标签）。重排序对按 50 单位/对换算；前沿在
1/10/100 单位/对下不变，只有两个重排序点的成本坐标变化，因为
重排序在这里的质量不具竞争力。

**SciFact**（每对权重 50 单位；完全重复项已折叠）：

| 策略 | 平均成本单位 | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 2906.4 | 0.6666 |
| lsa-256:calibrated_router_platt | 3182.8 | 0.6679 |
| lsa-256:gain_router_lambda | 4167.6 | 0.6685 |
| bge-small-en-v1.5:dense | 5183.0 | 0.7005 |
| bge-small-en-v1.5:calibrated_router_isotonic | 6603.6 | 0.7289 |
| bge-small-en-v1.5:gain_router_lambda | 7208.3 | 0.7293 |

**NFCorpus**（每对权重 50 单位；完全重复项已折叠）：

| 策略 | 平均成本单位 | nDCG@10 |
|---|---|---|
| lsa-256:bm25 | 521.4 | 0.3091 |
| lsa-256:gain_router_lambda | 2399.8 | 0.3220 |
| lsa-256:calibrated_router_platt | 2579.7 | 0.3251 |
| lsa-256:gain_router_positive | 3277.1 | 0.3302 |
| bge-small-en-v1.5:dense | 3633.0 | 0.3461 |
| bge-small-en-v1.5:adaptive | 3794.5 | 0.3549 |
| bge-small-en-v1.5:gain_router_lambda | 4053.2 | 0.3577 |
| bge-small-en-v1.5:gain_router_positive | 4098.2 | 0.3589 |
| bge-small-en-v1.5:union | 4154.4 | 0.3596 |
| bge-small-en-v1.5:rerank_always | 4404.4 | 0.3597 |

**ArguAna 留出半集**（每对权重 50 单位；完全重复项已折叠）：

| 策略 | 平均成本单位 | nDCG@10 |
|---|---|---|
| bge-small-en-v1.5:dense | 8674.0 | 0.4374 |
| bge-small-en-v1.5:calibrated_router_isotonic | 72917.6 | 0.4380 |
| bge-small-en-v1.5:gain_router_lambda | 73300.1 | 0.4423 |
| bge-small-en-v1.5:rerank_adaptive_margin | 73506.3 | 0.4427 |

![按数据集的 Pareto 前沿](results/figures/pareto_frontier.png)

*图 — 按数据集的成本/质量 Pareto 前沿（每对权重 50 单位），来自
`results/beir_extended.json`。*

解读：SciFact 前沿为 BM25 → LSA 校准/增益路由器 → bge 仅稠密 →
bge 校准/增益路由器（7,208 单位下 0.7293）；常开并集融合
（8,089 单位下 0.7251）被支配。NFCorpus 前沿更长，常开重排序以
+0.0001 nDCG@10、多 250 单位出现在顶端——实际等同于平局。
ArguAna 上基于 BM25 的策略被整体支配（BM25 约 64k 倒排项/查询使
它成为昂贵阶段）：前沿为 bge 仅稠密（8,674 单位下 0.4374）→
校准/增益路由器 → 自适应重排序（73,506 单位下 0.4427，其中重排序
对占 34 单位）。实际甜点按数据集相差一个数量级的成本单位，这正是
要按集合实测成本、而非假设 BM25 廉价的理由。

### 演示与笔记本

`adaptive-retrieval demo`（或 `make demo`）在 16 篇文档的内置语料上
离线运行路由机制——间隔与 tau、升级、成本核算——带 `--query`、
`--tau` 与 `--alpha` 选项。[`examples/demo.ipynb`](examples/demo.ipynb)
展示同一演示并查看记录的研究 5 JSON。两者都不产生基准数字；它们
只说明机制。

### 研究 5 的局限

- ArguAna 留出数字来自测试查询的种子半集划分，不是官方测试集；
  绝对值不能与已发表的 ArguAna 结果比较，且调优半集按构造与留出
  半集同分布。
- 重排序结果针对一个 MS MARCO 交叉编码器、深度 ≤ 20、192 token
  对预算、对 bge 并集头部的纯重排、在每个数据集至多 250 条调优
  查询上调优。它不表明重排序总体、域内重排序器、更深候选池或分数
  插值不会有帮助。
- 延迟是单机、有争用 CPU 的实测（负载记录在 JSON 中）；重排序延迟
  覆盖每个数据集深度 5 的 40 条查询。成本单位不含查询编码与重排序
  对计算，除非声明了对换算。
- 三个小型 BEIR 数据集、精确搜索、256 token 稠密截断、324–809 条
  查询的调优集（ArguAna 703 条）限定了上文每个结论；此规模下校准
  与自助区间都很宽。

## 合成原型（次要）

最初的受控研究：一个纯 Python（仅标准库）原型，包含影响力排序的倒排表、
可恢复的两阶段遍历、精确的 MaxScore/WAND 式上界证书，以及基于证据的
弃权，运行在一个成本和证书都可以精确验证的生成语料上。它的数字只描述
那个合成设定；上文的真实数据一节才是关于真实文本的证据。

### 合成原型的局限

- **仅合成数据。** 语料（8 个主题共 320 篇文档）和查询由手写词表确定性
  生成，带有共享的歧义词和跨主题噪声。这里没有任何东西是在真实文本或
  真实用户上测量的。
- **不是强化学习，不是生成建模，没有学习型策略。** 没有神经网络、没有
  奖励、没有梯度训练、没有学习型路由模型。所有自适应策略都是带标量
  阈值 `(abstain_evidence, early_exit_confidence)` 的确定性规则，只在
  **dev 集上**用网格搜索调优，并在评估留出集和多随机种子集之前冻结。
- **域外（OOS）弃权仍是合成的，比真实域外容易。** 我们区分
  `oos_unseen`（纯未见的烹饪词 + 可选的常见填充词）和 `oos_mixed`
  （未见词与真实的语料内常见词和共享词组合，使 BM25 返回非空候选）。
  `oos_mixed` 更难（留出集上最大证据 `0.370`，而 `oos_unseen` 为
  `0.061`），但仍与 `in_scope` 分离（最小证据 `0.525`），因为它至少
  包含一个未见词。只用语料内词表达新意图的真实语义域外查询会难得多。
- **不是生产系统。** 没有持久化、没有并发、没有增量索引，用哈希向量
  而非学习的稠密嵌入，并以主题匹配（而非分级的人工相关性）作为相关性
  定义。
- **哈希向量在这里不增加可测量的 Top-1 准确率。** 在这个合成语料上，
  全预算下纯 BM25 与混合检索持平或略胜（5 个种子上 `0.974 ± 0.005` vs
  `0.971 ± 0.007`）。

## 该原型实现了什么

所有组件都位于 [`adaptive_retrieval.py`](adaptive_retrieval.py)，仅使用
Python 标准库：

- **影响力排序的倒排索引（带 `doc_id` 消融）：** 每个词的倒排表按 BM25
  贡献降序预排序（`posting_order="impact"`），避免朴素 `doc_id` 遍历在
  紧倒排项预算下暴露的主题 ID 排序偏差。
- **稀疏查询向量余弦融合：** 哈希嵌入按文档存储，查询点积只遍历查询的
  非零哈希桶（数学上与稠密点积完全相同，在纯 Python 中快得多）。
- **真正的增量、可恢复两阶段遍历：** 阶段 2 直接从阶段 1 的
  `(term_idx, posting_offset)` 游标恢复——零重复倒排项访问、零对已打分
  文档的余弦重算。
- **精确的 MaxScore/WAND 式上界证书：** 在影响力排序的表上，检索器用
  剩余倒排项的影响力（混合打分时用最坏情况余弦 `1.0`）界定每个其他已
  打分文档和每个未见文档的最大可能分数。耗尽守卫还防止阶段 1 已访问
  全部倒排项时阶段 2 还运行。
- **基于证据的弃权：** 使用 `top_raw_bm25 / sum(query_term_idf)`，未见
  查询词按语料最大 IDF 惩罚。
- **确定性成本模型：** 计算量以可复现的单位计量
  （`postings_visited + docs_scored`），同时报告墙钟延迟。

## 评估协议

[`evaluate.py`](evaluate.py) 强制严格的 dev vs 留出划分
（`seed=20261228`）：

- **语料：** 320 篇文档，8 个主题（每主题 40 篇；故意按主题 ID 排序，
  使 `doc_id` vs `impact` 消融暴露排序偏差）。
- **Dev 集（仅调优）：** 160 条域内 + 20 条 `oos_unseen` + 20 条
  `oos_mixed` = 200 条查询。
- **留出集（阈值已冻结）：** 240 条域内 + 30 条 `oos_unseen` + 30 条
  `oos_mixed` = 300 条查询。
- **泄漏检查：** `dev` 与 `held_out` 有 **0** 个重叠的规范化词集合
  （由运行时检查和单元测试强制）。
- **仅 dev 调优目标：** `0.5 * top1_accuracy + 0.5 * oos_overall_abstain -
  0.05 * (mean_cost_units / hybrid_full_dev_cost)`，在
  `abstain_evidence ∈ [0.15..0.50]` 和
  `early_exit_confidence ∈ [0.000..0.200]` 上网格搜索。
- **多随机种子稳健性：** 冻结的 `seed=20261228` dev 调优阈值，不重新
  调优地在 5 个独立留出种子上评估（`20261228, 101, 202, 303, 404`）。
- **指标约定：** 准确率分母（`Top-1`、`P@k`、`MRR`）包含**全部**域内
  查询（对可回答查询弃权计入策略的损失）。`Sel-Acc` 只报告已回答域内
  查询的准确率，并与 `Cov`（覆盖率）配对。

## 结果（实际运行，种子 20261228）

完整的机器可读输出：[`results/results.json`](results/results.json)。
完整的 Markdown 表格：[`results/results.md`](results/results.md)。
成本单位是确定性的；延迟是运行机器上的墙钟时间，会变化。

### 留出集（阈值已冻结——主要报告）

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

### Dev 集（阈值调优集）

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

### 仅在 Dev 上调优的阈值

| Policy | abstain_evidence | early_exit_confidence | Dev utility | Dev Top-1 | Dev OOS-All | Dev Cost |
|---|---|---|---|---|---|---|
| adaptive_margin_docid | 0.40 | 0.200 | 0.9344 | 0.950 | 1.000 | 225.1 |
| adaptive_impact | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 109.9 |
| adaptive_bound_bm25 | 0.40 | 0.000 | 0.9646 | 0.969 | 1.000 | 109.9 |
| adaptive_bound_hybrid | 0.40 | 0.000 | 0.9614 | 0.963 | 1.000 | 109.9 |
| adaptive_tight25_bm25_margin | 0.40 | 0.025 | 0.9614 | 0.975 | 1.000 | 144.4 |
| adaptive_tight25_bm25_bound | 0.40 | 0.025 | 0.9616 | 0.975 | 1.000 | 143.2 |

### 多随机种子留出稳健性（5 个种子，冻结的种子 20261228 阈值）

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

### 核心结论（诚实地解读权衡）

1. **影响力排序的倒排表是最大的收益点。** 在 60 个倒排项预算下，把朴素
   `doc_id` 顺序换成影响力排序，使 5 个种子的留出集 Top-1 从
   `0.887 ± 0.025` 提升到 `0.965 ± 0.013`，跨主题准确率标准差降低
   2.5 倍（`0.090 → 0.036`），平均成本相对全量混合降低 60.8%
   （`110.0` vs `280.6`）。
2. **升级在紧预算下有帮助，在阶段 1 饱和时被理性关闭。** 当
   `stage1_budget=60` 且用影响力排序时，dev 调优器选取
   `early_exit_confidence=0.000`（0% 升级率），把 `adaptive_bound_bm25`
   变成单阶段影响力排序检索器 + 弃权，在种子 20261228 留出集上与全量
   BM25 持平（`0.975`）而成本低 61.8%（`111.0` vs `290.2`）。在真正紧的
   阶段 1 预算（`25`）下，dev 调优器选取 `early_exit_confidence=0.025`
   并对 `35.7%` 的留出查询升级（5 个种子上 `37.0% ± 4.2%`），把 Top-1
   从 `0.963`（5 种子 `0.946 ± 0.011`）提升到 `0.975`
   （5 种子 `0.960 ± 0.017`），成本 `128.2`（比全量便宜 `55.8%`）。
3. **上界证书是精确的，并适度减少升级。** 在所有测试预算下零假阳性
   （`tests/test_adaptive_retrieval.py`），证书把
   `adaptive_tight25_bm25_bound` 的升级率从留出集 `37.3%` 降到 `35.7%`
   （5 种子均值 `38.7% → 37.0%`），准确率相同。
4. **混合域外比未见域外更难，尽管仍是合成的。** 在之前手设的阈值
   （`0.35`）下，`25%` 的 dev `oos_mixed` 查询会漏过（`0.750` 弃权率）；
   仅 dev 调优把 `abstain_evidence` 提高到 `0.40`，在全部 5 个种子上
   达到 `1.000`，同时远低于 `in_scope` 最小证据（`0.525`）。
5. **混合哈希向量在这个基准上无净收益。** 全量 BM25 在 5 个种子上与
   全量混合持平或胜过（`0.974` vs `0.971`）。

## 运行

```bash
python3 evaluate.py          # 重新生成合成结果表
```

## 布局

- `adaptive_retrieval.py` —— 合成基准生成器（带不相交的 dev/留出划分和
  两档域外难度）、影响力排序倒排索引、稀疏哈希向量融合、可恢复增量
  遍历、精确上界证书和置信度自适应策略。
- `evaluate.py` —— 仅 dev 的阈值调优、分离的 dev vs 留出评估、Pareto
  标记、证据分布诊断和 5 种子稳健性检查。
- `tests/test_adaptive_retrieval.py` —— 合成原型测试（校验、划分零重叠、
  `oos_mixed` 非平凡性、影响力排序偏差修复、稀疏 vs 稠密余弦等价、
  增量阶段 2 等价、上界证书零假阳性、弃权、耗尽守卫、评估辅助函数）。
- `results/` —— 生成的 Markdown 摘要（`results/results.md`）和 JSON
  载荷（`results/results.json`）。

## 项目文件、贡献与许可

- [`CHANGELOG.md`](CHANGELOG.md) —— 版本历史；当前版本 1.2.0。
- [`CONTRIBUTING.md`](CONTRIBUTING.md) —— 环境搭建、检查
  （`make lint`、`make test`），以及请贡献者保留的评估协议规则（只在
  调优集上调优、负结果按实测报告、README 数字必须来自 `results/` 中
  记录的运行）。
- [`config.example.toml`](config.example.toml) —— 实验配置；所示每个值
  都是复现记录运行的默认值。用
  `adaptive-retrieval --config config.toml <command>` 或
  `python3 evaluate_neural.py --config config.toml` 传入。
- [`results/`](results/) —— 记录的运行：`beir_scifact.{json,md}`（LSA
  研究）、`beir_scifact_neural.{json,md}`（MiniLM 研究）、
  `beir_cross_dataset.{json,md}`（跨数据集/校准路由/延迟研究，1.1.0）、
  `beir_extended.{json,md}`（ArguAna/重排序/消融/Pareto 研究，1.2.0）、
  `results.{json,md}`（合成原型），以及用 `make figures` 由 JSON 文件
  渲染的 `figures/*.png`。
- [`Dockerfile`](Dockerfile) —— 可复现镜像（Python 3.12 slim、非 root
  用户）；默认命令运行 121 个离线测试，镜像内运行
  `adaptive-retrieval extended` 可复现研究 5。
- 数据和模型权重在运行时下载到被 git 忽略的 `data/` 目录，从不提交；
  复用任何数据集前，见真实数据一节的数据与许可说明。
- 许可：本仓库代码为 [MIT](LICENSE)。数据集和模型许可是独立的，在使用
  处文档说明（上文 BEIR SciFact / NFCorpus / ArguAna；
  `all-MiniLM-L6-v2` 与 `ms-marco-MiniLM-L6-v2` 为 Apache-2.0，
  `bge-small-en-v1.5` 为 MIT）。
