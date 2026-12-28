# Efficient Adaptive Retrieval — Budget-Aware Hybrid Search

**English** | [中文版（完整翻译）](#中文版完整翻译)

When is it worth paying for a dense retrieval stage on top of BM25, and can a
cheap per-query confidence signal decide that adaptively? This repository
studies that question on a **real-data benchmark (BEIR SciFact)** with two
dense stages of very different strength — TF-IDF/LSA and
`sentence-transformers/all-MiniLM-L6-v2` — plus a controlled **synthetic
prototype** with exact cost certificates. Hyperparameters are tuned on the
SciFact train qrels (809 queries) and frozen before the held-out test qrels
(300 queries) are evaluated; every number below comes from a recorded run in
[`results/`](results/).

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
genuinely better than BM25.

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Headline Results (BEIR SciFact test, 300 queries, frozen thresholds)](#headline-results-beir-scifact-test-300-queries-frozen-thresholds)
- [Real-Data Benchmark: BEIR SciFact](#real-data-benchmark-beir-scifact) — weak LSA dense stage
- [Neural Dense Baseline: all-MiniLM-L6-v2 on BEIR SciFact](#neural-dense-baseline-all-minilm-l6-v2-on-beir-scifact) — strong neural dense stage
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
tune-on-train / test-once protocol, in three complementary studies:

| Study | Data | Dense stage | What it isolates |
|---|---|---|---|
| 1. Real-data benchmark | BEIR SciFact (5,183 abstracts; 809 tuning / 300 test queries) | TF-IDF/LSA-256 (weak, numpy only) | Routing economics when fusion barely helps: the tuned router rationally switches escalation off |
| 2. Neural dense baseline | BEIR SciFact, identical protocol | `all-MiniLM-L6-v2` (384-dim, exact cosine) | Routing economics when fusion genuinely helps: the tuned router escalates almost everything, and the oracle shows the headroom a better router could capture |
| 3. Synthetic prototype | Generated corpus (320 documents, 8 topics) | Hashing vectors (standard library only) | Exact, verifiable mechanics: impact-ordered postings, resumable two-stage traversal, MaxScore/WAND-style upper-bound certificates, evidence-based abstention |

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
5. In the synthetic prototype, impact-ordered postings are the largest win
   (5-seed held-out Top-1 0.965 ± 0.013 vs 0.887 ± 0.025 for `doc_id` order
   at a 60-posting budget), and exact upper-bound certificates trim
   escalations at identical accuracy with zero false positives in tests.

## Architecture

The system has one online path — BM25 first, escalate to dense fusion only
when a confidence signal says so — and one offline path that tunes the
fusion weight and routing threshold on the tuning split, freezes them, and
evaluates the held-out split once. The synthetic prototype shares the same
two-stage shape, with posting budgets and exact upper-bound certificates in
place of the dense scan.

```mermaid
flowchart TD
    subgraph offline["Offline: tuning and evaluation (no test-set tuning)"]
        TUNE["Tuning split<br/>SciFact train qrels, 809 queries<br/>(synthetic: dev split)"]
        TUNE -->|"grid-search alpha and tau<br/>maximise nDCG@10 - lambda x escalation rate"| PARAMS["Frozen parameters<br/>alpha, tau, abstention threshold"]
        PARAMS --> EVAL["Held-out evaluation, once<br/>SciFact test qrels, 300 queries"]
        EVAL --> OUT["results/*.json + generated *.md<br/>figures rendered from JSON"]
    end

    subgraph online["Online: per-query adaptive retrieval"]
        Q["Query"] --> BM25["Stage 1: BM25<br/>inverted index, k1=1.2, b=0.75<br/>cost = postings visited"]
        BM25 --> CONF{"Confidence signal<br/>normalised top-1 margin<br/>(s1 - s2) / s1 vs tau"}
        CONF -->|"margin at least tau:<br/>BM25 is confident"| R1["Return BM25 ranking"]
        CONF -->|"margin below tau: escalate"| DENSE["Stage 2: dense scan, exact cosine<br/>LSA-256 or MiniLM-L6-v2 (384-dim)<br/>cost = documents scored"]
        DENSE --> FUSE["Fusion<br/>score blend (alpha) or RRF (k=60)<br/>BM25-candidate or union-candidate"]
        FUSE --> R2["Return fused ranking"]
        BM25 -.->|"seen-term fraction<br/>below threshold"| ABSTAIN["Abstain<br/>(out-of-scope)"]
    end

    PARAMS -.->|"alpha, tau"| CONF
    PARAMS -.->|"alpha"| FUSE
```

Components and where they live:

| Component | Location | Role |
|---|---|---|
| BM25 index, TF-IDF/LSA index, blend/RRF fusion, routing, oracle, bootstrap, error analysis, abstention | [`beir_real.py`](beir_real.py) | Real-data benchmark core (pinned numpy only) |
| MiniLM encoders (ONNX or sentence-transformers), exact dense index, union fusion | [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py) | Neural dense stage |
| Neural evaluation protocol (tuning, CV, significance, reporting) | [`src/efficient_adaptive_retrieval/neural_eval.py`](src/efficient_adaptive_retrieval/neural_eval.py) | Study 2 runner |
| Typed configuration, logging, statistics (K-fold CV, Holm, effect sizes), figures, CLI | [`src/efficient_adaptive_retrieval/`](src/efficient_adaptive_retrieval/) | Installable package (`adaptive-retrieval` command) |
| Synthetic corpus, impact-ordered index, resumable traversal, bound certificates, abstention | [`adaptive_retrieval.py`](adaptive_retrieval.py) | Study 3 prototype (standard library only) |
| Single-command runners | [`evaluate.py`](evaluate.py), [`evaluate_real.py`](evaluate_real.py), [`evaluate_neural.py`](evaluate_neural.py) | Reproduce each study |
| Recorded results and figures | [`results/`](results/) | JSON + generated Markdown + PNG figures |
| Tests (90, no network or model download) | [`tests/`](tests/) | Mechanics, determinism and protocol checks |

Repository layout:

```text
efficient-adaptive-retrieval/
├── README.md                  # this file (English + full Chinese translation)
├── CHANGELOG.md               # version history (current: 0.3.0)
├── CONTRIBUTING.md            # setup, checks, evaluation-protocol rules
├── LICENSE                    # MIT
├── Makefile                   # test / synthetic / beir / neural / figures
├── pyproject.toml             # package metadata, extras, CLI entry point
├── requirements.txt           # pinned numpy for the recorded runs
├── config.example.toml        # experiment configuration (defaults = recorded runs)
├── adaptive_retrieval.py      # synthetic prototype (Study 3)
├── beir_real.py               # BEIR loading, BM25, LSA, fusion, routing (Study 1)
├── evaluate.py                # synthetic evaluation runner
├── evaluate_real.py           # BEIR SciFact + LSA runner
├── evaluate_neural.py         # BEIR SciFact + MiniLM runner (Study 2)
├── src/efficient_adaptive_retrieval/
│   ├── cli.py                 # adaptive-retrieval {info,synthetic,beir,neural,figures}
│   ├── config.py              # typed experiment/neural configuration
│   ├── dense.py               # MiniLM encoders, exact index, union fusion
│   ├── neural_eval.py         # neural-study protocol and reporting
│   ├── stats.py               # K-fold CV, Holm adjustment, effect sizes
│   ├── figures.py             # render results/figures/*.png from result JSONs
│   └── logging_utils.py       # structured logging
├── tests/                     # 90 tests, offline
├── results/                   # recorded JSON + Markdown tables + figures/
└── data/                      # downloaded at run time, git-ignored, never committed
```

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"        # package, tests, figures
.venv/bin/pip install -e ".[neural-onnx]"        # MiniLM via ONNX (no PyTorch)
# or: .venv/bin/pip install -e ".[neural]"       # MiniLM via sentence-transformers

make test          # 90 tests, no network or model download
make beir          # BEIR SciFact, LSA dense stage   -> results/beir_scifact.*
make neural        # BEIR SciFact, MiniLM dense stage -> results/beir_scifact_neural.*
make synthetic     # synthetic prototype             -> results/results.*
make figures       # render results/figures/*.png from the result JSONs
```

Equivalently, the installed CLI is `adaptive-retrieval {info,synthetic,beir,neural,figures}`
(with `--config config.toml`, see [`config.example.toml`](config.example.toml)),
and the flat scripts `evaluate.py` / `evaluate_real.py` / `evaluate_neural.py`
remain runnable directly. BEIR data and model weights are downloaded at run
time into the git-ignored `data/` directory and are never committed.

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
python3 -m pytest tests/ -q       # 90 tests (incl. package/CLI/neural mechanics)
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
- The router is a single scalar threshold on BM25 confidence. The
  oracle gap shows headroom exists; whether a learned router can capture
  it without overfitting 809 tuning queries is not tested here.
- Abstracts are truncated at 256 tokens for the dense stage while BM25
  sees full text; this asymmetry is part of the measured system.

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

- [`CHANGELOG.md`](CHANGELOG.md) — version history; current version 0.3.0.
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
  `results.{json,md}` (synthetic prototype), and `figures/*.png` rendered
  from the JSON files with `make figures`.
- Data and model weights are downloaded at run time into the git-ignored
  `data/` directory and are never committed; see the data-and-licence notes
  in the real-data section before reusing any dataset.
- Licence: [MIT](LICENSE) for the code in this repository. Dataset and
  model licences are separate and are documented where they are used
  (BEIR SciFact / NFCorpus above; `all-MiniLM-L6-v2` is Apache-2.0).

---

# 中文版（完整翻译）

# 高效自适应检索 —— 预算感知的混合搜索

[English](#efficient-adaptive-retrieval--budget-aware-hybrid-search) | **中文版**

在 BM25 之上再付费运行一个稠密（dense）检索阶段，什么时候值得？一个廉价的
逐查询置信度信号，能否自适应地做出这个决定？本仓库在一个**真实数据基准
（BEIR SciFact）**上研究这个问题，使用了两个强度差异很大的稠密阶段——
TF-IDF/LSA 与 `sentence-transformers/all-MiniLM-L6-v2`——外加一个带精确成本
证书的受控**合成原型**。超参数在 SciFact 训练集 qrels（809 条查询）上调优，
并在评估留出测试集 qrels（300 条查询）之前冻结；下文每一个数字都来自
[`results/`](results/) 中记录的一次运行。

答案取决于稠密阶段的质量，两种情形在这里都被实测了。使用弱的 LSA 阶段时，
常开的混合融合（blend fusion）相对 BM25 仅提升 +0.0027 nDCG@10（不显著，
配对自助法 p = 0.58），因此在给定惩罚下调优的成本感知路由器会理性地关闭
升级（escalation）。使用 MiniLM 时，并集候选混合融合提升
**+0.0434 nDCG@10**（0.7100 vs 0.6666，95% CI [+0.0221, +0.0651]，
Holm 校正后 p < 0.001），调优后的路由器对 90.7% 的测试查询升级、达到
0.7121——与常开融合的差异*不*显著（p = 0.74）——而预言机（oracle）路由器
把逐查询路由的上限界定在 0.7309，且只对 20.7% 的查询升级。调优路由器与
预言机之间的差距，正是这个基准暴露出的开放问题：一旦融合确实优于 BM25，
单一的 BM25 置信度阈值几乎抓不住可用的路由提升空间。

## 目录

- [概述](#概述)
- [架构](#架构)
- [快速开始](#快速开始)
- [核心结果（BEIR SciFact 测试集，300 条查询，阈值已冻结）](#核心结果beir-scifact-测试集300-条查询阈值已冻结)
- [真实数据基准：BEIR SciFact](#真实数据基准beir-scifact)——弱 LSA 稠密阶段
- [神经稠密基线：BEIR SciFact 上的 all-MiniLM-L6-v2](#神经稠密基线beir-scifact-上的-all-minilm-l6-v2)——强神经稠密阶段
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
包含三项互补的研究：

| 研究 | 数据 | 稠密阶段 | 它隔离出的结论 |
|---|---|---|---|
| 1. 真实数据基准 | BEIR SciFact（5,183 篇摘要；809 条调优 / 300 条测试查询） | TF-IDF/LSA-256（弱，仅用 numpy） | 融合几乎无帮助时的路由经济学：调优后的路由器理性地关闭升级 |
| 2. 神经稠密基线 | BEIR SciFact，完全相同的协议 | `all-MiniLM-L6-v2`（384 维，精确余弦） | 融合确实有帮助时的路由经济学：调优后的路由器几乎对所有查询升级，而预言机显示更好的路由器能抓住的提升空间 |
| 3. 合成原型 | 生成语料（320 篇文档，8 个主题） | 哈希向量（仅标准库） | 精确、可验证的机制：影响力排序的倒排表、可恢复的两阶段遍历、MaxScore/WAND 式上界证书、基于证据的弃权 |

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
5. 在合成原型中，影响力排序的倒排表是最大的收益点（60 个倒排项预算下，
   5 个种子的留出集 Top-1 为 0.965 ± 0.013，而 `doc_id` 顺序为
   0.887 ± 0.025），精确上界证书能在相同准确率下减少升级次数，且在测试
   中零假阳性。

## 架构

系统有一条在线路径——先跑 BM25，仅当置信度信号表明需要时才升级到稠密
融合——和一条离线路径：在调优集上调优融合权重与路由阈值，冻结它们，
然后对留出集只评估一次。合成原型共享同样的两阶段形态，只是用倒排项预算
和精确上界证书替代稠密扫描。

```mermaid
flowchart TD
    subgraph offline["离线：调优与评估（不在测试集上调优）"]
        TUNE["调优集<br/>SciFact 训练集 qrels，809 条查询<br/>（合成原型：dev 集）"]
        TUNE -->|"网格搜索 alpha 与 tau<br/>最大化 nDCG@10 - lambda x 升级率"| PARAMS["冻结的参数<br/>alpha、tau、弃权阈值"]
        PARAMS --> EVAL["留出集评估，仅一次<br/>SciFact 测试集 qrels，300 条查询"]
        EVAL --> OUT["results/*.json + 生成的 *.md<br/>图由 JSON 渲染"]
    end

    subgraph online["在线：逐查询自适应检索"]
        Q["查询"] --> BM25["阶段 1：BM25<br/>倒排索引，k1=1.2，b=0.75<br/>成本 = 访问的倒排项数"]
        BM25 --> CONF{"置信度信号<br/>归一化 top-1 间隔<br/>(s1 - s2) / s1 与 tau 比较"}
        CONF -->|"间隔不低于 tau：<br/>BM25 已自信"| R1["返回 BM25 排序"]
        CONF -->|"间隔低于 tau：升级"| DENSE["阶段 2：稠密扫描，精确余弦<br/>LSA-256 或 MiniLM-L6-v2（384 维）<br/>成本 = 打分的文档数"]
        DENSE --> FUSE["融合<br/>分数混合（alpha）或 RRF（k=60）<br/>BM25 候选或并集候选"]
        FUSE --> R2["返回融合排序"]
        BM25 -.->|"已见词比例<br/>低于阈值"| ABSTAIN["弃权<br/>（域外查询）"]
    end

    PARAMS -.->|"alpha、tau"| CONF
    PARAMS -.->|"alpha"| FUSE
```

组件及其位置：

| 组件 | 位置 | 作用 |
|---|---|---|
| BM25 索引、TF-IDF/LSA 索引、混合/RRF 融合、路由、预言机、自助法、错误分析、弃权 | [`beir_real.py`](beir_real.py) | 真实数据基准核心（仅用固定版本的 numpy） |
| MiniLM 编码器（ONNX 或 sentence-transformers）、精确稠密索引、并集融合 | [`src/efficient_adaptive_retrieval/dense.py`](src/efficient_adaptive_retrieval/dense.py) | 神经稠密阶段 |
| 神经评估协议（调优、交叉验证、显著性、报告） | [`src/efficient_adaptive_retrieval/neural_eval.py`](src/efficient_adaptive_retrieval/neural_eval.py) | 研究 2 的运行器 |
| 类型化配置、日志、统计（K 折交叉验证、Holm、效应量）、绘图、CLI | [`src/efficient_adaptive_retrieval/`](src/efficient_adaptive_retrieval/) | 可安装的包（`adaptive-retrieval` 命令） |
| 合成语料、影响力排序索引、可恢复遍历、上界证书、弃权 | [`adaptive_retrieval.py`](adaptive_retrieval.py) | 研究 3 原型（仅标准库） |
| 单命令运行器 | [`evaluate.py`](evaluate.py)、[`evaluate_real.py`](evaluate_real.py)、[`evaluate_neural.py`](evaluate_neural.py) | 复现每项研究 |
| 记录的结果与图 | [`results/`](results/) | JSON + 生成的 Markdown + PNG 图 |
| 测试（90 个，无需网络或模型下载） | [`tests/`](tests/) | 机制、确定性与协议检查 |

仓库布局：

```text
efficient-adaptive-retrieval/
├── README.md                  # 本文件（英文 + 完整中文翻译）
├── CHANGELOG.md               # 版本历史（当前：0.3.0）
├── CONTRIBUTING.md            # 环境搭建、检查、评估协议规则
├── LICENSE                    # MIT
├── Makefile                   # test / synthetic / beir / neural / figures
├── pyproject.toml             # 包元数据、可选依赖、CLI 入口
├── requirements.txt           # 记录运行所用的固定版本 numpy
├── config.example.toml        # 实验配置（默认值 = 记录的运行）
├── adaptive_retrieval.py      # 合成原型（研究 3）
├── beir_real.py               # BEIR 加载、BM25、LSA、融合、路由（研究 1）
├── evaluate.py                # 合成评估运行器
├── evaluate_real.py           # BEIR SciFact + LSA 运行器
├── evaluate_neural.py         # BEIR SciFact + MiniLM 运行器（研究 2）
├── src/efficient_adaptive_retrieval/
│   ├── cli.py                 # adaptive-retrieval {info,synthetic,beir,neural,figures}
│   ├── config.py              # 类型化的实验/神经配置
│   ├── dense.py               # MiniLM 编码器、精确索引、并集融合
│   ├── neural_eval.py         # 神经研究协议与报告
│   ├── stats.py               # K 折交叉验证、Holm 校正、效应量
│   ├── figures.py             # 由结果 JSON 渲染 results/figures/*.png
│   └── logging_utils.py       # 结构化日志
├── tests/                     # 90 个测试，离线运行
├── results/                   # 记录的 JSON + Markdown 表格 + figures/
└── data/                      # 运行时下载，git 忽略，从不提交
```

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,figures]"        # 包、测试、绘图
.venv/bin/pip install -e ".[neural-onnx]"        # 经 ONNX 使用 MiniLM（无需 PyTorch）
# 或：.venv/bin/pip install -e ".[neural]"       # 经 sentence-transformers 使用 MiniLM

make test          # 90 个测试，无需网络或模型下载
make beir          # BEIR SciFact，LSA 稠密阶段   -> results/beir_scifact.*
make neural        # BEIR SciFact，MiniLM 稠密阶段 -> results/beir_scifact_neural.*
make synthetic     # 合成原型                     -> results/results.*
make figures       # 由结果 JSON 渲染 results/figures/*.png
```

等价地，安装后的 CLI 是 `adaptive-retrieval {info,synthetic,beir,neural,figures}`
（可用 `--config config.toml`，见 [`config.example.toml`](config.example.toml)），
扁平脚本 `evaluate.py` / `evaluate_real.py` / `evaluate_neural.py` 也可以直接
运行。BEIR 数据和模型权重在运行时下载到被 git 忽略的 `data/` 目录，从不
提交到仓库。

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
python3 -m pytest tests/ -q       # 90 个测试（含包/CLI/神经机制）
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
- 路由器是 BM25 置信度上的单一标量阈值。预言机差距表明提升空间存在；
  学习型路由器能否在不对 809 条调优查询过拟合的情况下抓住它，此处未
  测试。
- 稠密阶段将摘要截断在 256 个 token，而 BM25 看到全文；这种不对称是
  被测系统的一部分。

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

- [`CHANGELOG.md`](CHANGELOG.md) —— 版本历史；当前版本 0.3.0。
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
  `results.{json,md}`（合成原型），以及用 `make figures` 由 JSON 文件
  渲染的 `figures/*.png`。
- 数据和模型权重在运行时下载到被 git 忽略的 `data/` 目录，从不提交；
  复用任何数据集前，见真实数据一节的数据与许可说明。
- 许可：本仓库代码为 [MIT](LICENSE)。数据集和模型许可是独立的，在使用
  处文档说明（上文 BEIR SciFact / NFCorpus；`all-MiniLM-L6-v2` 为
  Apache-2.0）。
