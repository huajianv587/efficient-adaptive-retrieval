# Efficient Adaptive Retrieval — Budget-Aware Hybrid Search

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
