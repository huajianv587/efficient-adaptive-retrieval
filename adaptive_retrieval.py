"""Budget-aware adaptive hybrid retrieval (pure Python, stdlib only).

Research prototype for resource-constrained efficient and adaptive AI:
hybrid BM25 + hashing-vector retrieval where per-query compute is
metered in deterministic units (posting entries visited + documents
scored) and adapted to each query via:

  1. Impact-ordered posting lists (optional ablation vs. doc-ID order)
     so a posting budget visits the highest-BM25 postings first and
     avoids topic-ID ordering bias.
  2. True incremental, resumable two-stage traversal so stage 2 picks
     up exactly where stage 1 stopped without re-walking stage-1
     postings or recomputing stage-1 cosines.
  3. Exact MaxScore/WAND-style upper-bound certificates for early exit,
     an exhaustion guard so stage 2 never runs when all postings are
     already visited, and a rank-1/rank-2 margin heuristic.
  4. Evidence-based abstention using IDF-normalized top BM25 score
     (with unseen query terms penalized at maximum IDF).

This is a synthetic-data prototype. It is NOT reinforcement learning,
NOT a generative model, and NOT a production system. Thresholds are
scalar heuristics tuned on a dev split only and frozen for held-out
evaluation. See README.md.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

TOKEN_RE = re.compile(r"[a-z0-9]+")
PostingOrder = Literal["impact", "doc_id"]
QueryCategory = Literal["in_scope", "oos_unseen", "oos_mixed"]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------- corpus

TOPIC_VOCAB: dict[str, list[str]] = {
    "cardiology": "heart cardiac artery ventricle atrial coronary aorta valve "
                  "myocardial hypertension arrhythmia stent echocardiogram "
                  "systolic diastolic pericardium".split(),
    "oncology": "tumour cancer carcinoma chemotherapy metastasis biopsy "
                "radiotherapy melanoma lymphoma sarcoma remission malignancy "
                "oncologist screening prognosis".split(),
    "neurology": "neuron cortex synapse seizure epilepsy migraine dementia "
                 "cerebral spinal axon dendrite cognition tremor "
                 "neuropathy electroencephalogram".split(),
    "finance": "portfolio dividend equity bond yield inflation mortgage "
               "ledger audit fiscal revenue deficit treasury capital "
               "liquidity underwriting".split(),
    "climate": "carbon emission glacier rainfall drought monsoon methane "
               "sequestration biodiversity erosion watershed albedo "
               "permafrost cyclone stratosphere".split(),
    "robotics": "actuator servo kinematics gripper lidar odometry torque "
                "proprioception manipulator chassis gyroscope encoder "
                "teleoperation payload locomotion".split(),
    "linguistics": "phoneme syntax morphology semantics pragmatics corpus "
                   "lexicon dialect prosody grapheme inflection etymology "
                   "bilingual orthography discourse".split(),
    "astronomy": "telescope orbit exoplanet nebula supernova redshift "
                 "asteroid comet parallax luminosity accretion quasar "
                 "eclipse magnetosphere perihelion".split(),
}

# Ambiguous terms shared by topic pairs: makes retrieval non-trivial.
SHARED_VOCAB: dict[tuple[str, str], list[str]] = {
    ("cardiology", "oncology"): "clinical patient therapy diagnosis".split(),
    ("neurology", "linguistics"): "language processing signal pattern".split(),
    ("finance", "climate"): "risk market policy investment".split(),
    ("robotics", "astronomy"): "sensor control navigation system".split(),
}

COMMON_VOCAB = (
    "study report analysis results method data observed measured sample "
    "effect model approach recent evidence general specific level change"
).split()

UNSEEN_VOCAB = (
    "sourdough marinade saute garnish skillet simmer seasoning whisk "
    "knead caramelise julienne broth ladle"
).split()


@dataclass(frozen=True)
class Document:
    doc_id: int
    topic: str
    text: str


@dataclass(frozen=True)
class Query:
    text: str
    topic: str | None  # None = out of scope (no relevant documents)
    category: QueryCategory = "in_scope"


@dataclass(frozen=True)
class BenchmarkSplit:
    seed: int
    docs: list[Document]
    dev_queries: list[Query]
    held_out_queries: list[Query]


def _shared_terms(topic: str) -> list[str]:
    terms: list[str] = []
    for (a, b), words in SHARED_VOCAB.items():
        if topic in (a, b):
            terms.extend(words)
    return terms


def _all_shared_terms() -> list[str]:
    terms: list[str] = []
    for words in SHARED_VOCAB.values():
        terms.extend(words)
    return terms


def _query_key(text: str) -> frozenset[str]:
    return frozenset(tokenize(text))


def generate_docs(seed: int = 20261228,
                  docs_per_topic: int = 40) -> list[Document]:
    """Generate the deterministic synthetic corpus.

    Documents are intentionally ordered by topic ID (0..docs_per_topic-1
    for the first topic alphabetically, etc.) so that ablations between
    naive doc-ID posting order and impact-ordered postings clearly expose
    ordering bias under tight budgets.
    """
    rng = random.Random(seed)
    topics = sorted(TOPIC_VOCAB)
    docs: list[Document] = []
    doc_id = 0
    for topic in topics:
        vocab = TOPIC_VOCAB[topic]
        # Zipf-ish weights so some terms are much more frequent.
        weights = [1.0 / (i + 1) for i in range(len(vocab))]
        shared = _shared_terms(topic)
        others = [t for t in topics if t != topic]
        for _ in range(docs_per_topic):
            length = rng.randint(40, 80)
            tokens: list[str] = []
            for _ in range(length):
                r = rng.random()
                if r < 0.45:
                    tokens.append(rng.choices(vocab, weights=weights)[0])
                elif r < 0.60 and shared:
                    tokens.append(rng.choice(shared))
                elif r < 0.85:
                    tokens.append(rng.choice(COMMON_VOCAB))
                else:
                    tokens.append(rng.choice(TOPIC_VOCAB[rng.choice(others)]))
            rng.shuffle(tokens)
            docs.append(Document(doc_id, topic, " ".join(tokens)))
            doc_id += 1
    return docs


def _sample_queries(
    rng: random.Random,
    queries_per_topic: int,
    oos_unseen: int,
    oos_mixed: int,
    forbidden_keys: set[frozenset[str]],
) -> list[Query]:
    """Sample unique queries disjoint from `forbidden_keys`."""
    topics = sorted(TOPIC_VOCAB)
    all_shared = _all_shared_terms()
    used = set(forbidden_keys)
    queries: list[Query] = []

    def _draw_unique(builder, max_attempts: int = 500) -> str:
        for _ in range(max_attempts):
            text = builder()
            key = _query_key(text)
            if key and key not in used:
                used.add(key)
                return text
        raise RuntimeError(
            "Unable to sample enough unique queries disjoint from existing splits"
        )

    for topic in topics:
        vocab = TOPIC_VOCAB[topic]
        weights = [1.0 / (i + 1) for i in range(len(vocab))]
        shared = _shared_terms(topic)
        for _ in range(queries_per_topic):
            def build_in_scope() -> str:
                n_terms = rng.randint(2, 4)
                terms: list[str] = []
                for _ in range(n_terms):
                    if shared and rng.random() < 0.35:
                        terms.append(rng.choice(shared))
                    else:
                        terms.append(rng.choices(vocab, weights=weights)[0])
                return " ".join(dict.fromkeys(terms))

            queries.append(Query(_draw_unique(build_in_scope), topic, "in_scope"))

    for _ in range(oos_unseen):
        def build_oos_unseen() -> str:
            terms = rng.sample(UNSEEN_VOCAB, rng.randint(3, 4))
            if rng.random() < 0.5:
                terms.append(rng.choice(COMMON_VOCAB))
            return " ".join(dict.fromkeys(terms))

        queries.append(Query(_draw_unique(build_oos_unseen), None, "oos_unseen"))

    for _ in range(oos_mixed):
        def build_oos_mixed() -> str:
            # Mixes unseen culinary terms with real in-corpus common and
            # shared terms so the index DOES return candidate documents,
            # forcing abstention to rely on evidence strength rather than
            # empty posting lists.
            terms = rng.sample(UNSEEN_VOCAB, rng.randint(1, 2))
            terms.append(rng.choice(all_shared))
            terms.append(rng.choice(COMMON_VOCAB))
            rng.shuffle(terms)
            return " ".join(dict.fromkeys(terms))

        queries.append(Query(_draw_unique(build_oos_mixed), None, "oos_mixed"))

    rng.shuffle(queries)
    return queries


def generate_corpus(
    seed: int = 20261228,
    docs_per_topic: int = 40,
    queries_per_topic: int = 25,
    oos_queries: int = 40,
) -> tuple[list[Document], list[Query]]:
    """Deterministic synthetic corpus + labelled single-split queries.

    Out-of-scope queries are split evenly into `oos_unseen` (pure unseen
    vocabulary + optional common filler) and `oos_mixed` (unseen terms
    combined with in-corpus shared and common terms).
    """
    docs = generate_docs(seed=seed, docs_per_topic=docs_per_topic)
    q_rng = random.Random(seed + 1)
    oos_unseen = oos_queries // 2
    oos_mixed = oos_queries - oos_unseen
    queries = _sample_queries(
        q_rng,
        queries_per_topic=queries_per_topic,
        oos_unseen=oos_unseen,
        oos_mixed=oos_mixed,
        forbidden_keys=set(),
    )
    return docs, queries


def generate_benchmark(
    seed: int = 20261228,
    docs_per_topic: int = 40,
    dev_queries_per_topic: int = 20,
    held_out_queries_per_topic: int = 30,
    dev_oos_unseen: int = 20,
    dev_oos_mixed: int = 20,
    held_out_oos_unseen: int = 30,
    held_out_oos_mixed: int = 30,
) -> BenchmarkSplit:
    """Generate a synthetic corpus with disjoint dev and held-out query splits.

    Enforces zero canonical-token-set overlap both within each split and
    between `dev_queries` and `held_out_queries`.
    """
    docs = generate_docs(seed=seed, docs_per_topic=docs_per_topic)
    dev_rng = random.Random(seed + 101)
    dev_queries = _sample_queries(
        dev_rng,
        queries_per_topic=dev_queries_per_topic,
        oos_unseen=dev_oos_unseen,
        oos_mixed=dev_oos_mixed,
        forbidden_keys=set(),
    )
    dev_keys = {_query_key(q.text) for q in dev_queries}

    held_out_rng = random.Random(seed + 202)
    held_out_queries = _sample_queries(
        held_out_rng,
        queries_per_topic=held_out_queries_per_topic,
        oos_unseen=held_out_oos_unseen,
        oos_mixed=held_out_oos_mixed,
        forbidden_keys=dev_keys,
    )
    return BenchmarkSplit(
        seed=seed,
        docs=docs,
        dev_queries=dev_queries,
        held_out_queries=held_out_queries,
    )


# ---------------------------------------------------------------- index

@dataclass
class Cost:
    postings_visited: int = 0
    docs_scored: int = 0
    stages: int = 0

    @property
    def total_units(self) -> int:
        return self.postings_visited + self.docs_scored

    def add(self, other: "Cost") -> None:
        self.postings_visited += other.postings_visited
        self.docs_scored += other.docs_scored
        self.stages += other.stages


@dataclass
class SearchResult:
    ranked: list[tuple[int, float]]  # (doc_id, hybrid score), best first
    cost: Cost
    evidence: float  # top raw BM25 / sum of query-term idf
    confidence: float  # normalized margin between rank 1 and rank 2
    abstained: bool = False
    terms_used: int = 0
    exhausted: bool = False  # True if all postings of known terms were visited
    rank1_certified: bool = False  # Exact upper-bound guarantee for rank-1
    bm25_rank1_certified: bool = False  # Exact guarantee for BM25 rank-1
    exit_reason: str = "full"


@dataclass
class _TraversalState:
    """Resumable cursor over a query's posting lists."""

    known: list[str]
    lists: list[list[tuple[int, float]]]
    idf_sum: float
    alpha: float
    k: int
    posting_order: PostingOrder
    q_sparse: list[tuple[int, float]]
    offsets: list[int]
    term_idx: int = 0
    terms_used: int = 0
    visited: int = 0
    stages: int = 0
    bm25: dict[int, float] = None  # type: ignore[assignment]
    doc_mask: dict[int, int] = None  # type: ignore[assignment]
    doc_cos: dict[int, float] = None  # type: ignore[assignment]
    doc_order_touched: list[int] = None  # type: ignore[assignment]
    last_max_bm25: float = 0.0

    def __post_init__(self) -> None:
        if self.bm25 is None:
            self.bm25 = {}
        if self.doc_mask is None:
            self.doc_mask = {}
        if self.doc_cos is None:
            self.doc_cos = {}
        if self.doc_order_touched is None:
            self.doc_order_touched = []

    @property
    def exhausted(self) -> bool:
        return self.term_idx >= len(self.known)


class HybridRetriever:
    """BM25 over an inverted index + hashing-vector cosine, hybrid-scored.

    Compute is metered in deterministic units (posting entries visited +
    documents scored) rather than wall-clock time, so accuracy-vs-cost
    tradeoffs are reproducible. Query terms are processed in decreasing-IDF
    order. Each term's posting list is pre-sorted in either:

      - `"impact"` order: descending BM25 contribution (eliminates doc-ID
        topic bias and enables tight MaxScore-style upper bounds).
      - `"doc_id"` order: ascending doc ID (baseline for ablation).
    """

    def __init__(
        self,
        docs: list[Document],
        dim: int = 128,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.docs = docs
        self.dim = dim
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_tokens = [tokenize(d.text) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / self.n if self.n else 0.0

        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        for doc, tokens in zip(docs, self.doc_tokens):
            for term, tf in Counter(tokens).items():
                self.postings[term][doc.doc_id] = tf

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for term, post in self.postings.items()
        }
        self.unseen_idf = math.log(1.0 + (self.n + 0.5) / 0.5)

        # Precompute per-term BM25 contributions and both posting orderings.
        self._doc_len_by_id = {d.doc_id: dl for d, dl in zip(docs, self.doc_len)}
        self.posting_lists_docid: dict[str, list[tuple[int, float]]] = {}
        self.posting_lists_impact: dict[str, list[tuple[int, float]]] = {}
        for term, post in self.postings.items():
            scored_post = [
                (doc_id, self._bm25_term(term, doc_id, tf))
                for doc_id, tf in post.items()
            ]
            self.posting_lists_docid[term] = sorted(scored_post, key=lambda x: x[0])
            self.posting_lists_impact[term] = sorted(
                scored_post, key=lambda x: (-x[1], x[0])
            )

        self.doc_vectors: dict[int, list[float]] = {
            doc.doc_id: self._embed(tokens)
            for doc, tokens in zip(docs, self.doc_tokens)
        }

    def _hash_token_counts(self, tokens: list[str]) -> dict[int, float]:
        accum: dict[int, float] = defaultdict(float)
        for term, tf in Counter(tokens).items():
            digest = hashlib.md5(term.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            accum[idx] += sign * (1.0 + math.log(tf))
        return accum

    def _embed(self, tokens: list[str]) -> list[float]:
        accum = self._hash_token_counts(tokens)
        vec = [0.0] * self.dim
        norm = math.sqrt(sum(v * v for v in accum.values())) or 1.0
        for idx, val in accum.items():
            vec[idx] = val / norm
        return vec

    def _embed_sparse(self, tokens: list[str]) -> list[tuple[int, float]]:
        accum = self._hash_token_counts(tokens)
        norm = math.sqrt(sum(v * v for v in accum.values())) or 1.0
        return [(idx, val / norm) for idx, val in accum.items()]

    def _bm25_term(self, term: str, doc_id: int, tf: int) -> float:
        if self.avgdl <= 0.0:
            return 0.0
        dl = self._doc_len_by_id[doc_id]
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
        return self.idf[term] * tf * (self.k1 + 1.0) / denom

    def _sparse_cosine_pos(
        self, q_sparse: list[tuple[int, float]], doc_id: int
    ) -> float:
        dvec = self.doc_vectors[doc_id]
        dot = sum(qval * dvec[idx] for idx, qval in q_sparse)
        return dot if dot > 0.0 else 0.0

    def _start_traversal(
        self,
        query_text: str,
        k: int = 10,
        alpha: float = 0.7,
        posting_order: PostingOrder = "impact",
    ) -> _TraversalState:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if posting_order not in ("impact", "doc_id"):
            raise ValueError(
                f"posting_order must be 'impact' or 'doc_id', got {posting_order!r}"
            )
        terms = list(dict.fromkeys(tokenize(query_text)))
        known = [t for t in terms if t in self.postings]
        # Process most discriminative terms first so budget goes where it matters.
        known.sort(key=lambda t: (-self.idf[t], t))
        idf_sum = sum(self.idf.get(t, self.unseen_idf) for t in terms)
        plists = (
            self.posting_lists_impact
            if posting_order == "impact"
            else self.posting_lists_docid
        )
        lists = [plists[t] for t in known]
        q_sparse = self._embed_sparse(terms)
        return _TraversalState(
            known=known,
            lists=lists,
            idf_sum=idf_sum,
            alpha=alpha,
            k=k,
            posting_order=posting_order,
            q_sparse=q_sparse,
            offsets=[0] * len(known),
        )

    def _compute_certificates(
        self,
        state: _TraversalState,
        scored: list[tuple[int, float]],
        max_bm25: float,
    ) -> tuple[bool, bool]:
        """Compute exact upper-bound rank-1 certificates.

        Returns `(rank1_certified, bm25_rank1_certified)`.
        Only impact-ordered lists provide tight remaining upper bounds
        from the next unvisited entry without scanning unvisited entries.
        When all postings are exhausted, both certificates are exact True.
        """
        if not scored:
            return False, False
        if state.exhausted:
            return True, True
        if state.posting_order != "impact":
            return False, False

        rem: list[tuple[int, float]] = []
        unseen_upper = 0.0
        for i, plist in enumerate(state.lists):
            off = state.offsets[i]
            if off < len(plist):
                ub = plist[off][1]
                if ub > 0.0:
                    rem.append((1 << i, ub))
                    unseen_upper += ub

        # 1. Exact BM25 rank-1 certificate.
        best_bm25_doc, best_bm25_val = max(
            state.bm25.items(), key=lambda x: (x[1], -x[0])
        )
        bm25_cert = best_bm25_val > unseen_upper
        max_possible_bm25 = max(max_bm25, unseen_upper)
        if bm25_cert or state.alpha < 1.0:
            for doc_id, raw in state.bm25.items():
                mask = state.doc_mask[doc_id]
                ub = raw + sum(val for bit, val in rem if not (mask & bit))
                if ub > max_possible_bm25:
                    max_possible_bm25 = ub
                if doc_id != best_bm25_doc:
                    if doc_id < best_bm25_doc:
                        if ub >= best_bm25_val:
                            bm25_cert = False
                    else:
                        if ub > best_bm25_val:
                            bm25_cert = False

        if state.alpha == 1.0:
            return bm25_cert, bm25_cert

        # 2. Exact hybrid rank-1 certificate accounting for final_max_bm25
        #    in [max_bm25, max_possible_bm25] and unseen cosine <= 1.0.
        best_h_doc = scored[0][0]
        best_h_bm25 = state.bm25[best_h_doc]
        best_h_cos = state.doc_cos[best_h_doc]
        alpha = state.alpha
        one_minus = 1.0 - alpha

        def _delta_beats(delta_bm25_ub: float, delta_cos: float,
                         tie_loses: bool) -> bool:
            if max_bm25 <= 0.0:
                return True
            if delta_bm25_ub >= 0.0:
                scaled = delta_bm25_ub / max_bm25
            else:
                scaled = delta_bm25_ub / max(max_possible_bm25, max_bm25)
            diff_ub = alpha * scaled + one_minus * delta_cos
            if tie_loses:
                return diff_ub >= 0.0
            return diff_ub > 0.0

        # Check all completely unseen documents (worst-case cos = 1.0).
        if _delta_beats(unseen_upper - best_h_bm25, 1.0 - best_h_cos, tie_loses=True):
            return False, bm25_cert

        # Check all other scored documents (cosine already known exactly).
        for doc_id, raw in state.bm25.items():
            if doc_id == best_h_doc:
                continue
            mask = state.doc_mask[doc_id]
            ub = raw + sum(val for bit, val in rem if not (mask & bit))
            delta_cos = state.doc_cos[doc_id] - best_h_cos
            if _delta_beats(
                ub - best_h_bm25, delta_cos, tie_loses=(doc_id < best_h_doc)
            ):
                return False, bm25_cert

        return True, bm25_cert

    def _advance_traversal(
        self,
        state: _TraversalState,
        budget_postings: int | None,
        exit_reason: str,
    ) -> SearchResult:
        if budget_postings is not None and budget_postings < 0:
            raise ValueError(
                f"budget_postings must be >= 0 or None, got {budget_postings}"
            )
        state.stages += 1
        bm25 = state.bm25
        doc_mask = state.doc_mask
        doc_cos = state.doc_cos
        q_sparse = state.q_sparse

        while state.term_idx < len(state.known):
            if budget_postings is not None and state.visited >= budget_postings:
                break
            plist = state.lists[state.term_idx]
            offset = state.offsets[state.term_idx]
            if offset == 0 and offset < len(plist):
                state.terms_used += 1
            bit = 1 << state.term_idx
            while offset < len(plist):
                if budget_postings is not None and state.visited >= budget_postings:
                    break
                doc_id, term_score = plist[offset]
                offset += 1
                state.visited += 1
                prev = bm25.get(doc_id)
                if prev is None:
                    bm25[doc_id] = term_score
                    doc_mask[doc_id] = bit
                    doc_cos[doc_id] = (
                        self._sparse_cosine_pos(q_sparse, doc_id)
                        if state.alpha < 1.0
                        else 0.0
                    )
                else:
                    bm25[doc_id] = prev + term_score
                    doc_mask[doc_id] |= bit
            state.offsets[state.term_idx] = offset
            if offset >= len(plist):
                state.term_idx += 1

        cost = Cost(
            postings_visited=state.visited,
            docs_scored=len(bm25),
            stages=state.stages,
        )
        if not bm25 or state.k <= 0:
            return SearchResult(
                ranked=[],
                cost=cost,
                evidence=0.0,
                confidence=0.0,
                terms_used=state.terms_used,
                exhausted=state.exhausted,
                rank1_certified=False,
                bm25_rank1_certified=False,
                exit_reason="no_matches" if not bm25 else exit_reason,
            )

        max_bm25 = max(bm25.values()) or 1.0
        state.last_max_bm25 = max_bm25
        alpha = state.alpha
        if alpha == 1.0:
            scored = [
                (doc_id, raw / max_bm25) for doc_id, raw in bm25.items()
            ]
        else:
            one_minus = 1.0 - alpha
            inv_max = 1.0 / max_bm25
            scored = [
                (doc_id, alpha * (raw * inv_max) + one_minus * doc_cos[doc_id])
                for doc_id, raw in bm25.items()
            ]
        scored.sort(key=lambda x: (-x[1], x[0]))

        evidence = max_bm25 / state.idf_sum if state.idf_sum > 0 else 0.0
        if len(scored) >= 2 and scored[0][1] > 0:
            confidence = (scored[0][1] - scored[1][1]) / scored[0][1]
        else:
            confidence = 1.0 if scored else 0.0

        rank1_cert, bm25_cert = self._compute_certificates(state, scored, max_bm25)
        reason = exit_reason
        if exit_reason == "budget" and state.exhausted:
            reason = "full"

        return SearchResult(
            ranked=scored[: state.k],
            cost=cost,
            evidence=evidence,
            confidence=confidence,
            terms_used=state.terms_used,
            exhausted=state.exhausted,
            rank1_certified=rank1_cert,
            bm25_rank1_certified=bm25_cert,
            exit_reason=reason,
        )

    def search(
        self,
        query_text: str,
        k: int = 10,
        alpha: float = 0.7,
        budget_postings: int | None = None,
        posting_order: PostingOrder = "impact",
    ) -> SearchResult:
        """Single-stage hybrid search.

        `alpha=1.0` is BM25-only; `alpha=0.0` is hashing-vector cosine only
        (restricted to candidates matched by BM25 postings).
        `budget_postings=None` visits all postings of all known query terms.
        """
        state = self._start_traversal(
            query_text, k=k, alpha=alpha, posting_order=posting_order
        )
        reason = "full" if budget_postings is None else "budget"
        return self._advance_traversal(state, budget_postings, exit_reason=reason)


# ---------------------------------------------------------------- policy

@dataclass(frozen=True)
class AdaptivePolicy:
    """Confidence-adaptive two-stage compute allocation with abstention.

    Stage 1 spends a small posting budget using a resumable cursor:
      1. Abstain if evidence < `abstain_evidence` (unless stage 2 can still
         find stronger postings? We abstain immediately on stage 1 if
         weak evidence fails the threshold, keeping abstention cheap).
      2. Exit early if all postings are exhausted (exhaustion guard), if
         `use_bound_certificate` is enabled and an exact upper-bound
         certificate holds, or if rank-1/rank-2 margin >= `early_exit_confidence`.
      3. Otherwise resume stage 2 from stage 1's cursor up to `stage2_budget`.

    Thresholds are scalar heuristics tuned on a dev split only; there is
    no RL, no gradient optimization, and no learned policy model.
    """

    stage1_budget: int = 60
    stage2_budget: int = 250
    abstain_evidence: float = 0.35
    early_exit_confidence: float = 0.025
    alpha: float = 0.7
    k: int = 10
    posting_order: PostingOrder = "impact"
    use_exhaustion_guard: bool = True
    use_bound_certificate: bool = False
    use_bm25_certificate: bool = False

    def run(self, retriever: HybridRetriever, query_text: str) -> SearchResult:
        if self.stage2_budget < self.stage1_budget:
            raise ValueError(
                f"stage2_budget ({self.stage2_budget}) must be >= "
                f"stage1_budget ({self.stage1_budget})"
            )
        state = retriever._start_traversal(
            query_text,
            k=self.k,
            alpha=self.alpha,
            posting_order=self.posting_order,
        )
        first = retriever._advance_traversal(
            state, self.stage1_budget, exit_reason="stage1"
        )
        if not first.ranked or first.evidence < self.abstain_evidence:
            first.abstained = True
            first.ranked = []
            first.exit_reason = "abstain"
            return first

        if self.use_exhaustion_guard and first.exhausted:
            first.exit_reason = "early_exit_exhausted"
            return first

        if self.use_bound_certificate and first.rank1_certified:
            first.exit_reason = "early_exit_bound"
            return first

        if self.use_bm25_certificate and first.bm25_rank1_certified:
            first.exit_reason = "early_exit_bound"
            return first

        if first.confidence >= self.early_exit_confidence:
            first.exit_reason = "early_exit_margin"
            return first

        # Resume directly from stage 1's cursor — zero duplicated posting visits.
        second = retriever._advance_traversal(
            state, self.stage2_budget, exit_reason="escalated"
        )
        if not second.ranked or second.evidence < self.abstain_evidence:
            second.abstained = True
            second.ranked = []
            second.exit_reason = "escalated_abstain"
        return second
