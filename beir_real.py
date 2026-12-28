"""Real-data evaluation on BEIR SciFact (+ NFCorpus queries as cross-domain OOS).

Methods (no learned neural model, no external API):
  * BM25 over an inverted index implemented here (k1=1.2, b=0.75).
  * Dense = TF-IDF (sublinear tf, min_df=2) + truncated SVD (LSA, 128 dims,
    randomized SVD with a fixed seed, implemented with numpy only).
  * Fusion = score blend of BM25 top-100 (normalised by top score) with dense
    cosine, weight alpha tuned on the tuning split. (Equal-weight RRF was
    tried first and was much worse on the tuning split, because the LSA
    ranking is far weaker than BM25 here; see README.)
  * A small English stopword list is removed before indexing/querying
    (standard BM25 preprocessing; on the tuning split it cut mean postings
    visited ~5x with no nDCG loss).
  * Adaptive routing = run BM25 first; accept its ranking when the normalised
    top-1 margin (s1-s2)/s1 is at least a threshold tuned on the tuning split,
    otherwise escalate to fusion (which pays the dense full-corpus scan).
  * Abstention score = fraction of distinct query terms present in the corpus
    vocabulary (chosen over the BM25 evidence ratio on the tuning split:
    balanced accuracy 0.666 vs 0.622); threshold tuned on tuning-split
    in-scope queries vs. NFCorpus dev queries, evaluated on held-out queries.

Data is downloaded from the official BEIR distribution and is NOT committed
to this repository (see .gitignore). Licence notes are in README.md; the
licence situation for these datasets is not a single clean SPDX identifier,
so treat the data as research-use and check upstream terms before reuse.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptive_retrieval import tokenize as _tokenize_raw

STOPWORDS = frozenset(
    "a an the of in on for and or to with by is are was were be been as at "
    "from that this it its not no than then so such into over under between".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _tokenize_raw(text) if t not in STOPWORDS]

BEIR_BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DATASETS = ("scifact", "nfcorpus", "arguana")


# ------------------------------------------------------------------ download
def download_dataset(name: str, data_dir: Path) -> Path:
    """Download + unzip one BEIR dataset into data_dir/<name>/ (idempotent)."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, expected one of {DATASETS}")
    dest = data_dir / name
    if (dest / "corpus.jsonl").exists() and (dest / "queries.jsonl").exists():
        return dest
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    url = f"{BEIR_BASE}/{name}.zip"
    print(f"Downloading {url} -> {zip_path}")
    urllib.request.urlretrieve(url, zip_path)  # noqa: S310 - fixed BEIR host
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    print(f"  sha256={digest}  bytes={zip_path.stat().st_size}")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (data_dir / member.filename).resolve()
            if not str(target).startswith(str(data_dir.resolve())):
                raise ValueError(f"unsafe path in zip: {member.filename}")
        zf.extractall(data_dir)
    if not (dest / "corpus.jsonl").exists():
        raise FileNotFoundError(f"corpus.jsonl missing after extracting {zip_path}")
    return dest


# -------------------------------------------------------------------- loader
@dataclass
class BeirData:
    doc_ids: list[str]
    doc_texts: list[str]          # title + " " + text
    queries: dict[str, str]       # qid -> text
    qrels: dict[str, dict[str, dict[str, int]]]  # split -> qid -> docid -> rel


def load_beir(path: Path) -> BeirData:
    doc_ids, doc_texts = [], []
    with open(path / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            doc_texts.append(((row.get("title") or "") + " " + (row.get("text") or "")).strip())
    queries = {}
    with open(path / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            queries[str(row["_id"])] = row.get("text") or ""
    qrels: dict[str, dict[str, dict[str, int]]] = {}
    for tsv in sorted((path / "qrels").glob("*.tsv")):
        split: dict[str, dict[str, int]] = defaultdict(dict)
        lines = tsv.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:  # header: query-id corpus-id score
            if not line.strip():
                continue
            qid, docid, score = line.split("\t")[:3]
            split[qid][docid] = int(score)
        qrels[tsv.stem] = dict(split)
    return BeirData(doc_ids, doc_texts, queries, qrels)


# ---------------------------------------------------------------------- BM25
class BM25Index:
    def __init__(self, doc_ids: list[str], doc_texts: list[str],
                 k1: float = 1.2, b: float = 0.75):
        self.doc_ids = doc_ids
        self.k1, self.b = k1, b
        self.n = len(doc_ids)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(self.n, dtype=np.float64)
        for idx, text in enumerate(doc_texts):
            tokens = tokenize(text)
            self.doc_len[idx] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.postings[term].append((idx, tf))
        self.avg_len = float(self.doc_len.mean()) if self.n else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n - len(pl) + 0.5) / (len(pl) + 0.5))
            for term, pl in self.postings.items()
        }
        self.max_idf = max(self.idf.values()) if self.idf else 0.0

    def search(self, query: str, top_k: int = 100) -> tuple[list[tuple[str, float]], int, float, float]:
        """Return (ranked, postings_visited, evidence, seen_term_fraction).
        Evidence = top BM25 / sum(query-term IDF), unseen terms at max IDF;
        it can exceed 1 because the BM25 tf factor can exceed 1."""
        terms = list(dict.fromkeys(tokenize(query)))  # distinct, order-stable
        scores: dict[int, float] = defaultdict(float)
        visited = 0
        for term in terms:
            pl = self.postings.get(term)
            if not pl:
                continue
            visited += len(pl)
            idf = self.idf[term]
            for idx, tf in pl:
                norm = 1.0 - self.b + self.b * (self.doc_len[idx] / self.avg_len)
                scores[idx] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        ranked_idx = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        ranked = [(self.doc_ids[i], float(s)) for i, s in ranked_idx]
        denom = sum(self.idf.get(t, self.max_idf) for t in terms)
        evidence = (ranked[0][1] / denom) if ranked and denom > 0 else 0.0
        seen = (sum(1 for t in terms if t in self.idf) / len(terms)) if terms else 0.0
        return ranked, visited, evidence, seen


# ----------------------------------------------------------------- TF-IDF LSA
class LsaIndex:
    """TF-IDF + truncated SVD (randomized, fixed seed). Cosine over LSA space."""

    def __init__(self, doc_ids: list[str], doc_texts: list[str],
                 dim: int = 128, min_df: int = 2, seed: int = 0):
        self.doc_ids = doc_ids
        self.dim = dim
        tokenised = [Counter(tokenize(t)) for t in doc_texts]
        df: Counter[str] = Counter()
        for counts in tokenised:
            df.update(counts.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(
            t for t, c in df.items() if c >= min_df))}
        n, v = len(doc_ids), len(self.vocab)
        self.idf = np.zeros(v)
        for term, i in self.vocab.items():
            self.idf[i] = math.log((n + 1.0) / (df[term] + 1.0)) + 1.0
        # Sparse TF-IDF matrix in CSR-ish form (per-doc index/value arrays).
        self.rows: list[tuple[np.ndarray, np.ndarray]] = []
        for counts in tokenised:
            items = [(self.vocab[t], c) for t, c in counts.items() if t in self.vocab]
            if not items:
                self.rows.append((np.empty(0, dtype=int), np.empty(0)))
                continue
            idx = np.array([i for i, _ in items], dtype=int)
            vals = (1.0 + np.log(np.array([c for _, c in items], dtype=float))) * self.idf[idx]
            norm = np.linalg.norm(vals)
            self.rows.append((idx, vals / norm if norm else vals))
        self.doc_emb, self.components = self._randomized_svd(dim, seed)

    def _matmul(self, mat: np.ndarray) -> np.ndarray:
        """A (docs x vocab) @ mat (vocab x m) -> docs x m."""
        out = np.zeros((len(self.rows), mat.shape[1]))
        for d, (idx, vals) in enumerate(self.rows):
            if len(idx):
                out[d] = vals @ mat[idx]
        return out

    def _rmatmul(self, mat: np.ndarray) -> np.ndarray:
        """A.T (vocab x docs) @ mat (docs x m) -> vocab x m."""
        out = np.zeros((len(self.vocab), mat.shape[1]))
        for d, (idx, vals) in enumerate(self.rows):
            if len(idx):
                np.add.at(out, idx, vals[:, None] * mat[d][None, :])
        return out

    def _randomized_svd(self, dim: int, seed: int):
        rng = np.random.default_rng(seed)
        oversample = 10
        omega = rng.standard_normal((len(self.vocab), dim + oversample))
        y = self._matmul(omega)
        for _ in range(2):  # power iterations
            y, _ = np.linalg.qr(y)
            y = self._matmul(self._rmatmul(y))
        q, _ = np.linalg.qr(y)
        b = self._rmatmul(q).T                    # (dim+oversample) x vocab
        u_hat, s, vt = np.linalg.svd(b, full_matrices=False)
        doc_emb = (q @ u_hat[:, :dim]) * s[:dim]  # U_k * S_k
        norms = np.linalg.norm(doc_emb, axis=1, keepdims=True)
        doc_emb = doc_emb / np.where(norms == 0, 1.0, norms)
        return doc_emb, vt[:dim].T.copy()         # components: vocab x dim

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        counts = Counter(t for t in tokenize(query) if t in self.vocab)
        if not counts:
            return []
        idx = np.array([self.vocab[t] for t in counts], dtype=int)
        vals = (1.0 + np.log(np.array(list(counts.values()), dtype=float))) * self.idf[idx]
        q = vals @ self.components[idx]           # fold-in: q_tfidf @ V_k
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        sims = self.doc_emb @ (q / norm)
        top = np.argsort(-sims)[:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top]


# --------------------------------------------------------------------- fusion
def blend_fuse(bm25_ranked: list[tuple[str, float]],
               dense_ranked: list[tuple[str, float]],
               alpha: float = 0.85, top_k: int = 100) -> list[tuple[str, float]]:
    """alpha * (bm25 / top_bm25) + (1-alpha) * max(dense_cosine, 0),
    over the BM25 candidate set (dense-only docs scored 0 on the BM25 term
    in tuning-split experiments never entered the top-10, so the candidate
    set is kept BM25-only and stated as a limitation)."""
    if not bm25_ranked:
        return list(dense_ranked[:top_k])
    dense_scores = dict(dense_ranked)
    top = bm25_ranked[0][1] or 1.0
    scored = [(d, alpha * s / top + (1 - alpha) * max(dense_scores.get(d, 0.0), 0.0))
              for d, s in bm25_ranked]
    return sorted(scored, key=lambda kv: (-kv[1], kv[0]))[:top_k]



def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60,
             top_k: int = 100) -> list[tuple[str, float]]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]


# -------------------------------------------------------------------- metrics
def query_metrics(ranked_ids: list[str], rels: dict[str, int]) -> dict[str, float]:
    """nDCG@10, Recall@10/100, Success@1 (Top-1 relevant), MRR@10 for one query."""
    gains = [rels.get(d, 0) for d in ranked_ids]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    ideal = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    n_rel = sum(1 for g in rels.values() if g > 0)
    hit10 = sum(1 for g in gains[:10] if g > 0)
    hit100 = sum(1 for g in gains[:100] if g > 0)
    mrr = next((1.0 / (i + 1) for i, g in enumerate(gains[:10]) if g > 0), 0.0)
    return {
        "ndcg@10": dcg / idcg if idcg else 0.0,
        "recall@10": hit10 / n_rel if n_rel else 0.0,
        "recall@100": hit100 / n_rel if n_rel else 0.0,
        "success@1": 1.0 if gains and gains[0] > 0 else 0.0,
        "mrr@10": mrr,
    }


def mean_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    if not per_query:
        return {}
    return {k: float(np.mean([m[k] for m in per_query])) for k in per_query[0]}


# ------------------------------------------------------------------ evaluation
@dataclass
class QueryRun:
    qid: str
    bm25: list[tuple[str, float]]
    dense: list[tuple[str, float]]
    margin: float          # (s1 - s2) / s1 of BM25, 0 if <2 results
    evidence: float        # top_bm25 / sum(query-term IDF)
    seen_fraction: float   # fraction of distinct query terms in corpus vocab
    postings: int          # BM25 postings visited
    bm25_ms: float
    dense_ms: float
    query_len: int = 0     # distinct non-stopword query terms


def run_queries(bm25: BM25Index, lsa: LsaIndex,
                queries: dict[str, str]) -> dict[str, QueryRun]:
    runs = {}
    for qid, text in queries.items():
        t0 = time.perf_counter()
        bm, visited, evidence, seen = bm25.search(text, top_k=100)
        t1 = time.perf_counter()
        dn = lsa.search(text, top_k=100)
        t2 = time.perf_counter()
        margin = ((bm[0][1] - bm[1][1]) / bm[0][1]) if len(bm) >= 2 and bm[0][1] > 0 else 0.0
        runs[qid] = QueryRun(qid, bm, dn, margin, evidence, seen,
                             visited, (t1 - t0) * 1000, (t2 - t1) * 1000,
                             query_len=len(set(tokenize(text))))
    return runs


ROUTING_FEATURES = {
    "margin": lambda r: r.margin,
    "evidence": lambda r: r.evidence,
    "seen_fraction": lambda r: r.seen_fraction,
    "neg_query_len": lambda r: -float(r.query_len),
    "margin_x_evidence": lambda r: r.margin * r.evidence,
}


def policy_ranking(run: QueryRun, policy: str, alpha: float = 0.85):
    if policy == "bm25":
        return run.bm25
    if policy == "dense":
        return run.dense
    if policy == "fusion":
        return blend_fuse(run.bm25, run.dense, alpha=alpha)
    if policy == "rrf":
        return rrf_fuse([run.bm25, run.dense])
    raise ValueError(f"unknown policy {policy!r}")


def evaluate_policy(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                    policy: str, tau: float = 0.0, corpus_size: int = 0,
                    alpha: float = 0.85, route_feature: str = "margin") -> dict:
    """policy in {bm25, dense, fusion, rrf, adaptive, oracle}. Cost units are
    deterministic: BM25 postings visited + dense docs scored (corpus_size per
    dense scan). Oracle picks, per query, whichever of BM25 / blend-fusion has
    higher nDCG@10 using the labels: an upper bound on routing, not a system;
    it is charged the fusion cost only when it chooses fusion. Adaptive
    escalates when ROUTING_FEATURES[route_feature](run) < tau."""
    per_query, costs, latencies, escalated = [], [], [], 0
    for qid, rels in qrels.items():
        run = runs[qid]
        if policy == "bm25":
            ranked, cost, lat = run.bm25, run.postings, run.bm25_ms
        elif policy == "dense":
            ranked, cost, lat = run.dense, corpus_size, run.dense_ms
        elif policy == "fusion":
            ranked = blend_fuse(run.bm25, run.dense, alpha=alpha)
            cost, lat = run.postings + corpus_size, run.bm25_ms + run.dense_ms
        elif policy == "rrf":
            ranked = rrf_fuse([run.bm25, run.dense])
            cost, lat = run.postings + corpus_size, run.bm25_ms + run.dense_ms
        elif policy == "oracle":
            bm_m = query_metrics([d for d, _ in run.bm25], rels)["ndcg@10"]
            fu = blend_fuse(run.bm25, run.dense, alpha=alpha)
            fu_m = query_metrics([d for d, _ in fu], rels)["ndcg@10"]
            if fu_m > bm_m:
                escalated += 1
                ranked = fu
                cost, lat = run.postings + corpus_size, run.bm25_ms + run.dense_ms
            else:
                ranked, cost, lat = run.bm25, run.postings, run.bm25_ms
        elif policy == "adaptive":
            if ROUTING_FEATURES[route_feature](run) >= tau:
                ranked, cost, lat = run.bm25, run.postings, run.bm25_ms
            else:
                escalated += 1
                ranked = blend_fuse(run.bm25, run.dense, alpha=alpha)
                cost, lat = run.postings + corpus_size, run.bm25_ms + run.dense_ms
        else:
            raise ValueError(f"unknown policy {policy!r}")
        per_query.append(query_metrics([d for d, _ in ranked], rels))
        costs.append(cost)
        latencies.append(lat)
    out = mean_metrics(per_query)
    out.update({
        "n_queries": len(per_query),
        "mean_cost_units": float(np.mean(costs)) if costs else 0.0,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "p50_latency_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "escalation_rate": escalated / len(per_query) if per_query else 0.0,
    })
    return out


def tune_alpha(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
               corpus_size: int) -> tuple[float, list[dict]]:
    """Grid-search blend weight alpha on the tuning split (always-fusion nDCG)."""
    rows = []
    for alpha in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
        m = evaluate_policy(runs, qrels, "fusion", corpus_size=corpus_size, alpha=alpha)
        rows.append({"alpha": alpha, "ndcg@10": m["ndcg@10"]})
    return max(rows, key=lambda r: r["ndcg@10"])["alpha"], rows


def tune_tau(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
             corpus_size: int, lam: float = 0.01,
             alpha: float = 0.85,
             route_feature: str = "margin") -> tuple[float, list[dict]]:
    """Grid-search the routing threshold on the tuning split only.
    Utility = nDCG@10 - lam * escalation_rate. Grid = feature quantiles
    (0..90th percentile) plus a never-escalate point below the minimum."""
    feat = ROUTING_FEATURES[route_feature]
    values = np.array(sorted(feat(r) for r in runs.values()))
    grid = [float(values[0] - 1e-9)] + [
        float(np.quantile(values, q)) + 1e-9
        for q in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    rows = []
    for tau in grid:
        m = evaluate_policy(runs, qrels, "adaptive", tau=tau,
                            corpus_size=corpus_size, alpha=alpha,
                            route_feature=route_feature)
        rows.append({"tau": tau, "ndcg@10": m["ndcg@10"],
                     "escalation_rate": m["escalation_rate"],
                     "utility": m["ndcg@10"] - lam * m["escalation_rate"]})
    best = max(rows, key=lambda r: (r["utility"], -r["escalation_rate"]))
    return best["tau"], rows


def tune_abstain_threshold(in_scope_evidence: list[float],
                           oos_evidence: list[float]) -> tuple[float, float]:
    """Threshold maximising balanced accuracy (coverage + OOS abstention) / 2.
    Abstain when evidence < threshold. Returns (threshold, balanced_accuracy)."""
    candidates = sorted(set(in_scope_evidence + oos_evidence))
    best_t, best_bal = 0.0, -1.0
    for t in candidates:
        cov = np.mean([e >= t for e in in_scope_evidence]) if in_scope_evidence else 0.0
        abst = np.mean([e < t for e in oos_evidence]) if oos_evidence else 0.0
        bal = (cov + abst) / 2
        if bal > best_bal:
            best_t, best_bal = t, float(bal)
    return best_t, best_bal


# ------------------------------------------------------- statistics & errors
def per_query_ndcg(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                   policy: str, alpha: float = 0.85, tau: float = 0.0,
                   route_feature: str = "margin") -> np.ndarray:
    """Per-query nDCG@10 array (qrels iteration order), for paired tests."""
    out = []
    for qid, rels in qrels.items():
        run = runs[qid]
        if policy == "adaptive":
            ranked = (run.bm25 if ROUTING_FEATURES[route_feature](run) >= tau
                      else blend_fuse(run.bm25, run.dense, alpha=alpha))
        elif policy == "oracle":
            bm = query_metrics([d for d, _ in run.bm25], rels)["ndcg@10"]
            fu = query_metrics([d for d, _ in blend_fuse(run.bm25, run.dense, alpha)],
                               rels)["ndcg@10"]
            out.append(max(bm, fu))
            continue
        else:
            ranked = policy_ranking(run, policy, alpha=alpha)
        out.append(query_metrics([d for d, _ in ranked], rels)["ndcg@10"])
    return np.array(out)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000,
                     seed: int = 0) -> dict:
    """Paired bootstrap over queries for mean(a) - mean(b): 95% percentile CI
    and two-sided p-value (fraction of resamples crossing 0, doubled)."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired arrays must be non-empty and equal length")
    rng = np.random.default_rng(seed)
    diffs = a - b
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    p = 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return {"mean_diff": float(diffs.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "p_value": min(p, 1.0), "n_queries": int(len(diffs)),
            "n_boot": n_boot, "seed": seed}


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10000,
                      seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[idx].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5))}


def error_analysis(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                   alpha: float = 0.85) -> dict:
    """Categorise BM25 failures and fusion help/hurt on a labelled split.
    Categories are mutually exclusive per query (best relevant doc position):
    success@1 / relevant in top-10 not top-1 / in top-100 not top-10 /
    no relevant in top-100 (candidate-generation failure)."""
    cats = {"success@1": 0, "relevant_top10_not_top1": 0,
            "relevant_top100_not_top10": 0, "no_relevant_top100": 0}
    fusion_delta = {"helps": 0, "hurts": 0, "neutral": 0}
    dense_only_relevant_top10 = 0
    failure_qids: dict[str, list[str]] = {k: [] for k in cats}
    for qid, rels in qrels.items():
        run = runs[qid]
        bm_ids = [d for d, _ in run.bm25]
        rel_pos = [i for i, d in enumerate(bm_ids) if rels.get(d, 0) > 0]
        if rel_pos and rel_pos[0] == 0:
            cat = "success@1"
        elif rel_pos and rel_pos[0] < 10:
            cat = "relevant_top10_not_top1"
        elif rel_pos:
            cat = "relevant_top100_not_top10"
        else:
            cat = "no_relevant_top100"
        cats[cat] += 1
        if len(failure_qids[cat]) < 5:
            failure_qids[cat].append(qid)
        bm_ndcg = query_metrics(bm_ids, rels)["ndcg@10"]
        fu_ndcg = query_metrics(
            [d for d, _ in blend_fuse(run.bm25, run.dense, alpha)], rels)["ndcg@10"]
        key = "helps" if fu_ndcg > bm_ndcg + 1e-9 else (
            "hurts" if fu_ndcg < bm_ndcg - 1e-9 else "neutral")
        fusion_delta[key] += 1
        if cat == "no_relevant_top100" and any(
                rels.get(d, 0) > 0 for d, _ in run.dense[:10]):
            dense_only_relevant_top10 += 1
    n = len(qrels)
    return {"n_queries": n, "bm25_failure_categories": cats,
            "bm25_failure_category_rates": {k: v / n for k, v in cats.items()},
            "fusion_vs_bm25_per_query": fusion_delta,
            "candidate_failures_rescuable_by_dense_top10": dense_only_relevant_top10,
            "example_qids_per_category": failure_qids}
