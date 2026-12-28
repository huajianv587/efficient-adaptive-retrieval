"""Config loading/validation and statistics helpers."""

import json
import math

import numpy as np
import pytest

from efficient_adaptive_retrieval.config import (
    ExperimentConfig,
    NeuralConfig,
    load_config,
)
from efficient_adaptive_retrieval.stats import (
    cohens_d_paired,
    holm_bonferroni,
    kfold_indices,
    mean_sd,
)


def test_defaults_reproduce_recorded_runs():
    cfg = load_config(None)
    assert cfg.lam == 0.01 and cfg.lsa_dim == 256 and cfg.seed == 0
    assert cfg.neural.model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.to_dict()["neural"]["backend"] == "onnx"


def test_load_json_config(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({
        "experiment": {"lam": 0.02, "cv_folds": 3},
        "neural": {"backend": "sentence-transformers", "batch_size": 16},
    }))
    cfg = load_config(path)
    assert cfg.lam == 0.02 and cfg.cv_folds == 3
    assert cfg.neural.backend == "sentence-transformers"
    assert cfg.neural.batch_size == 16


def test_load_toml_example():
    from pathlib import Path

    cfg = load_config(Path(__file__).parent.parent / "config.example.toml")
    assert cfg == ExperimentConfig()


def test_unknown_keys_rejected(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"experiment": {"lmbda": 0.01}}))
    with pytest.raises(ValueError, match="unknown"):
        load_config(path)


def test_missing_and_bad_format(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "cfg.yaml"
    bad.write_text("lam: 0.01\n")
    with pytest.raises(ValueError, match="unsupported"):
        load_config(bad)


@pytest.mark.parametrize("kwargs", [
    {"lam": -0.1}, {"lsa_dim": 0}, {"n_bootstrap": 10},
    {"cv_folds": 1}, {"top_k": 5},
])
def test_experiment_config_validation(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"backend": "tensorflow"}, {"batch_size": 0}, {"max_seq_len": 4},
])
def test_neural_config_validation(kwargs):
    with pytest.raises(ValueError):
        NeuralConfig(**kwargs)


def test_kfold_partitions_and_is_deterministic():
    folds_a = kfold_indices(103, n_splits=5, seed=0)
    folds_b = kfold_indices(103, n_splits=5, seed=0)
    seen = []
    for (tr_a, te_a), (tr_b, te_b) in zip(folds_a, folds_b, strict=True):
        assert np.array_equal(te_a, te_b) and np.array_equal(tr_a, tr_b)
        assert not set(tr_a) & set(te_a)
        assert len(tr_a) + len(te_a) == 103
        seen.extend(te_a.tolist())
    assert sorted(seen) == list(range(103))  # every point held out exactly once
    sizes = [len(te) for _, te in folds_a]
    assert max(sizes) - min(sizes) <= 1


def test_kfold_validation():
    with pytest.raises(ValueError):
        kfold_indices(10, n_splits=1)
    with pytest.raises(ValueError):
        kfold_indices(3, n_splits=5)


def test_cohens_d_paired():
    assert cohens_d_paired([1, 1, 1], [1, 1, 1]) == 0.0
    assert cohens_d_paired([2, 2, 2], [1, 1, 1]) == math.inf
    d = cohens_d_paired([0.8, 0.6, 0.9, 0.7], [0.7, 0.6, 0.8, 0.6])
    assert d > 0
    with pytest.raises(ValueError):
        cohens_d_paired([1.0], [0.0])


def test_holm_bonferroni_known_values():
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    # Sorted: a*3=0.03, c*2=0.06, b*1=0.04 -> running max: a .03, c .06, b .06
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert holm_bonferroni({}) == {}
    assert holm_bonferroni({"x": 0.9, "y": 0.95})["x"] == 1.0  # capped
    with pytest.raises(ValueError):
        holm_bonferroni({"x": 1.5})


def test_mean_sd():
    out = mean_sd([1.0, 2.0, 3.0])
    assert out["mean"] == 2.0 and out["n"] == 3
    assert out["sd"] == pytest.approx(1.0)
    assert mean_sd([5.0])["sd"] == 0.0
    with pytest.raises(ValueError):
        mean_sd([])
