"""CLI surface and figure generation from recorded JSON (tmp dirs only)."""

import json

import pytest

from efficient_adaptive_retrieval.cli import build_parser, main


def test_cli_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "efficient-adaptive-retrieval" in out
    assert "all-MiniLM-L6-v2" in out


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_cli_config_override(tmp_path, capsys):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"experiment": {"lam": 0.05}}))
    assert main(["--config", str(cfg), "info"]) == 0
    assert "lam: 0.05" in capsys.readouterr().out


def _fake_results():
    policy = {"ndcg@10": 0.6, "mean_cost_units": 3000.0}
    return {
        "test_heldout": {k: dict(policy) for k in
                         ("bm25", "dense", "rrf", "fusion", "blend", "union",
                          "adaptive", "oracle")},
        "lambda_sensitivity_train": [
            {"lambda": 0.0, "train_escalation_rate": 0.9},
            {"lambda": 0.01, "train_escalation_rate": 0.1}],
        "bootstrap_test_ndcg10": {"paired_diffs": {
            "dense_minus_bm25": {"mean_diff": 0.01, "ci95_low": -0.01,
                                 "ci95_high": 0.03}}},
        "error_analysis_test": {
            "bm25_failure_categories": {"success@1": 5, "no_relevant_top100": 5},
            "bm25_failure_category_rates": {"success@1": 0.5,
                                            "no_relevant_top100": 0.5},
            "dense_failure_category_rates": {"success@1": 0.6,
                                             "no_relevant_top100": 0.4}},
    }


def test_figures_generated_from_json(tmp_path):
    pytest.importorskip("matplotlib")
    from efficient_adaptive_retrieval.figures import make_figures

    (tmp_path / "beir_scifact.json").write_text(json.dumps(_fake_results()))
    (tmp_path / "beir_scifact_neural.json").write_text(json.dumps(_fake_results()))
    written = make_figures(tmp_path)
    assert {p.name for p in written} == {
        "cost_vs_ndcg.png", "bootstrap_diffs_neural.png",
        "lambda_sensitivity.png", "error_categories.png"}
    for path in written:
        assert path.exists() and path.stat().st_size > 1000


def test_package_version_and_exports():
    import efficient_adaptive_retrieval as pkg

    assert pkg.__version__ == "1.1.0"
    assert pkg.load_config(None).lam == 0.01
