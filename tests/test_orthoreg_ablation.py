import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "claims/pendulum_table1/src"))

import orthoreg_ablation as ablation  # noqa: E402
from audit_orthoreg import pendulum_support_mask, support_metrics  # noqa: E402


FEATURES_18 = ["x0", "x1", "x0^2", "x0 x1", "x1^2", "sin(1 x0)", "cos(1 x0)", "sin(1 x1)", "cos(1 x1)"]
FEATURES_20 = ["1", *FEATURES_18]


def test_ablation_matrix_counts_and_uniqueness():
    jobs = ablation.expected_ablation_jobs()
    assert len(jobs) == len(set(jobs)) == 57
    assert sum(1 for condition, _, _ in jobs if condition == "paper_aligned") == 9
    assert {(arm, seed) for condition, arm, seed in jobs if condition == "paper_g7_true"} == {
        (arm, seed) for arm in ("orthoreg", "l2") for seed in (0, 1, 2)
    }


def test_compose_ablation_config_sets_paper_depth_and_keeps_historical_default(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "config.yaml").write_text(
        "defaults:\n  - dataset: pendulum\n  - model: hybrid_sindy\n  - _self_\n"
        "training:\n  regularization: l2\n  seed: 0\n  retrain: true\n"
        "  plot_trajectories: true\n  symbolic_threshold: 0.045\n",
        encoding="utf-8",
    )
    for group, name, body in (
        ("dataset", "pendulum", "forecaster: {granularity: 600, times: 1}\n"),
        ("model", "hybrid_sindy", "hidden_dim: 64\nnum_layers: 3\n"),
    ):
        (configs / group).mkdir()
        (configs / group / f"{name}.yaml").write_text(body, encoding="utf-8")

    g7 = ablation.compose_ablation_config(tmp_path, "paper_g7_true", "orthoreg", 1)
    historical = ablation.compose_ablation_config(tmp_path, "paper_aligned", "orthoreg", 1)
    assert g7.model.num_layers == 4
    assert historical.model.num_layers == 3
    assert g7.model.hidden_dim == 128
    assert g7.dataset.forecaster.granularity == 100
    assert g7.training.l1_reg_weight == 0.003
    assert historical.training.l1_reg_weight == 0.001


def test_standardized_orthogonality_penalty_invariance_and_constant_column():
    rng = np.random.default_rng(7)
    base_nonconst = rng.normal(loc=2.0, scale=0.4, size=(256, 3))
    constant = np.ones((256, 1))
    features = np.hstack([constant, base_nonconst])
    residual = rng.normal(size=(256, 2)) + np.array([[0.3, -0.2]])

    # Shift and scale non-constant columns, and scale constant column separately.
    transformed = np.hstack([
        constant * 5.0,
        base_nonconst * np.array([3.5, -2.0, 0.25]) + np.array([10.0, -4.0, 1.5]),
    ])
    pen_orig = ablation.standardized_orthogonality_penalty(features, residual)
    pen_trans = ablation.standardized_orthogonality_penalty(transformed, residual)
    assert pen_orig == pytest.approx(pen_trans, rel=1e-12, abs=1e-12)

    # Pure constant feature retains squared mean residual norm across channels.
    const_only = ablation.standardized_orthogonality_penalty(constant, residual)
    expected_const = float(np.square(residual.mean(axis=0)).sum())
    assert const_only == pytest.approx(expected_const, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("feature_names, expected_rows", [(FEATURES_18, 9), (FEATURES_20, 10)])
def test_pendulum_support_mask_18_and_20_slots(feature_names, expected_rows):
    truth = pendulum_support_mask(feature_names)
    assert truth.shape == (expected_rows, 2)
    assert int(truth.sum()) == 3
    coeffs = np.zeros_like(truth, dtype=np.float64)
    coeffs[truth] = 0.5
    _, active, f1 = support_metrics(coeffs, truth)
    assert active == 3
    assert f1 == pytest.approx(1.0)


def test_aggregate_ablation_paired_contrasts(tmp_path):
    metric_keys = (
        "support_f1",
        "active_terms",
        "v_to_theta_abs",
        "damping_abs",
        "damping_active",
        "sin_x0_abs",
        "id_released_analytic_normalized",
        "id_heldout_analytic_normalized",
        "ood_t3_analytic_normalized",
        "ood_t3_normalized",
        "raw_orthogonality_penalty",
        "standardized_orthogonality_penalty",
    )
    for condition, arm, seed in ablation.expected_ablation_jobs():
        spec = ablation.ABLATION_SPECS[condition]
        arm_cfg = spec["arms"][arm]
        fit_dir = tmp_path / condition / arm / str(seed)
        fit_dir.mkdir(parents=True)
        bias = 0.1 if arm.startswith("orthoreg") else 0.0
        metrics = {key: 0.01 * (seed + 1) + bias for key in metric_keys}
        metrics["active_terms"] = 5 if arm.startswith("orthoreg") else 8
        metrics["damping_active"] = 1.0 if condition == "paper_aligned" else 0.0
        (fit_dir / "audit.json").write_text(json.dumps({
            "condition": condition,
            "arm": arm,
            "seed": seed,
            "spec": {
                "n_steps": spec["n_steps"],
                "hidden_dim": spec["hidden_dim"],
                **({"num_layers": spec["num_layers"]} if "num_layers" in spec else {}),
                "include_bias": spec["include_bias"],
                **arm_cfg,
            },
            "seconds": 12.0 + seed,
            "metrics": metrics,
        }), encoding="utf-8")

    summary = ablation.aggregate_ablation(tmp_path)
    assert summary["fits"] == 57
    contrast = summary["paired_contrasts"]["baseline/orthoreg_minus_baseline/l2"]
    assert contrast["summary"]["ood_t3_analytic_normalized"]["mean"] == pytest.approx(0.1)
    assert contrast["summary"]["ood_t3_analytic_normalized"]["sample_sd"] == pytest.approx(0.0)
    assert contrast["summary"]["active_terms"]["mean"] == pytest.approx(-3.0)
    with (tmp_path / "ablation_per_seed.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 57
    assert {row["num_layers"] for row in rows if row["condition"] == "paper_aligned"} == {"3"}
    g7_rows = [row for row in rows if row["condition"] == "paper_g7_true"]
    assert len(g7_rows) == 6
    assert {row["num_layers"] for row in g7_rows} == {"4"}
    assert g7_rows[0]["ood_t3_normalized"] == "0.11"
    with (tmp_path / "ablation_contrasts.csv").open(encoding="utf-8", newline="") as stream:
        contrasts = {row["contrast"]: row for row in csv.DictReader(stream)}
    assert len(contrasts) == len(ablation.PAIRED_CONTRASTS)
    assert "paper_g7_true/orthoreg_minus_paper_g7_true/l2" in contrasts
    assert (tmp_path / "ablation_summary.json").is_file()
