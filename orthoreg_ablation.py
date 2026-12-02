"""Causal ablation harness for the OrthoReg damped-pendulum discrepancy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "claims/pendulum_table1/src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from audit_orthoreg import (  # noqa: E402
    DERIVATIVE_PARITY_ATOL,
    DISPLAY_FACTORS,
    STATE_PARITY_ATOL,
    TRUE_SLOTS,
    analytic_derivative,
    derivative_mse,
    orthogonality_penalty,
    pendulum_support_mask,
    support_metrics,
    write_json,
)


SEEDS = (0, 1, 2)
HELDOUT_ID_SEED = 1001
SUPPORT_THRESHOLD = 1e-3
DEFAULT_N_TRAJ = 1000
DEFAULT_HORIZON = 6.0
ID_PARAMS = {"omega0": 1.0, "alpha": 0.2, "beta1": 0.3, "beta2": 0.25, "beta3": 0.15}
OOD_SCALE = 1.2

ABLATION_SPECS = {
    "baseline": {
        "n_steps": 600,
        "hidden_dim": 64,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "equal_l1_0001": {
        "n_steps": 600,
        "hidden_dim": 64,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.001, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "equal_l1_0003": {
        "n_steps": 600,
        "hidden_dim": 64,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.003, "standardize_theta": False},
        },
    },
    "time_100": {
        "n_steps": 100,
        "hidden_dim": 64,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "width_128": {
        "n_steps": 600,
        "hidden_dim": 128,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "slots_20": {
        "n_steps": 600,
        "hidden_dim": 64,
        "include_bias": True,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "centered_theta": {
        "n_steps": 600,
        "hidden_dim": 64,
        "include_bias": False,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": True},
            "orthoreg_l1_0001": {"reg": "orthogonal", "l1": 0.001, "standardize_theta": True},
        },
    },
    "paper_aligned": {
        "label": "100/128/20 + equal L1=0.001 (2 hidden layers)",
        "n_steps": 100,
        "hidden_dim": 128,
        "include_bias": True,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.001, "standardize_theta": False},
            "orthoreg_centered": {"reg": "orthogonal", "l1": 0.001, "standardize_theta": True},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
    "paper_g7_true": {
        "label": "Appendix G.7 + 3 hidden layers (100/128/20)",
        "n_steps": 100,
        "hidden_dim": 128,
        "num_layers": 4,
        "include_bias": True,
        "arms": {
            "orthoreg": {"reg": "orthogonal", "l1": 0.003, "standardize_theta": False},
            "l2": {"reg": "l2", "l1": 0.001, "standardize_theta": False},
        },
    },
}

PAIRED_CONTRASTS = (
    ("baseline", "orthoreg", "baseline", "l2"),
    ("equal_l1_0001", "orthoreg", "equal_l1_0001", "l2"),
    ("equal_l1_0003", "orthoreg", "equal_l1_0003", "l2"),
    ("time_100", "orthoreg", "time_100", "l2"),
    ("width_128", "orthoreg", "width_128", "l2"),
    ("slots_20", "orthoreg", "slots_20", "l2"),
    ("centered_theta", "orthoreg", "baseline", "l2"),
    ("centered_theta", "orthoreg", "baseline", "orthoreg"),
    ("centered_theta", "orthoreg_l1_0001", "equal_l1_0001", "l2"),
    ("centered_theta", "orthoreg_l1_0001", "equal_l1_0001", "orthoreg"),
    ("paper_aligned", "orthoreg", "paper_aligned", "l2"),
    ("paper_aligned", "orthoreg_centered", "paper_aligned", "l2"),
    ("paper_aligned", "orthoreg_centered", "paper_aligned", "orthoreg"),
    ("paper_g7_true", "orthoreg", "paper_g7_true", "l2"),
)


def expected_ablation_jobs():
    return [
        (condition, arm, seed)
        for condition, spec in ABLATION_SPECS.items()
        for arm in spec["arms"]
        for seed in SEEDS
    ]


def standardized_orthogonality_penalty(features, residual):
    """Empirical overlap penalty after normalizing non-constant library columns."""
    features = np.asarray(features, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if features.ndim < 2 or features.shape[:-1] != residual.shape[:-1]:
        raise ValueError("Features and residual must share their sample dimensions")
    if not features.size or not residual.size:
        raise ValueError("The penalty needs at least one sample and one feature/output")
    basis = features.reshape(-1, features.shape[-1])
    augmentation = residual.reshape(-1, residual.shape[-1])
    mu = basis.mean(axis=0, keepdims=True)
    std = basis.std(axis=0, ddof=0, keepdims=True)
    rms = np.maximum(np.sqrt(np.mean(np.square(basis), axis=0, keepdims=True)), 1e-6)
    normed = np.where(std <= 1e-6, basis / rms, (basis - mu) / np.maximum(std, 1e-6))
    inner_products = normed.T @ augmentation / len(normed)
    return float(np.square(inner_products).sum())


def _standardized_orthogonality_penalty_torch(pred_aug, features):
    import torch

    basis = features.reshape(-1, features.shape[-1]).to(pred_aug.dtype)
    augmentation = pred_aug.reshape(-1, pred_aug.shape[-1])
    mu = basis.mean(dim=0, keepdim=True)
    std = basis.std(dim=0, unbiased=False, keepdim=True)
    rms = torch.sqrt(torch.mean(basis.pow(2), dim=0, keepdim=True)).clamp_min(1e-6)
    normed = torch.where(std <= 1e-6, basis / rms, (basis - mu) / std.clamp_min(1e-6))
    inner_products = normed.T @ augmentation / basis.shape[0]
    return torch.sum(inner_products.pow(2))


def compose_ablation_config(upstream, condition, arm, seed):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    spec = ABLATION_SPECS[condition]
    arm_cfg = spec["arms"][arm]
    overrides = [
        "dataset=pendulum",
        "model=hybrid_sindy",
        f"training.regularization={arm_cfg['reg']}",
        f"training.seed={seed}",
        "training.retrain=false",
        "training.plot_trajectories=false",
        f"training.symbolic_threshold={SUPPORT_THRESHOLD}",
    ]
    with initialize_config_dir(config_dir=str(upstream.resolve() / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    OmegaConf.update(cfg, "model.hidden_dim", spec["hidden_dim"], force_add=True)
    OmegaConf.update(cfg, "model.num_layers", int(spec.get("num_layers", 3)), force_add=True)
    OmegaConf.update(cfg, "training.l1_reg_weight", float(arm_cfg["l1"]), force_add=True)
    OmegaConf.update(cfg, "dataset.forecaster.granularity", int(spec["n_steps"]), force_add=True)
    OmegaConf.update(cfg, "dataset.forecaster.times", 1, force_add=True)
    return cfg


def build_datasets(spec, datasets_dir, PendulumDataset):
    t_grid = np.linspace(0.0, DEFAULT_HORIZON, spec["n_steps"])
    y0_id = [(-math.pi / 2, math.pi / 2), (-1.0, 1.0)]
    ood_params = {name: value * OOD_SCALE for name, value in ID_PARAMS.items()}

    train_data = PendulumDataset(
        n_samples=DEFAULT_N_TRAJ,
        t=t_grid,
        y0=y0_id,
        seed=0,
        root=str(datasets_dir),
        reload=False,
        **ID_PARAMS,
    )
    id_released_data = PendulumDataset(
        n_samples=DEFAULT_N_TRAJ,
        t=t_grid,
        y0=y0_id,
        seed=0,
        root=str(datasets_dir),
        reload=False,
        **ID_PARAMS,
    )
    id_heldout_data = PendulumDataset(
        n_samples=DEFAULT_N_TRAJ,
        t=t_grid,
        y0=y0_id,
        seed=HELDOUT_ID_SEED,
        root=str(datasets_dir),
        reload=False,
        **ID_PARAMS,
    )
    ood_t3_data = PendulumDataset(
        n_samples=DEFAULT_N_TRAJ,
        t=t_grid,
        y0=y0_id,
        seed=0,
        root=str(datasets_dir),
        reload=False,
        **ood_params,
    )
    return {
        "train_data": train_data,
        "id_test_data": id_released_data,
        "id_heldout_data": id_heldout_data,
        "ood_test_data_t3": ood_t3_data,
    }


def _trajectory_hash(states, times, derivatives):
    digest = hashlib.sha256()
    for tensor in (states, times, derivatives):
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def _score_prepared_split(experiment, dataset, source, split_name, display_split):
    import torch

    states, features, target, _ = dataset.tensors
    with torch.inference_mode():
        predictions, _, _ = experiment.predict_derivative(features.to(experiment.device))
    states_np = states.cpu().numpy()
    predictions_np = predictions.cpu().numpy()
    analytic_target = analytic_derivative(states_np.astype(np.float64), source.params)
    scores = derivative_mse(predictions_np, target.cpu().numpy(), display_split)
    scores.update({
        f"analytic_{metric}": value
        for metric, value in derivative_mse(predictions_np, analytic_target, display_split).items()
    })
    return {f"{split_name}_{metric}": value for metric, value in scores.items()}


def fit_ablation_unit(fit_dir, condition, arm, seed, upstream, revision):
    started = time.monotonic()
    fit_dir = Path(fit_dir)
    fit_dir.mkdir(parents=True, exist_ok=True)
    spec = ABLATION_SPECS[condition]
    arm_cfg = spec["arms"][arm]

    # Upstream reads ORTHOREG_OUTPUT_DIR during import.
    os.environ["ORTHOREG_OUTPUT_DIR"] = str(fit_dir.resolve() / "upstream")
    upstream_str = str(Path(upstream).resolve())
    if upstream_str not in sys.path:
        sys.path.insert(0, upstream_str)

    import pysindy as ps
    import torch
    from lightning.fabric import seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from omegaconf import OmegaConf

    from orthoreg.data.datamodule import HybridDataModule
    from orthoreg.data.datasets.pendulum import PendulumDataset
    from orthoreg.feature_library import setup_model, setup_trainer
    from orthoreg.models.experiment import HybridExperiment

    class AblationHybridExperiment(HybridExperiment):
        def __init__(self, net, experiment_cfg, standardize_theta=False):
            super().__init__(net, experiment_cfg)
            self.standardize_theta = standardize_theta

        def regularization_penalty(self, transformed_y, pred_aug):
            if pred_aug is None:
                return torch.tensor(0.0, device=self.device)
            if self.cfg.training.regularization == "orthogonal":
                feats = transformed_y.to(pred_aug.device)
                if self.standardize_theta:
                    return _standardized_orthogonality_penalty_torch(pred_aug, feats)
                from orthoreg.regularization.orthoreg import orthoreg_penalty

                return orthoreg_penalty(pred_aug, feats)
            return super().regularization_penalty(transformed_y, pred_aug)

    checkpoint_interval = 500

    class PeriodicCheckpoint(ModelCheckpoint):
        def on_train_epoch_end(self, trainer, pl_module):
            if (trainer.current_epoch + 1) % checkpoint_interval == 0:
                super().on_train_epoch_end(trainer, pl_module)

    cfg = compose_ablation_config(Path(upstream), condition, arm, seed)
    (fit_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    seed_everything(seed, workers=True)

    datasets_dir = fit_dir.resolve() / "datasets"
    data = build_datasets(spec, datasets_dir, PendulumDataset)
    if not torch.equal(data["train_data"].y, data["id_test_data"].y):
        raise RuntimeError("Released ID split diverged from train split")
    if torch.equal(data["train_data"].y, data["id_heldout_data"].y):
        raise RuntimeError("Held-out ID split unexpectedly matched train split")

    polynomial_lib = ps.PolynomialLibrary(degree=2, include_bias=spec["include_bias"])
    fourier_lib = ps.FourierLibrary(n_frequencies=1)
    library = ps.ConcatLibrary([polynomial_lib, fourier_lib])
    library.fit(data["train_data"].y[0].cpu().numpy())
    expected_features = 10 if spec["include_bias"] else 9
    if library.n_output_features_ != expected_features:
        raise RuntimeError(
            f"Expected {expected_features} features for include_bias={spec['include_bias']}, "
            f"got {library.n_output_features_}"
        )

    model = setup_model(cfg, data["train_data"].y.shape, library, library.n_output_features_)
    experiment = AblationHybridExperiment(model, cfg, standardize_theta=arm_cfg["standardize_theta"])
    datamodule = HybridDataModule(cfg, data, library)
    datamodule.setup()
    id_heldout_dataset = datamodule._prepare_dataset(data["id_heldout_data"])

    _, _, trainer = setup_trainer(cfg)
    if os.environ.get("TQDM_DISABLE") == "1":
        trainer.progress_bar_callback.disable()
    training_device = trainer.strategy.root_device
    checkpoint_dir = fit_dir / "checkpoints"
    last_checkpoint = checkpoint_dir / "last.ckpt"
    trainer.callbacks.append(PeriodicCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="periodic",
        every_n_epochs=checkpoint_interval,
        save_last=True,
        save_top_k=0,
        save_on_train_epoch_end=True,
    ))
    trainer.fit(
        experiment,
        datamodule,
        ckpt_path=str(last_checkpoint) if last_checkpoint.is_file() else None,
    )
    trainer.save_checkpoint(fit_dir / "final.ckpt")
    # Preserve upstream device after Lightning teardown.
    experiment.to(training_device)
    experiment.eval()

    physical = experiment.net.model_phy
    coefficients = physical.get_coefficients().detach().cpu().numpy()
    truth = pendulum_support_mask(physical.feature_names)
    active_mask, active_terms, f1 = support_metrics(coefficients, truth)

    idx_v = physical.feature_names.index("x1")
    idx_sin = physical.feature_names.index("sin(1 x0)")
    v_to_theta_abs = float(abs(coefficients[idx_v, 0]))
    damping_abs = float(abs(coefficients[idx_v, 1]))
    sin_x0_abs = float(abs(coefficients[idx_sin, 1]))

    metrics = {
        "support_f1": f1,
        "active_terms": active_terms,
        "v_to_theta_abs": v_to_theta_abs,
        "damping_abs": damping_abs,
        "damping_active": float(damping_abs > SUPPORT_THRESHOLD),
        "sin_x0_abs": sin_x0_abs,
    }
    metrics.update(_score_prepared_split(experiment, datamodule.id_test_dataset, data["id_test_data"], "id_released", "id"))
    metrics.update(_score_prepared_split(experiment, id_heldout_dataset, data["id_heldout_data"], "id_heldout", "id"))
    metrics.update(_score_prepared_split(experiment, datamodule.ood_test_dataset_t3, data["ood_test_data_t3"], "ood_t3", "ood_t3"))

    train_features = datamodule.train_dataset.tensors[1].to(experiment.device)
    with torch.inference_mode():
        _, _, residual = experiment.predict_derivative(train_features)
    train_feat_np = train_features.cpu().numpy()
    residual_np = residual.cpu().numpy()
    raw_penalty = orthogonality_penalty(train_feat_np, residual_np)
    std_penalty = standardized_orthogonality_penalty(train_feat_np, residual_np)
    metrics["raw_orthogonality_penalty"] = raw_penalty
    metrics["standardized_orthogonality_penalty"] = std_penalty

    fingerprints = {
        split_name: _trajectory_hash(data[key].y, data[key].t, data[key].dy["smooth"])
        for split_name, key in (
            ("id_released", "id_test_data"),
            ("id_heldout", "id_heldout_data"),
            ("ood_t3", "ood_test_data_t3"),
        )
    }

    resources = {}
    if sys.platform == "linux":
        import resource

        resources["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if training_device.type == "cuda":
        resources["peak_cuda_mib"] = torch.cuda.max_memory_allocated(training_device) / 1024**2

    audit_payload = {
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "spec": {
            "n_steps": spec["n_steps"],
            "hidden_dim": spec["hidden_dim"],
            "num_layers": cfg.model.num_layers,
            "include_bias": spec["include_bias"],
            "reg": arm_cfg["reg"],
            "l1": arm_cfg["l1"],
            "standardize_theta": arm_cfg["standardize_theta"],
        },
        "upstream_revision": revision,
        "train_matches_id_released": torch.equal(data["train_data"].y, data["id_test_data"].y),
        "train_matches_id_heldout": torch.equal(data["train_data"].y, data["id_heldout_data"].y),
        "trajectory_sha256": fingerprints,
        "resources": resources,
        "seconds": time.monotonic() - started,
        "finished_at_unix": time.time(),
        "metrics": metrics,
        "feature_names": list(physical.feature_names),
        "coefficients": coefficients.tolist(),
        "active_mask": active_mask.tolist(),
        "truth_mask": truth.tolist(),
    }
    write_json(fit_dir / "audit.json", audit_payload)
    return audit_payload


def _mean_sd(values):
    if len(values) > 1:
        return {"mean": float(mean(values)), "sample_sd": float(stdev(values))}
    return {"mean": float(values[0]), "sample_sd": 0.0}


def write_contrast_csv(path, contrasts, arms):
    rows = []
    for cond_a, arm_a, cond_b, arm_b in PAIRED_CONTRASTS:
        key = f"{cond_a}/{arm_a}_minus_{cond_b}/{arm_b}"
        paired = contrasts[key]["summary"]
        a = arms[cond_a][arm_a]
        b = arms[cond_b][arm_b]
        label = ABLATION_SPECS[cond_a].get("label", cond_a)
        rows.append({
            "contrast": key,
            "label": f"{label}: {arm_a} vs {arm_b} ({cond_b})"
            if cond_a != cond_b else f"{label}: {arm_a} vs {arm_b}",
            "delta_ood_t3_analytic_norm": paired["ood_t3_analytic_normalized"]["mean"],
            "sd_ood_t3_analytic_norm": paired["ood_t3_analytic_normalized"]["sample_sd"],
            "delta_id_heldout_analytic_norm": paired["id_heldout_analytic_normalized"]["mean"],
            "sd_id_heldout_analytic_norm": paired["id_heldout_analytic_normalized"]["sample_sd"],
            "delta_support_f1": paired["support_f1"]["mean"],
            "sd_support_f1": paired["support_f1"]["sample_sd"],
            "delta_active_terms": paired["active_terms"]["mean"],
            "sd_active_terms": paired["active_terms"]["sample_sd"],
            "a_damping_active_rate": a["damping_active"]["mean"],
            "b_damping_active_rate": b["damping_active"]["mean"],
            "a_damping_abs_mean": a["damping_abs"]["mean"],
            "b_damping_abs_mean": b["damping_abs"]["mean"],
            "a_id_released_norm": a["id_released_analytic_normalized"]["mean"],
            "a_id_heldout_norm": a["id_heldout_analytic_normalized"]["mean"],
            "b_id_released_norm": b["id_released_analytic_normalized"]["mean"],
            "b_id_heldout_norm": b["id_heldout_analytic_normalized"]["mean"],
        })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_ablation(run_dir):
    run_dir = Path(run_dir)
    records = {}
    ordered_records = []
    for condition, arm, seed in expected_ablation_jobs():
        audit_path = run_dir / condition / arm / str(seed) / "audit.json"
        if not audit_path.is_file():
            raise FileNotFoundError(f"Missing ablation audit: {audit_path}")
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        if (payload["condition"], payload["arm"], payload["seed"]) != (condition, arm, seed):
            raise ValueError(f"Mismatched identity in {audit_path}")
        records[(condition, arm, seed)] = payload
        ordered_records.append(payload)

    metric_names = tuple(ordered_records[0]["metrics"])
    for payload in ordered_records:
        if tuple(payload["metrics"]) != metric_names:
            raise ValueError("Metric keys differ across ablation runs")
        if not np.isfinite(list(payload["metrics"].values())).all():
            raise ValueError(f"Nonfinite metric in {(payload['condition'], payload['arm'], payload['seed'])}")

    arm_summaries = {}
    for condition, spec in ABLATION_SPECS.items():
        arm_summaries[condition] = {}
        for arm in spec["arms"]:
            group = [records[(condition, arm, seed)]["metrics"] for seed in SEEDS]
            arm_summaries[condition][arm] = {
                metric: _mean_sd([row[metric] for row in group])
                for metric in metric_names
            }

    contrasts = {}
    for cond_a, arm_a, cond_b, arm_b in PAIRED_CONTRASTS:
        label = f"{cond_a}/{arm_a}_minus_{cond_b}/{arm_b}"
        seed_diffs = []
        for seed in SEEDS:
            ma = records[(cond_a, arm_a, seed)]["metrics"]
            mb = records[(cond_b, arm_b, seed)]["metrics"]
            seed_diffs.append({"seed": seed, **{metric: ma[metric] - mb[metric] for metric in metric_names}})
        contrasts[label] = {
            "per_seed": seed_diffs,
            "summary": {metric: _mean_sd([row[metric] for row in seed_diffs]) for metric in metric_names},
        }

    csv_fields = (
        "condition", "condition_label", "arm", "seed", "n_steps", "hidden_dim", "num_layers", "include_bias",
        "reg", "l1", "standardize_theta", "seconds", *metric_names,
    )
    with (run_dir / "ablation_per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        for payload in ordered_records:
            condition = payload["condition"]
            writer.writerow({
                "condition": condition,
                "condition_label": ABLATION_SPECS[condition].get("label", condition),
                "arm": payload["arm"],
                "seed": payload["seed"],
                "num_layers": 3,
                **payload["spec"],
                "seconds": payload["seconds"],
                **payload["metrics"],
            })

    summary = {
        "fits": len(ordered_records),
        "seeds": list(SEEDS),
        "heldout_id_seed": HELDOUT_ID_SEED,
        "support_threshold": SUPPORT_THRESHOLD,
        "display_factors": DISPLAY_FACTORS,
        "true_slots": [list(slot) for slot in TRUE_SLOTS],
        "state_parity_atol": STATE_PARITY_ATOL,
        "derivative_parity_atol": DERIVATIVE_PARITY_ATOL,
        "arms": arm_summaries,
        "paired_contrasts": contrasts,
    }
    write_contrast_csv(run_dir / "ablation_contrasts.csv", contrasts, arm_summaries)
    write_json(run_dir / "ablation_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("output", type=Path)
    fit_parser.add_argument("condition", choices=tuple(ABLATION_SPECS))
    fit_parser.add_argument("arm")
    fit_parser.add_argument("seed", type=int, choices=SEEDS)
    fit_parser.add_argument("upstream", type=Path)
    fit_parser.add_argument("revision")

    agg_parser = subparsers.add_parser("aggregate")
    agg_parser.add_argument("run_dir", type=Path)

    args = parser.parse_args()
    if args.command == "fit":
        if args.arm not in ABLATION_SPECS[args.condition]["arms"]:
            raise ValueError(f"Unknown arm {args.arm} for condition {args.condition}")
        fit_ablation_unit(args.output, args.condition, args.arm, args.seed, args.upstream, args.revision)
    else:
        aggregate_ablation(args.run_dir)


if __name__ == "__main__":
    main()
