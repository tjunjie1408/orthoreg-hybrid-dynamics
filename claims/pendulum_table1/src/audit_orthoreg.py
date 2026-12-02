"""Run the pinned pendulum phase-1 recipe and audit its Table 1 claim."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np


ARM_SETTINGS = {
    "orthoreg": ("hybrid_sindy", "orthogonal"),
    "l2": ("hybrid_sindy", "l2"),
    "symbolic": ("sindy", "none"),
}
SEEDS = range(5)
SUPPORT_THRESHOLD = 1e-3
DISPLAY_FACTORS = {"id": 1e2, "ood_t3": 1e-2}
TRUE_SLOTS = (("x1", 0), ("x1", 1), ("sin(1 x0)", 1))
STATE_PARITY_ATOL = 2e-6
DERIVATIVE_PARITY_ATOL = 1.1e-4
EVALUATION_SPLITS = {
    "id": ("id_test_data", "id_test_dataset"),
    "ood_t3": ("ood_test_data_t3", "ood_test_dataset_t3"),
}


def orthogonality_penalty(features, residual):
    features = np.asarray(features, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if features.ndim < 2 or features.shape[:-1] != residual.shape[:-1]:
        raise ValueError("Features and residual must share their sample dimensions")
    if not features.size or not residual.size:
        raise ValueError("The penalty needs at least one sample and one feature/output")
    basis = features.reshape(-1, features.shape[-1])
    augmentation = residual.reshape(-1, residual.shape[-1])
    inner_products = basis.T @ augmentation / len(basis)
    return float(np.square(inner_products).sum())


def pendulum_support_mask(feature_names):
    mask = np.zeros((len(feature_names), 2), dtype=bool)
    for feature, state_index in TRUE_SLOTS:
        mask[feature_names.index(feature), state_index] = True
    return mask


def support_metrics(coefficients, truth):
    coefficients = np.asarray(coefficients)
    truth = np.asarray(truth, dtype=bool)
    if coefficients.shape != truth.shape or not np.isfinite(coefficients).all():
        raise ValueError("Finite coefficients and a matching truth mask are required")
    mask = np.abs(coefficients) > SUPPORT_THRESHOLD
    active = int(mask.sum())
    true_positives = int((mask & truth).sum())
    support_size = active + int(truth.sum())
    f1 = 2 * true_positives / support_size if support_size else 0.0
    return mask, active, f1


def derivative_mse(predicted, target, split):
    """Return unnormalized, raw normalized, and Table 1 display values."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.shape != target.shape or target.ndim < 2 or not target.size:
        raise ValueError("Predictions and targets need matching nonempty (..., state) arrays")
    squared_error = np.square(predicted - target).mean()
    target_norm = np.linalg.norm(target, axis=-1).mean()
    normalized = float(squared_error / (target_norm**2 + 1e-8))
    return {
        "mse": float(squared_error),
        "normalized": normalized,
        "table_display": normalized * DISPLAY_FACTORS[split],
    }


def analytic_derivative(states, params):
    theta, velocity = np.moveaxis(states, -1, 0)
    acceleration = (
        -params["omega0"] ** 2 * np.sin(theta)
        - params["alpha"] * velocity
        + params["beta1"] * np.cos(3 * theta)
        + params["beta2"] * np.exp(-theta**2)
        + params["beta3"] * np.tanh(velocity)
    )
    return np.stack((velocity, acceleration), axis=-1)


def compose_config(upstream, arm, seed):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    model, regularization = ARM_SETTINGS[arm]
    overrides = [
        "dataset=pendulum",
        f"model={model}",
        f"training.regularization={regularization}",
        f"training.seed={seed}",
        "training.retrain=false",
        "training.plot_trajectories=false",
        f"training.symbolic_threshold={SUPPORT_THRESHOLD}",
    ]
    with initialize_config_dir(config_dir=str(upstream.resolve() / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    if arm == "symbolic":
        # The paper specifies Adam + L1 but gives no separate pure-arm weight.
        OmegaConf.update(cfg, "training.l1_reg_weight", cfg.training.l2_symbolic_reg_weight, force_add=True)
    return cfg


def score_split(experiment, dataset, source, split):
    import torch

    states, features, target, _ = dataset.tensors
    with torch.inference_mode():
        predictions, _, _ = experiment.predict_derivative(features.to(experiment.device))
    states = states.cpu().numpy()
    predictions = predictions.cpu().numpy()
    analytic_target = analytic_derivative(states.astype(np.float64), source.params)
    scores = derivative_mse(predictions, target.cpu().numpy(), split)
    scores.update({
        f"analytic_{metric}": score
        for metric, score in derivative_mse(predictions, analytic_target, split).items()
    })
    return {f"{split}_{metric}": score for metric, score in scores.items()}


def trajectory_hash(states, times, derivatives):
    fingerprint = hashlib.sha256()
    for tensor in (states, times, derivatives):
        fingerprint.update(tensor.cpu().numpy().tobytes())
    return fingerprint.hexdigest()


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit(fit_dir, arm, seed, upstream, revision):
    started = time.monotonic()
    import torch
    from lightning.fabric import seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from omegaconf import OmegaConf

    checkpoint_interval = 500

    class PeriodicCheckpoint(ModelCheckpoint):
        def on_train_epoch_end(self, trainer, pl_module):
            # Lightning 2.3 saves last.ckpt even on epochs outside every_n_epochs.
            if (trainer.current_epoch + 1) % checkpoint_interval == 0:
                super().on_train_epoch_end(trainer, pl_module)

    # Upstream resolves its data and checkpoint directories at import time.
    os.environ["ORTHOREG_OUTPUT_DIR"] = str(fit_dir.resolve() / "upstream")
    from orthoreg.data.datamodule import HybridDataModule, setup_dataloaders
    from orthoreg.feature_library import setup_feature_library, setup_model, setup_trainer
    from orthoreg.models.experiment import HybridExperiment

    cfg = compose_config(upstream, arm, seed)
    (fit_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    seed_everything(seed, workers=True)
    library = setup_feature_library(cfg)
    data = setup_dataloaders("pendulum", cfg, library)
    model = setup_model(cfg, data["train_data"].y.shape, library, library.n_output_features_)
    experiment = HybridExperiment(model, cfg)
    datamodule = HybridDataModule(cfg, data, library)
    _, _, trainer = setup_trainer(cfg)
    if os.environ.get("TQDM_DISABLE") == "1":
        trainer.progress_bar_callback.disable()
    training_device = trainer.strategy.root_device
    checkpoint_dir = fit_dir / "checkpoints"
    last_checkpoint = checkpoint_dir / "last.ckpt"
    trainer.callbacks.append(PeriodicCheckpoint(
        dirpath=str(checkpoint_dir), filename="periodic", every_n_epochs=checkpoint_interval,
        save_last=True, save_top_k=0, save_on_train_epoch_end=True,
    ))
    trainer.fit(
        experiment, datamodule,
        ckpt_path=str(last_checkpoint) if last_checkpoint.is_file() else None,
    )
    trainer.save_checkpoint(fit_dir / "final.ckpt")
    # Lightning tears down onto CPU, while the upstream physical layer retains its original device.
    experiment.to(training_device)
    audit = evaluate_fit(experiment, datamodule, data, cfg)

    resources = {}
    if sys.platform == "linux":
        import resource

        resources["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if training_device.type == "cuda":
        resources["peak_cuda_mib"] = torch.cuda.max_memory_allocated(training_device) / 1024**2

    write_json(fit_dir / "audit.json", {
        "arm": arm,
        "seed": seed,
        "upstream_revision": revision,
        "resources": resources,
        "seconds": time.monotonic() - started,
        "finished_at_unix": time.time(),
        **audit,
    })


def evaluate_fit(experiment, datamodule, data, cfg):
    import torch

    experiment.eval()
    physical = experiment.net.model_phy
    coefficients = physical.get_coefficients().detach().cpu().numpy()
    truth = pendulum_support_mask(physical.feature_names)
    active_mask, active_terms, f1 = support_metrics(coefficients, truth)
    metrics = {"support_f1": f1, "active_terms": active_terms}
    fingerprints = {}
    for split, (source_key, prepared_key) in EVALUATION_SPLITS.items():
        source = data[source_key]
        prepared = getattr(datamodule, prepared_key)
        metrics.update(score_split(experiment, prepared, source, split))
        fingerprints[split] = trajectory_hash(source.y, source.t, source.dy[cfg.model.diff_method])

    penalty = None
    if cfg.model.hybrid_setting:
        features = datamodule.train_dataset.tensors[1].to(experiment.device)
        with torch.inference_mode():
            _, _, residual = experiment.predict_derivative(features)
        penalty = orthogonality_penalty(features.cpu().numpy(), residual.cpu().numpy())

    return {
        "trajectory_sha256": fingerprints,
        "train_matches_id": torch.equal(data["train_data"].y, data["id_test_data"].y),
        "training_orthogonality_penalty": penalty,
        "metrics": metrics,
        "feature_names": list(physical.feature_names),
        "coefficients": coefficients.tolist(),
        "active_mask": active_mask.tolist(),
        "truth_mask": truth.tolist(),
    }


def compare_trajectory_caches(output, reference, run):
    """Check numerical equivalence when workers generate different float32 bytes."""
    import torch

    directories = [output / row["arm"] / str(row["seed"]) / "upstream/datasets"
                   for row in (reference, run)]
    keys = [{path.name for path in directory.glob("PendulumDataset_*.pt")} for directory in directories]
    if len(keys[0]) != 6 or keys[0] != keys[1]:
        raise ValueError(f"Seed {run['seed']} {run['arm']} has different dataset cache keys")

    fingerprints = [set(), set()]
    max_state_delta = 0.0
    max_derivative_delta = 0.0
    for key in sorted(keys[0]):
        tensors = []
        for directory, hashes in zip(directories, fingerprints, strict=True):
            _, _, _, times, states, derivatives, *_ = torch.load(
                directory / key, map_location="cpu", weights_only=True,
            )
            dy = derivatives["smooth"]
            hashes.add(trajectory_hash(states, times, dy))
            tensors.append((times, states, dy))
        (times, states, dy), (other_times, other_states, other_dy) = tensors
        if (states.shape != other_states.shape or dy.shape != other_dy.shape
                or not torch.equal(times, other_times) or not torch.equal(states[:, 0], other_states[:, 0])):
            raise ValueError(f"Time grid, initial conditions or tensor dimensions differ for {key}")
        state_delta = (states - other_states).abs().max().item()
        derivative_delta = (dy - other_dy).abs().max().item()
        if not (state_delta <= STATE_PARITY_ATOL and derivative_delta <= DERIVATIVE_PARITY_ATOL):
            raise ValueError(f"Trajectory parity limits exceeded for {key}: {state_delta}, {derivative_delta}")
        max_state_delta = max(max_state_delta, state_delta)
        max_derivative_delta = max(max_derivative_delta, derivative_delta)

    for row, hashes in zip((reference, run), fingerprints, strict=True):
        if not set(row["trajectory_sha256"].values()) <= hashes:
            raise ValueError(f"Cache fingerprints differ from the audit for {row['arm']}/{row['seed']}")
    return {"method": "bounded_cache_comparison", "cache_count": len(keys[0]),
            "state_max_abs": max_state_delta, "smoothed_derivative_max_abs": max_derivative_delta}


def aggregate(output):
    runs = []
    parity = []
    for seed in SEEDS:
        seed_runs = []
        for arm in ARM_SETTINGS:
            audit_path = output / arm / str(seed) / "audit.json"
            record = json.loads(audit_path.read_text(encoding="utf-8"))
            if (record["arm"], record["seed"]) != (arm, seed):
                raise ValueError(f"Run identity does not match {audit_path}")
            seed_runs.append(record)
        reference = seed_runs[0]
        for run in seed_runs[1:]:
            if run["upstream_revision"] != reference["upstream_revision"]:
                raise ValueError(f"Seed {seed} arms used different upstream revisions")
            comparison = (
                {"method": "exact_sha256"} if run["trajectory_sha256"] == reference["trajectory_sha256"]
                else compare_trajectory_caches(output, reference, run)
            )
            parity.append({"seed": seed, "reference_arm": reference["arm"], "arm": run["arm"], **comparison})
        runs.extend(seed_runs)

    metric_names = tuple(runs[0]["metrics"])
    if any(
        run["upstream_revision"] != runs[0]["upstream_revision"]
        or run["metrics"].keys() != runs[0]["metrics"].keys()
        or not np.isfinite(list(run["metrics"].values())).all()
        for run in runs
    ):
        raise ValueError("All runs must share the upstream revision and finite metric fields")

    arms = {arm: [run["metrics"] for run in runs if run["arm"] == arm] for arm in ARM_SETTINGS}
    pairs = [
        {"seed": seed, **{metric: orthoreg[metric] - l2[metric] for metric in metric_names}}
        for seed, orthoreg, l2 in zip(SEEDS, arms["orthoreg"], arms["l2"], strict=True)
    ]
    groups = {**arms, "orthoreg_minus_l2": pairs}
    summary = {}
    for group, rows in groups.items():
        summary[group] = {}
        for metric in metric_names:
            values = [row[metric] for row in rows]
            summary[group][metric] = {"mean": mean(values), "sample_sd": stdev(values)}

    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("arm", "seed", *metric_names), lineterminator="\n")
        writer.writeheader()
        for run in runs:
            writer.writerow({"arm": run["arm"], "seed": run["seed"], **run["metrics"]})
    write_json(output / "summary.json", {
        "upstream_revision": runs[0]["upstream_revision"],
        "seeds": list(SEEDS),
        "trajectory_parity": {
            "state_atol": STATE_PARITY_ATOL,
            "smoothed_derivative_atol": DERIVATIVE_PARITY_ATOL,
            "comparisons": parity,
        },
        "paired_differences": pairs,
        "summary": summary,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_args = commands.add_parser("fit")
    fit_args.add_argument("output", type=Path)
    fit_args.add_argument("arm", choices=ARM_SETTINGS)
    fit_args.add_argument("seed", type=int, choices=SEEDS)
    fit_args.add_argument("upstream", type=Path)
    fit_args.add_argument("revision")
    commands.add_parser("aggregate").add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.output, args.arm, args.seed, args.upstream, args.revision)
    else:
        aggregate(args.output)


if __name__ == "__main__":
    main()
