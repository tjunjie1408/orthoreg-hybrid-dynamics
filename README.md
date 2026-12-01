# OrthoReg · Damped pendulum

**Initialized — experiments not run yet**

This workspace targets the medium library mismatch claim in Table 1 of OrthoReg by Till Richter and Niki Kilbertus (arXiv:2606.19145). The upstream release is pinned at `b535dabf44e8993ae75d45bcdeb8dc761eae87c2`. [Paper and Table 1](https://arxiv.org/html/2606.19145v2#S5.T1) · [Pinned implementation](https://github.com/richtertill/OrthoReg/tree/b535dabf44e8993ae75d45bcdeb8dc761eae87c2)

The planned comparison fits OrthoReg, the L2-regularized hybrid, and pure symbolic regression for seeds 0–4 with matched synthetic data and the released 2,000-epoch schedule. For each seed, compare support F1, active coefficient slots above `1e-3`, and normalized derivative MSE on ID and the 1.2× OOD-T3 parameter shift. All fits end before shifted-data refitting. The paper reports stronger support recovery and lower OOD-T3 error alongside higher ID error. [Task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2606.19145.json)

Table 1 reports ID in units of ×10⁻² and OOD-T3 in units of ×10². The audit keeps the unscaled normalized values and displays them after multiplication by 100 and 0.01, respectively. The five-seed summaries use sample SD and report the within-seed OrthoReg minus L2 differences. [Audit notes](NOTES.md)

## Local replay

From this directory, build the environment and fetch the upstream checkout while network access is available. Keep `data/upstream/` as a build artifact.

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
python -m pytest -q -p no:cacheprovider tests/test_orthoreg_metrics.py
```

The fit commands run offline and write model checkpoints, logs, coefficients, and metrics under the claim's log directory. Set `RUN_DIR` to a fresh output directory to keep another run. The pilot and full local sweep default to separate directories.

```bash
PILOT=1 bash claims/pendulum_table1/run.sh
bash claims/pendulum_table1/run.sh
```

Use `run.sh --fit ARM SEED` for an individual fit or `run.sh --aggregate` for a completed matrix. The full run produces `per_seed.csv` and `summary.json`. The organizer's `results.json` and measured manifest fields are deferred until real runs.

## Modal

Use Modal SDK `1.6.4` from a local Python 3.11+ environment. The worker image uses the released Python 3.10 version family.

Start with one full-length OrthoReg seed-0 fit on an L4 with two physical CPU cores and 64 GiB RAM. The source estimates 30–60 minutes per fit on its hardware. The project plans for 15 fits at about $24 total, with a $40 operating cap. The suite reuses the pilot fit and runs the remaining 14 fits with up to two workers. Both entrypoints reserve against fixed per-fit timeouts using the configured hourly rate and a $5 allowance for overhead. The suite also requires the measured pilot plus a 25% timing margin to fit within the timeout. The guard covers one pilot and one sweep per run ID. Check the applicable Modal rates before using these entrypoints. [Upstream timing](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/experiments/README.md#resource-budget) · [Modal pricing](https://modal.com/pricing)

```bash
modal run modal_app.py::pilot --run-id pendulum-table1
modal run modal_app.py::run_suite --run-id pendulum-table1
```

The `neurips26-orthoreg-runs` Volume holds the fit logs and merged evidence under the run ID.
