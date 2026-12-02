# OrthoReg · Damped pendulum

**15/15 fits complete · Table 1 verdict: inconclusive**

This workspace targets the medium library mismatch claim in Table 1 of OrthoReg by Till Richter and Niki Kilbertus (arXiv:2606.19145). The upstream release is pinned at `b535dabf44e8993ae75d45bcdeb8dc761eae87c2`. [Paper and Table 1](https://arxiv.org/html/2606.19145v2#S5.T1) · [Pinned implementation](https://github.com/richtertill/OrthoReg/tree/b535dabf44e8993ae75d45bcdeb8dc761eae87c2)

We fit OrthoReg, the L2-regularized hybrid, and pure symbolic regression for seeds 0–4 with the released 2,000-epoch schedule. Scores cover support F1, active coefficient slots above `1e-3`, and derivative MSE on ID and the 1.2× OOD-T3 parameter shift before shifted-data refitting. The released ID split reuses the training trajectories in all 15 fits. [Task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2606.19145.json)

OrthoReg used fewer active terms and had higher ID error than L2 in every seed. The mean paired F1 gain was 0.063 and varied in sign. OrthoReg had slightly higher OOD-T3 error in every seed, reversing the reported OOD ordering under the released configuration. The paper describes a different time grid, network width, and library size, so the verdict for the paper's setup is inconclusive. [Audit notes](NOTES.md)

| Metric (mean ± sample SD) | OrthoReg | L2 hybrid | Pure symbolic | Paired OrthoReg − L2 |
|---|---:|---:|---:|---:|
| Support F1 | 0.432 ± 0.170 | 0.369 ± 0.114 | 0.426 ± 0.070 | +0.063 ± 0.174 |
| Active terms | 4.8 ± 1.9 | 8.8 ± 3.9 | 11.4 ± 2.3 | −4.0 ± 2.5 |
| ID normalized derivative MSE | 3.844e−5 ± 5.793e−5 | 1.565e−5 ± 1.462e−5 | 1.447e−2 ± 1.267e−3 | +2.278e−5 ± 4.374e−5 |
| OOD-T3 normalized derivative MSE | 0.027181 ± 0.000160 | 0.026953 ± 0.000071 | 0.040972 ± 0.001045 | +0.000228 ± 0.000099 |

The table uses the analytic vector field for both derivative metrics. The full evidence includes the released smoothed targets, per-seed arrays, coefficients, resource peaks, and the measured trajectory parity bounds. [Results](claims/pendulum_table1/results.json) · [Per-seed CSV](claims/pendulum_table1/logs/per_seed.csv) · [Summary](claims/pendulum_table1/logs/summary.json)

[ID and OOD-T3 tradeoff](figures/orthoreg_id_vs_ood_tradeoff.png) · [Coefficient support](figures/orthoreg_support_heatmap.png)

Table 1 reports ID in units of ×10⁻² and OOD-T3 in units of ×10². The audit keeps the unscaled normalized values and displays them after multiplication by 100 and 0.01, respectively. The five-seed summaries use sample SD and report the within-seed OrthoReg minus L2 differences. [Audit notes](NOTES.md)

## Local replay

From this directory, build the environment and fetch the upstream checkout while network access is available. Keep `data/upstream/` as a build artifact.

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
python -m pytest -q -p no:cacheprovider tests/test_orthoreg_metrics.py
```

The fit commands run offline and write checkpoints, logs, coefficients, and metrics under the claim's log directory. Rerunning with the same `RUN_DIR` skips completed fits and resumes interrupted fits from their latest 500-epoch checkpoint when available. Use a fresh `RUN_DIR` for an independent replay. The pilot and full local sweep default to separate directories.

```bash
PILOT=1 bash claims/pendulum_table1/run.sh
bash claims/pendulum_table1/run.sh
```

Use `run.sh --fit ARM SEED` for an individual fit or `run.sh --aggregate` for a completed matrix. The full run produces `per_seed.csv` and `summary.json`.

## Modal

Use Modal SDK `1.6.4` and image builder `2025.06`. The worker image uses Python 3.10. Modal announced that SDK 1.7 and later will reject new runs on Python 3.10 images.

The detached orchestrator starts one full-length OrthoReg seed-0 fit on an L4 with two physical CPU cores and 32 GiB RAM. It checks the observed peak host memory against 28,000 MiB and requires the pilot time plus a 25% margin to fit under 90 minutes. It then dispatches the remaining fits with up to two workers. The cost check uses $1.15 per worker hour, a $5 overhead reserve, and a $40 cap. A fit and its retry share the same 90-minute allowance, and the orchestrator has a 12-hour timeout. The orchestrator connects to Modal to dispatch work. Both fit and aggregation workers block network access. [Modal pricing](https://modal.com/pricing)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach modal_app.py::orchestrate_suite --run-id pendulum-table1
```

The `neurips26-orthoreg-runs` Volume holds fit checkpoints, raw logs, and merged evidence under the run ID. `suite-complete.json` appears after aggregation succeeds. Use one active orchestrator per run ID.

The measured run is `pendulum-suite-v2`. The tracked fit logs retain diagnostics and the training stop messages. The original logs, including terminal redraws, remain on the Volume.

## Secondary Causal Root-Cause Ablation Audit (`pendulum-ablation-v1`)

An additional 51-fit L4 causal ablation ([`orthoreg_ablation.py`](orthoreg_ablation.py), Modal app `ap-xvodGZ7uyA9QSWbARFgKeh`, `1,947.481 s` wall time, `$2.303` recorded billing) tested each paper-vs-code divergence (`l1=0.001 vs 0.003`, `100` steps, `hidden_dim=128`, `20` bias-included slots, column-standardized `Θ`, and a `seed=1001` held-out ID split) over `seeds 0..2`:
- **Root cause of the OOD-T3 reversal:** Only equalizing symbolic `l1=0.001` reversed the baseline `OOD-T3` disadvantage (`ΔOOD-T3: +2.663e-4 -> −9.787e-5`); aligning all four paper settings (`paper_aligned`) tightened the advantage to `−5.617e-5 ± 8.801e-6` (`−4.958e-5 ± 4.441e-6` with normalized `Θ`).
- **Remaining gap & damping:** Even under `paper_aligned`, `F1` stayed `0.348` (`<< 0.93`), `OOD-T3` stayed `~0.0271`, `0/30` OrthoReg fits (and `2/21` L2 fits) recovered `x1 -> v'` damping, and `id_heldout` matched `id_released`. See [`figures/orthoreg_causal_ablation.png`](figures/orthoreg_causal_ablation.png), [`figures/orthoreg_causal_ablation.csv`](figures/orthoreg_causal_ablation.csv), and [NOTES.md](NOTES.md#secondary-causal-root-cause-ablation-audit-pendulum-ablation-v1).
