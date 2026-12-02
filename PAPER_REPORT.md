# Paper Reading & Independent Audit Report: OrthoReg (`arXiv:2606.19145`)

- **Authors & Venue:** Till Richter and Niki Kilbertus ([arXiv:2606.19145v2](https://arxiv.org/html/2606.19145v2))
- **Pinned Upstream Code:** [`richtertill/OrthoReg`](https://github.com/richtertill/OrthoReg/tree/b535dabf44e8993ae75d45bcdeb8dc761eae87c2) @ `b535dabf44e8993ae75d45bcdeb8dc761eae87c2` (License: MIT)
- **Target Claim Anchor:** `Table 1` — Damped pendulum with medium symbolic library mismatch (`Pure symbolic` vs `L2 hybrid` vs `OrthoReg` across 5 paired random seeds)
- **Reproduction Status:** **`COMPLETED — VERDICT: INCONCLUSIVE` (all 15 Modal L4 32 GiB GPU fits across 5 paired seeds completed; `0.5228 GPU-hours`, `$0.6184` pre-credit usage)**
- **Primary Stack:** PyTorch, PyTorch Lightning, Hydra, OmegaConf, PySINDy, Modal NVIDIA L4 (32 GiB RAM)

---

## 0. IMRaD Structural Deconstruction Map

*Why read non-linearly: IMRaD is the author's linear writing order, whereas scientific verification requires jumping to the quantitative claims and discrepancy traps first. Recall that **R = Results (empirical evidence)**, not "Reason".*

| IMRaD Section | Paper Scope & What the Authors Argue | What to Extract During Audit |
|---|---|---|
| **I — Introduction** | Naive hybrid physical-neural ODEs ($f = \Theta W + g_\theta$) suffer from functional non-identifiability: an overparameterized neural residual $g_\theta$ can silently absorb physics already expressible by the symbolic dictionary $\Theta$, inflating false discoveries and ruining extrapolation. | Isolate the single core gap: correlation / subspace overlap between $\Theta(x)$ and $g_\theta(x)$ causes symbolic weights $W$ to lose true physics even when in-distribution trajectories fit well. |
| **M — Methodology** | Additive decomposition $\dot{x} = \Theta(x)W + g_\theta(x)$ trained on smoothed finite-difference targets using Adam with an empirical cross-moment penalty $\mathcal{L}_{\text{ortho}} = \sum_{j,k} [(\Theta^\top g)_{jk}/N]^2$, contrasted against standard $L_2$ weight/residual regularization on $g_\theta$. | Inspect exact tensor normalization, inner-product flattening over `(batch, time)`, threshold conventions for active support (`> 1e-3` vs code default), and whether Stage 2 refitting touches OOD splits. |
| **R — Results** | **Table 1 (Damped Pendulum, Medium Library Mismatch):** Published means and `±` spreads report `OrthoReg` achieving `F1 = 0.93 ± 0.15` (`3.6 ± 1.3` active slots) vs `L2` `0.61 ± 0.03` (`6.8 ± 0.4` slots), reducing `OOD-T3` normalized derivative MSE from `7.90 ± 4.02 (×10²)` to `0.02 ± 0.00 (×10²)`, at the cost of higher ID derivative MSE (`1.89` vs `1.41 ×10⁻²`). | Extract three hidden signals: (1) opposite display scaling between ID (`×10⁻²`) and OOD-T3 (`×10²`), (2) unresolved `±` convention (`SD` vs `SE`) and suspicious `± 0.00` rounding, and (3) the explicit ID accuracy tradeoff. |
| **aD — Discussion** | Mechanistic analysis of orthogonality constraints and library mismatch regimes (complete, medium-misspecified, under-specified), plus stability/hyperparameter tradeoffs in balancing $\lambda_{\text{ortho}}$ against predictive fit. | Identify where orthogonality over-regularizes small linear physical terms (such as weak damping) or hurts ID fit when missing physics correlates strongly with dictionary basis functions. |

---

## 1. Pass 1 (10–15 min): Non-Linear Skim & 5C Map

1. **Category:** Grey-box hybrid symbolic-neural dynamical system identification (`SINDy` library + `Neural ODE / MLP` residual).
2. **Context:** Extends hybrid ODE / sparse symbolic regression (`PySINDy`, `APHYNITY`-style residual decompositions) on synthetic ODEs with partial library misspecification. Primary baselines are **L2 hybrid** and **Pure symbolic** regression.
3. **Contributions (Distilled to 2 Core Falsifiable Claims):**
   - Adding an empirical feature-residual inner-product penalty (`OrthoReg`) recovers sparser, more accurate symbolic support (`F1: 0.93 vs 0.61`, fewer spurious terms) than `L2` regularization under medium library mismatch.
   - Because true physical terms remain intact in $W$, `OrthoReg` drastically lowers parameter-shift extrapolation error (`OOD-T3`: all physical parameters scaled by $1.2\times$) without retraining, while exhibiting a measurable in-distribution (`ID`) derivative MSE tradeoff.
4. **Correctness & First-Instinct Red Flags:**
   - **Red Flag 1 (Asymmetric Display Multipliers):** Table 1 scales ID normalized derivative MSE by `×10²` (printed with header `×10⁻²`, meaning printed `1.89` = `0.0189` raw) and OOD-T3 by `×10⁻²` (printed with header `×10²`, meaning printed `7.90` = `790` raw). Misreading these shifts raw ratios by $10^4\times$.
   - **Red Flag 2 (Undefined `±` Dispersion & Rounding):** Published `± 0.00` and unresolved `±` definition (`sample SD` vs `population SD` vs `SE`) flagged the task card as `review: "revise"`.
   - **Red Flag 3 (Shared Generator Cache & Config Divergences):** Inspection of pinned defaults showed discrepancies between paper prose (`100` time steps, width `128`, `20` slots) and released Hydra configs (`600` steps, width `64`, `18` slots).
5. **Clarity:** The governing pendulum equation (`Eq. 9`) and `OOD-T3` parameter transform ($1.2\times$) are crystal clear; exact support thresholding, pure-symbolic L1 regularization weight, target smoothing, and dataset split independence require direct inspection of the pinned source.

---

## 2. Pass 2 (45–90 min): Deep Methodology, Experimental Protocol & Formula-to-Code Audit

### 2.1 Governing Equations, Data Contract & Evaluation Protocol
- **Physical System (`Eq. 9` Modified Damped Pendulum):** With state $x = (\theta, v)$,
  $$\theta' = v, \qquad v' = -\omega_0^2 \sin(\theta) - \alpha v + \beta_1 \cos(3\theta) + \beta_2 e^{-\theta^2} + \beta_3 \tanh(v)$$
  with baseline ID parameters $(\omega_0, \alpha, \beta_1, \beta_2, \beta_3) = (1.0, 0.2, 0.3, 0.25, 0.15)$ on $[0, 6]$ (`1,000` noiseless trajectories, `600` points per trajectory in the released config).
- **Symbolic Library & True Support:** Degree-2 polynomials without bias (`x0`, `x1`, `x0^2`, `x0 x1`, `x1^2`) concatenated with frequency-1 Fourier features (`sin(1 x0)`, `cos(1 x0)`, `sin(1 x1)`, `cos(1 x1)`), yielding `9` features × `2` state derivatives = **`18` coefficient slots**. Exactly **3 slots** represent true physics in-library: `x1 -> θ'` (`+1.0`), `x1 -> v'` (`-0.2`), and `sin(1 x0) -> v'` (`-1.0`). The three $\beta$ terms are strictly out-of-library (inducing medium mismatch).
- **ID vs OOD-T3 Contract:** `OOD-T3` keeps the same initial-condition sampling rule and multiplies all five physical constants by `1.2` (shifting $\omega_0^2$ by $1.44\times$). Crucially, trained weights must be scored directly on `OOD-T3` **without refitting** (`training.retrain=false`).
- **Protocol Boundaries:** `Seeds = 0..4 (5 paired seeds)` | `Optimizer = Adam, 2,000 epochs, lr = 0.0089` | `Sample dispersion = explicit n-1 sample SD across seeds and within-seed (OrthoReg - L2) deltas` | `Threshold = abs(W) > 1e-3`.

### 2.2 Formula-to-Code 1-to-1 Mapping Table

| Paper Equation / Protocol Step | Mathematical Meaning | Pinned Upstream File & Lines | Human Audit Finding (Parity / Discrepancy) |
|---|---|---|---|
| `Eq. (9)` Pendulum dynamics & truth mask | Modified damped pendulum + 3 out-of-library terms | [`pendulum.py:150-242`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L150-L242), [`L251-274`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L251-L274) | Matches ODE & OOD-T3 `1.2×` rule; our harness independently checks both released finite-diff targets and exact analytic `Eq. (9)`. |
| Symbolic dictionary $\Theta$ | Degree-2 poly (no bias) + freq-1 trig (`9` features = `18` slots) | [`feature_library.py:85-92`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/feature_library.py#L85-L92) | **Discrepancy:** Code builds `18` slots (paper prose mentions `20`, likely incl. bias). Kept released library to preserve weight-matching parity. |
| Additive hybrid $\Theta W + g_\theta$ & `Eq. (7)` | Linear symbolic term + two-hidden-layer tanh MLP of width 64 | [`experiment.py:154-175`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L154-L175), [`L191-238`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L191-L238) | The release's `num_layers=3` builds three linear layers with two hidden layers. Appendix G.4 specifies width 128 and three hidden layers, which requires `num_layers=4`. [MLP implementation](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L16-L28) |
| `OrthoReg` penalty vs `L2` penalty | $\sum_{j,k} [(\Theta^\top g)_{jk}/N]^2$ vs $\text{mean}_i \sum_k g_{ik}^2$ | [`orthoreg.py:58-84`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/regularization/orthoreg.py#L58-L84), [`experiment.py:177-189`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L177-L189) | Verified via hand-calculated 2-sample matrix `[[1, 1], [0, 3]]` giving exact penalty `11.0` before $\lambda$ ([`test_orthoreg_metrics.py`](tests/test_orthoreg_metrics.py)). |
| Normalized derivative MSE & Table 1 scaling | $\text{mean}((\hat{y}' - y')^2) / ((\text{mean}_i \lVert y'_i \rVert_2)^2 + 10^{-8})$ | [`experiment.py:201-208`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L201-L208), [`L490-507`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L490-L507) | Exact denominator computed per split (`id` / `ood_t3`); Table 1 display multiplies raw normalized MSE by `1e2` (ID) and `1e-2` (OOD-T3). |
| Support threshold & Pure-Symbolic L1 weight | `abs(W) > 1e-3`, `F1 = 2 TP / (active + true)` | [`experiment.py:39-65`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L39-L65), [`training.yaml:13-16`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L13-L16) | **Two Discrepancies:** (1) Released `training.yaml` uses threshold `0.045`, overridden to paper `1e-3` in [`audit_orthoreg.py`](claims/pendulum_table1/src/audit_orthoreg.py); (2) Release omits a pure-symbolic L1 weight (`0.001` shared with `L2` as declared choice). |
| Physical Layer `self.device` attribute | Manual tensor relocation inside `PhysicalModel.forward` | [`networks.py:89-122`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L89-L122) | **Upstream Bug Caught in Pilot:** Lightning moves `nn.Parameter` (`coef_`, `mask_`) to CPU after `trainer.fit()`, while plain `self.device` stays `"cuda"`, causing a CUDA/CPU `matmul` crash during post-fit scoring until explicitly moved back via `experiment.to(training_device)`. |

### 2.3 Verified Paper-vs-Code Discrepancies & Implementation Traps
1. **Protocol differences and implementation choices** (i) `600` vs `100` time steps per trajectory, (ii) width 64 and two hidden layers vs width 128 and three hidden layers, (iii) `18` vs `20` slots, (iv) `0.045` vs `1e-3` reporting threshold, (v) missing `sindy` standalone L1 weight (`0.001` declared in `audit_orthoreg.py`), and (vi) `train` and `id_test` share an identical generator cache key (`train_matches_id = true` on `PendulumDataset_*`, meaning ID error reflects fit on the training trajectories!).
2. **Upstream Lightning CPU-Teardown Crash Caught During GPU Pilot (`P2-1`):** Calling `experiment.predict_derivative` directly after `trainer.fit()` on an NVIDIA L4 triggers `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` at [`networks.py:116`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L116). Moving `experiment.to(trainer.strategy.root_device)` resolves post-fit GPU evaluation cleanly.

---

## 3. Pass 3 (2–3 h): Virtual Re-Implementation, 4-Dimension Audit & Observed Evidence

### 3.1 Closed-Book Virtual Re-Implementation Contrast
- **From-scratch design:** For an additive physics + neural residual model on an under-specified nonlinear oscillator, a disciplined scientist would enforce (a) separate seeded held-out ID trajectories distinct from training trajectories, (b) zero-mean centered basis features inside $\Theta^\top g$ (otherwise uncentered constant/quadratic correlations dominate inner products), and (c) dual evaluation on exact analytic right-hand sides rather than noisy smoothed finite differences.
- **Contrast with authors' design:** Because the pinned release neither isolates train/ID cache keys nor centers $\Theta$ before computing $(\Theta^\top g)/N$, orthogonalization penalizes both true overlap and raw uncentered correlation, making empirical OOD gains tightly coupled to the finite-difference smoothing and feature normalization scale.

### 3.2 Four-Dimension Reviewer Audit
1. **Assumption Audit:** OrthoReg assumes (a) the symbolic library contains the true in-library functional forms (without missing scaling terms inside $\sin(\omega x)$), (b) forcing residual orthogonality to $\Theta(x)$ does not annihilate weak physical terms such as linear damping (`-0.2 v`) that correlate weakly with residual dynamics, and (c) smoothed numerical derivatives accurately approximate $y'$.
2. **Baseline Fairness Audit:** Appendix G.7 and the release use the same arm-specific L1 weights. `OrthoReg` uses symbolic L1 weight `0.003` while `L2` uses `0.001`, so the published contrast varies both symbolic sparsity and neural regularization. The released repo specifies no default L1 weight for the `Pure symbolic` arm. Furthermore, because `train_matches_id = true`, ID comparisons measure empirical training fit rather than true out-of-sample in-distribution generalization.
3. **Metric & Tradeoff Audit:** Across all five paired seeds under the released configuration, OrthoReg reliably selected fewer terms (`4.8 ± 1.92` vs `8.8 ± 3.90`, `Δ = −4.0 ± 2.55`) and incurred higher ID derivative MSE in `5/5` pairs—matching the qualitative sparsity and ID tradeoff—**but also yielded slightly higher OOD-T3 error in all `5/5` pairs** (`+2.280e-4 ± 9.922e-5` raw), reversing Table 1's reported ordering (`0.02` vs `7.90 ×10²`). Crucially, **both hybrid arms missed the true in-library damping term `x1 -> x1'` in all five seeds** at `|W| > 1e-3`, while `Pure symbolic` retained it in all five seeds at the cost of `11.4 ± 2.30` active terms. Together with the released grid, width, depth, and library differences, the attribution ambiguity from the published L1 settings, `train_matches_id = true` (`15/15`), and the discrepancy between Table 1 and Table 4 medium-mismatch values after display scaling, the claim verdict is strictly **`inconclusive`**.
### 3.3 Human-Led Independent Checks & Verified Five-Seed Suite Measurements
> **Zero-fabrication status:** All `15` Modal L4 GPU fits (`pendulum-suite-v2`, `0.5228 GPU-hours`, `$0.6184` pre-credit usage, `1,363.965 s` end-to-end) and verified unit/static checks are reported directly from [`claims/pendulum_table1/results.json`](claims/pendulum_table1/results.json) and [`claims/pendulum_table1/logs/summary.json`](claims/pendulum_table1/logs/summary.json).

- **Executed Preflight & Cloud Telemetry (Verified):**
  - `5/5` tests in [`tests/test_orthoreg_metrics.py`](tests/test_orthoreg_metrics.py) (`[[1, 1], [0, 3]] -> 11.0`, `float32`/`float64` `1e-3` support masks & F1, `ID` `10²` / `OOD-T3` `10⁻²` scaling), `py_compile`, shell syntax, and non-consent static validator gates passed.
  - Gate `G-P2` passed in **`130.438 s`**. Across all `15` fits on NVIDIA L4 (`32 GiB` fixed RAM), peak process RSS ranged from **`3,840.37` to `3,907.61 MiB`**, and peak PyTorch CUDA allocation was **`1,187.14 MiB`** for every hybrid fit and **`310.90 MiB`** for every pure-symbolic fit.
  - Bounded cross-container dataset cache parity check on six differing hashes confirmed exact time grids and initial conditions (`max abs state diff = 1.91e-6`, `max abs smoothed derivative diff = 1.06e-4`). CPU step-500 -> step-2,000 checkpoint recovery verified identical scores with zero extra batches; forced cloud preemption was **`NOT RUN`**.
- **Five-Seed Paired Results (`Mean ± Sample SD (n−1)` across `seeds 0..4`):**

| Metric (`seeds 0..4`) | OrthoReg | L2 Hybrid | Pure Symbolic | Paired Delta (`OrthoReg − L2`) | Audit Direction vs Table 1 |
|---|---:|---:|---:|---:|---|
| In-Library Support F1 (`|W| > 1e-3`) | `0.432 ± 0.170` | `0.369 ± 0.114` | `0.426 ± 0.070` | `+0.063 ± 0.174` | Below paper `+0.32` gap; mixed signs (`-` on seeds 1, 3) |
| Active Coefficient Slots (`/ 18`) | **`4.8 ± 1.92`** | `8.8 ± 3.90` | `11.4 ± 2.30` | **`−4.0 ± 2.55`** | **Consistently sparser (`5/5` pairs, `-2` to `-8`)** |
| ID Normalized MSE (Released) | `3.837e-5 ± 5.793e-5` | `1.560e-5 ± 1.462e-5` | `0.014467 ± 0.001267` | `+2.277e-5 ± 4.375e-5` | Higher ID error in `5/5` pairs (same direction, ~500× smaller scale) |
| ID Normalized MSE (Analytic Eq. 9) | `3.844e-5 ± 5.793e-5` | `1.565e-5 ± 1.462e-5` | `0.014470 ± 0.001267` | `+2.278e-5 ± 4.374e-5` | Matches released target behavior (`train_matches_id=true`) |
| OOD-T3 Normalized MSE (Released) | `0.027176 ± 0.000160` | `0.026948 ± 0.000071` | `0.040964 ± 0.001044` | **`+2.280e-4 ± 9.922e-5`** | **Higher in `5/5` pairs (reverses Table 1 ordering)** |
| OOD-T3 Normalized MSE (Analytic Eq. 9) | `0.027181 ± 0.000160` | `0.026953 ± 0.000071` | `0.040972 ± 0.001045` | **`+2.280e-4 ± 9.921e-5`** | Ordering reversal persists on analytic ground truth |

- **Pending Administrative Items:** Owner `consent` (`license`, `pii_scrubbed`, `terms_accepted`), canonical claim registry confirmation, sanitized agent trace URL, and HF Space submission remain pending.

---

## 4. Diagnostic Figures & Methodological Notes

- The paired tradeoff plot compares analytic derivative error on the released ID and OOD-T3 splits. The released ID split reuses the training trajectories. [Tradeoff figure](figures/orthoreg_id_vs_ood_tradeoff.png) · [Backing CSV](figures/orthoreg_id_vs_ood_tradeoff.csv)
- The support heatmap shows recovered coefficient slots at the 1e-3 threshold across five seeds, including the missing damping term in both hybrid arms. [Support heatmap](figures/orthoreg_support_heatmap.png) · [Backing CSV](figures/orthoreg_support_heatmap.csv)
- The measured hybrid OOD-T3 normalized derivative MSE is about 0.027 raw, or 2.7e-4 after multiplying by 0.01 for display. The measured entries are roughly 2–5 orders of magnitude below the published 0.02, 7.90, and 34.00 for OrthoReg, L2, and pure symbolic, respectively, in units of ×10². [Table 1](https://arxiv.org/html/2606.19145v2#S5.T1)

## Secondary Pendulum Ablation (`pendulum-ablation-v1`)

Appendix G.7 and the release use symbolic L1 weights of 0.003 for OrthoReg and 0.001 for L2. That comparison varies neural regularization and symbolic sparsity together. In the released architecture, equalizing L1 at 0.001 changed the mean paired OOD-T3 gap (OrthoReg minus L2) from +2.663e-4 to −9.787e-5 across three seeds (paired two-sided `p = 0.19`, statistically inconclusive). Equalizing at 0.003 left the mean positive (+3.179e-5). [Appendix G.7](https://arxiv.org/html/2606.19145v2#A7.SS7)

The historical `paper_aligned` condition used 100 time points, width 128, 20 coefficient slots, two hidden layers, and equal L1 at 0.001. Its paired OOD-T3 gap was −5.617e-5 ± 8.801e-6 with raw features and −4.958e-5 ± 4.441e-6 with standardized features for OrthoReg. The `paper_g7_true` condition uses the same grid, width, and slots with three hidden layers and the published arm-specific L1 weights.

| `paper_g7_true` metric (mean ± sample SD, n=3 per arm) | OrthoReg | L2 |
|---|---:|---:|
| Support F1 | 0.416667 ± 0.220479 | 0.352564 ± 0.130901 |
| Active terms | 5.6667 ± 3.0551 | 9.3333 ± 4.0415 |
| Held-out ID normalized derivative MSE, analytic | 4.71850e-5 ± 4.91865e-5 | 2.53197e-5 ± 2.06447e-5 |
| OOD-T3 normalized derivative MSE, analytic | 0.02734337 ± 4.92837e-5 | 0.02715561 ± 2.74149e-5 |
| OOD-T3 normalized derivative MSE, smoothed | 0.02719509 ± 4.90654e-5 | 0.02700782 ± 2.81173e-5 |
| Damping coefficient above threshold | 0/3 | 0/3 |

The analytic OOD-T3 gap was +1.878e-4 ± 2.209e-5, with OrthoReg higher in all three pairs. OrthoReg used fewer terms in each pair, while the F1 difference varied by seed. Across the full 57-fit ablation, damping was active in 0/33 OrthoReg fits and 2/24 L2 fits. These comparisons measure sensitivity to the tested settings. They leave the cause of the Table 1 scale gap unresolved.

[Ablation figure](figures/orthoreg_causal_ablation.png) · [Paired contrasts](figures/orthoreg_causal_ablation.csv) · [Per-fit metrics](figures/orthoreg_causal_ablation_per_fit.csv) · [Ablation notes](NOTES.md#secondary-pendulum-ablation-pendulum-ablation-v1)
