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
| Additive hybrid $\Theta W + g_\theta$ & `Eq. (7)` | Linear symbolic term + 3-layer `width=64` tanh MLP | [`experiment.py:154-175`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L154-L175), [`L191-238`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L191-L238) | **Discrepancy:** Released MLP has `hidden_dim=64`, `num_layers=3` (prose states `width=128`). |
| `OrthoReg` penalty vs `L2` penalty | $\sum_{j,k} [(\Theta^\top g)_{jk}/N]^2$ vs $\text{mean}_i \sum_k g_{ik}^2$ | [`orthoreg.py:58-84`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/regularization/orthoreg.py#L58-L84), [`experiment.py:177-189`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L177-L189) | Verified via hand-calculated 2-sample matrix `[[1, 1], [0, 3]]` giving exact penalty `11.0` before $\lambda$ ([`test_orthoreg_metrics.py`](tests/test_orthoreg_metrics.py)). |
| Normalized derivative MSE & Table 1 scaling | $\text{mean}((\hat{y}' - y')^2) / (\text{mean}_i \lVert y'_i \rVert_2^2 + 10^{-8})$ | [`experiment.py:201-208`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L201-L208), [`L490-507`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L490-L507) | Exact denominator computed per split (`id` / `ood_t3`); Table 1 display multiplies raw normalized MSE by `1e2` (ID) and `1e-2` (OOD-T3). |
| Support threshold & Pure-Symbolic L1 weight | `abs(W) > 1e-3`, `F1 = 2 TP / (active + true)` | [`experiment.py:39-65`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L39-L65), [`training.yaml:13-16`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L13-L16) | **Two Discrepancies:** (1) Released `training.yaml` uses threshold `0.045`, overridden to paper `1e-3` in [`audit_orthoreg.py`](claims/pendulum_table1/src/audit_orthoreg.py); (2) Release omits a pure-symbolic L1 weight (`0.001` shared with `L2` as declared choice). |
| Physical Layer `self.device` attribute | Manual tensor relocation inside `PhysicalModel.forward` | [`networks.py:89-122`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L89-L122) | **Upstream Bug Caught in Pilot:** Lightning moves `nn.Parameter` (`coef_`, `mask_`) to CPU after `trainer.fit()`, while plain `self.device` stays `"cuda"`, causing a CUDA/CPU `matmul` crash during post-fit scoring until explicitly moved back via `experiment.to(training_device)`. |

### 2.3 Verified Paper-vs-Code Discrepancies & Implementation Traps
1. **Six Hidden Deviations Resolved by Source Inspection:** (i) `600` vs `100` time steps per trajectory, (ii) `width=64` vs `128`, (iii) `18` vs `20` slots, (iv) `0.045` vs `1e-3` reporting threshold, (v) missing `sindy` standalone L1 weight (`0.001` declared in `audit_orthoreg.py`), and (vi) `train` and `id_test` share an identical generator cache key (`train_matches_id = true` on `PendulumDataset_*`, meaning ID error reflects fit on the training trajectories!).
2. **Upstream Lightning CPU-Teardown Crash Caught During GPU Pilot (`P2-1`):** Calling `experiment.predict_derivative` directly after `trainer.fit()` on an NVIDIA L4 triggers `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` at [`networks.py:116`](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L116). Moving `experiment.to(trainer.strategy.root_device)` resolves post-fit GPU evaluation cleanly.

---

## 3. Pass 3 (2–3 h): Virtual Re-Implementation, 4-Dimension Audit & Observed Evidence

### 3.1 Closed-Book Virtual Re-Implementation Contrast
- **From-scratch design:** For an additive physics + neural residual model on an under-specified nonlinear oscillator, a disciplined scientist would enforce (a) separate seeded held-out ID trajectories distinct from training trajectories, (b) zero-mean centered basis features inside $\Theta^\top g$ (otherwise uncentered constant/quadratic correlations dominate inner products), and (c) dual evaluation on exact analytic right-hand sides rather than noisy smoothed finite differences.
- **Contrast with authors' design:** Because the pinned release neither isolates train/ID cache keys nor centers $\Theta$ before computing $(\Theta^\top g)/N$, orthogonalization penalizes both true overlap and raw uncentered correlation, making empirical OOD gains tightly coupled to the finite-difference smoothing and feature normalization scale.

### 3.2 Four-Dimension Reviewer Audit
1. **Assumption Audit:** OrthoReg assumes (a) the symbolic library contains the true in-library functional forms (without missing scaling terms inside $\sin(\omega x)$), (b) forcing residual orthogonality to $\Theta(x)$ does not annihilate weak physical terms such as linear damping (`-0.2 v`) that correlate weakly with residual dynamics, and (c) smoothed numerical derivatives accurately approximate $y'$.
2. **Baseline Fairness Audit:** Notice two critical fairness nuances verified in the configs: `OrthoReg` uses symbolic L1 weight `0.003` while `L2` uses `0.001` (`3×` stronger sparsity pressure on `W`), and the released repo specifies no default L1 weight for the `Pure symbolic` arm. Furthermore, because `train_matches_id = true`, ID comparisons measure empirical training fit rather than true out-of-sample in-distribution generalization.
3. **Metric & Tradeoff Audit:** Across all five paired seeds under the released configuration, OrthoReg reliably selected fewer terms (`4.8 ± 1.92` vs `8.8 ± 3.90`, `Δ = −4.0 ± 2.55`) and incurred higher ID derivative MSE in `5/5` pairs—matching the qualitative sparsity and ID tradeoff—**but also yielded slightly higher OOD-T3 error in all `5/5` pairs** (`+2.280e-4 ± 9.922e-5` raw), reversing Table 1's reported ordering (`0.02` vs `7.90 ×10²`). Crucially, **both hybrid arms missed the true in-library damping term `x1 -> x1'` in all five seeds** at `|W| > 1e-3`, while `Pure symbolic` retained it in all five seeds at the cost of `11.4 ± 2.30` active terms. Together with the released grid/width/library deviations, unequal symbolic L1 weights (`0.003` vs `0.001`), `train_matches_id = true` (`15/15`), and the discrepancy between Table 1 and Table 4 medium-mismatch values after display scaling, the claim verdict is strictly **`inconclusive`**.
4. **Research Transfer Hook (`ApexPINN` / Follow-up SciML):**
   > *Transfer hypothesis:* When decomposing unknown PDE/ODE physics into a grey-box symbolic operator library plus a neural correction $g_\theta$ inside `ApexPINN`, monitor both the empirical cross-moment penalty $\lVert \Theta^\top g_\theta / N \rVert_F^2$ **and** per-term shrinkage + paired ID-vs-OOD curves across >=5 seeds—because uncentered orthogonal regularization combined with `L1` penalty asymmetry can suppress weak linear damping (`x1 -> x1'`) across every seed and reverse OOD gains under library/grid shifts.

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

## 4. External Output Conversion Card (LinkedIn & Resume Asset)

- **30-Second LinkedIn Hook (Counter-Intuitive Physical / Engineering Insight):**
  > *"Can enforcing orthogonality between a symbolic dictionary and a neural residual hide the exact physical term you need under distribution shift? Across 15 Modal L4 runs (5 paired seeds) of OrthoReg's released pendulum benchmark, OrthoReg selected 4 fewer active terms than L2 on average—yet both hybrids dropped the true linear damping term (`x1 -> x1'`) in 5/5 seeds and OrthoReg reversed Table 1's OOD-T3 ordering in every single pair."*
- **Original Diagnostic Figures (`figures/`):**
  - Plot 1: [`orthoreg_id_vs_ood_tradeoff.png`](figures/orthoreg_id_vs_ood_tradeoff.png) (Log-ID vs Log-OOD-T3 normalized derivative MSE with paired `L2 -> OrthoReg` arrows across all 5 seeds + pure symbolic reference; backing CSV [`orthoreg_id_vs_ood_tradeoff.csv`](figures/orthoreg_id_vs_ood_tradeoff.csv))
  - Plot 2: [`orthoreg_support_heatmap.png`](figures/orthoreg_support_heatmap.png) (Coefficient support recovery matrix at `1e-3` across 18 slots × 5 seeds exposing `5/5` missing damping in both hybrids; backing CSV [`orthoreg_support_heatmap.csv`](figures/orthoreg_support_heatmap.csv))
- **Author / Community Discussion Prompt:** Share the 5-seed paired table, released-config discrepancy notes (`600` steps / `width=64` / `18` slots / unequal L1 weights / `train_matches_id`), and `5/5` missing `x1 -> x1'` finding with Till Richter and Niki Kilbertus to clarify which Table 1 vs Table 4 settings restore `F1 = 0.93`.
- **Resume Bullet Draft:**
  > *"Independently verified and audited 15 PyTorch/Lightning/Hydra runs of OrthoReg on Modal L4 GPUs across five paired seeds (`0.52 GPU-h`), isolating paper-vs-code configuration drift, exposing shared train/ID trajectories and a post-fit CUDA/CPU device-teardown bug, and quantifying an inconclusive OOD-T3 reversal (`+2.28e-4 ± 9.92e-5`) alongside `-4.0 ± 2.55` sparser support and systematic damping suppression."*

---

## Secondary Causal Root-Cause Ablation Audit (`pendulum-ablation-v1`)

To attribute the released Table 1 failure cleanly without altering [`claims/pendulum_table1/results.json`](claims/pendulum_table1/results.json), we ran an independent 8-condition, 51-fit L4 causal ablation in [`orthoreg_ablation.py`](orthoreg_ablation.py) across `seeds 0, 1, 2` (Modal app `ap-xvodGZ7uyA9QSWbARFgKeh`, wall time `1,947.481 s`, recorded billing **`$2.30299393`**), adding an independent held-out ID split (`seed=1001`) and explicit `x1 -> v'` damping recovery tracking (`true α = 0.20`).

- **L1 asymmetry (`0.003` vs `0.001`) caused the released OOD-T3 ordering reversal:** Isolating `time_100` (`ΔOOD = +1.813e-4`), `width_128` (`+2.166e-4`), or `slots_20` (`+1.701e-4`) individually failed to flip the released `baseline` reversal (`+2.663e-4`). Equalizing `l1 = 0.001` alone flipped `ΔOOD-T3` to **`−9.787e-5 ± 8.806e-5`** (and `ΔID_held = −1.489e-5`), while full `paper_aligned` (`100/128/20`, equal `l1=0.001`) tightened it to **`−5.617e-5 ± 8.801e-6`** (`−4.958e-5 ± 4.441e-6` with column-standardized `Θ`).
- **Damping suppression & held-out ID parity:** Linear damping `x1 -> v'` was recovered (`> 1e-3`) in **`0/30`** OrthoReg fits (missed in `30/30`) and in only **`2/21`** L2 fits (missed in `19/21`, appearing once each in `slots_20` and `paper_aligned` when `include_bias=True`), `Support F1` never exceeded `0.600` (`paper_aligned`: `0.348 ± 0.137` vs `0.349 ± 0.084`), `OOD-T3` remained `~0.0271`, and `id_heldout` matched `id_released` closely across all 51 fits (`baseline/orthoreg`: `5.643e-5` vs `5.615e-5`). See [`figures/orthoreg_causal_ablation.png`](figures/orthoreg_causal_ablation.png), [`figures/orthoreg_causal_ablation.csv`](figures/orthoreg_causal_ablation.csv), and [NOTES.md](NOTES.md#secondary-causal-root-cause-ablation-audit-pendulum-ablation-v1).
