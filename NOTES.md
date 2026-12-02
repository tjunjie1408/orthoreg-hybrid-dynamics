# OrthoReg reading and audit card

[Paper v2](https://arxiv.org/html/2606.19145v2) · [Pinned MIT-licensed source](https://github.com/richtertill/OrthoReg/tree/b535dabf44e8993ae75d45bcdeb8dc761eae87c2) · [Task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2606.19145.json)

## Pass 1 · Claim and scope

If a learned residual can reuse physics represented in a symbolic library, the fitted equation can lose physical terms even when the combined model predicts well in distribution. OrthoReg penalizes empirical overlap between the neural vector field and every symbolic basis–output pair. Table 1 tests whether that separation improves support recovery and derivative error under a parameter shift in a partially misspecified damped pendulum.

| Published Table 1 anchor | Pure symbolic | L2 hybrid | OrthoReg |
|---|---:|---:|---:|
| ID normalized derivative MSE (×10⁻²) | 1.27 | 1.41 | 1.89 |
| OOD-T3 normalized derivative MSE (×10²) | 34.00 | 7.90 | 0.02 |
| In-library support F1 | 0.43 | 0.61 | 0.93 |
| Active coefficient slots | 11.4 | 6.8 | 3.6 |

These are the published Table 1 central values. The primary contrast is OrthoReg versus L2 within each seed, with pure symbolic as a reference. Table 4's medium-mismatch block gives different OOD-T3 values after applying the printed scale factors. The numerical comparison uses Table 1 as its anchor. [Table 1](https://arxiv.org/html/2606.19145v2#S5.T1) · [Table 4](https://arxiv.org/html/2606.19145v2#A5.T4)

## Pass 2 · Data, model, and evaluation

- With state `(θ, v)`, the field is `θ′ = v` and `v′ = −ω₀² sin(θ) − αv + β₁ cos(3θ) + β₂ exp(−θ²) + β₃ tanh(v)`. Use regular, noiseless observations, with `(ω₀, α, β₁, β₂, β₃) = (1.0, 0.2, 0.3, 0.25, 0.15)`. OOD-T3 keeps the initial-condition rule and multiplies all five parameters by 1.2. The restoring coefficient consequently changes by 1.44×. [Generator](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L150-L242)
- The release uses degree-2 polynomial features without a bias and a unit-frequency sine and cosine for each state, giving 9 features and 18 coefficient slots. The true in-library slots are `v → θ′`, `v → v′` and `sin(θ) → v′`. The three β terms are out of library. This F1 uses the three representable slots as positives. [Library](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/feature_library.py#L85-L92) · [True coefficients](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L251-L274)
- The release runs 1,000 trajectories per split, each with 600 time points on [0, 6], in one trajectory batch per epoch (batch size 1,024). The model selects smoothed finite-difference targets. Both hybrids in the primary sweep use the released width 64 and `num_layers=3` configuration, which builds two hidden layers and three linear layers. The paper describes 100 time points, width 128, three hidden layers (which requires `num_layers=4`), and 20 coefficient slots. [Pendulum config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/dataset/pendulum.yaml#L7-L33) · [Model config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/model/hybrid_sindy.yaml#L6-L17) · [MLP implementation](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/networks.py#L16-L28) · [Appendix G](https://arxiv.org/html/2606.19145v2#A7)
- Fit all arms with Adam for 2,000 epochs at initial LR 0.0089. Both hybrids use neural weight 0.005. Appendix G.7 and the release both set symbolic L1 to 0.003 for OrthoReg and 0.001 for L2. Comparing the two published arms therefore varies both symbolic sparsity and neural regularization. The release provides no pure-symbolic L1 default and the paper specifies Adam + L1 without stating an arm-specific weight. The harness uses 0.001, shared with the L2 arm, as a declared reproduction choice. [Training config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L5-L39) · [Appendix G.7](https://arxiv.org/html/2606.19145v2#A7.SS7) · [Weight resolution](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L90-L105)
- The generator uses fixed synthetic data across model seeds, and the pinned train and ID calls have identical settings and a shared cache key. The ID score therefore measures fit on those trajectories. Export the overlap flag and ID/OOD fingerprints with each run. [Cache and generator seed](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L43-L116) · [Split calls](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L219-L242)

## Pass 3 · Formula-to-code audit

| Formula or operation | Pinned upstream file and lines | Reproduction check |
|---|---|---|
| Additive prediction `ΘW + g` and Eq. 7 objective | [experiment.py L154–175](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L154-L175), [L191–238](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L191-L238) | Use upstream model and training objective. Score the final phase-1 weights. |
| OrthoReg `Σⱼₖ [(Θᵀg)ⱼₖ/N]²` and L2 `meanᵢ Σₖ gᵢₖ²` | [orthoreg.py L58–84](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/regularization/orthoreg.py#L58-L84), [experiment.py L177–189](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L177-L189) | Flatten trajectory and time axes. Use raw features and all output channels. The hand-calculated cross-moments `[[1,1],[0,3]]` give a penalty of 11 before λ. |
| Smoothed derivative targets | [utils.py L74–93](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/utils.py#L74-L93), [datamodule.py L69–79](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datamodule.py#L69-L79) | Export scores on the released smoothed targets and on the analytic field from Eq. 9. Appendix G.1 describes ground-truth derivative scoring, while the release passes the configured finite-difference targets into its test step. |
| Elementwise derivative MSE divided by `(meanᵢ ‖dyᵢ‖₂)² + 1e-8` | [experiment.py L201–208](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L201-L208), [L490–507](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L490-L507) | Compute a separate denominator on each split and target type. A printed 1.89 ID cell means 0.0189 raw. A printed 7.90 OOD-T3 cell means 790 raw. |
| Support from `abs(W) > 1e-3` and `F1 = 2 TP / (active + true)` | [experiment.py L39–65](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L39-L65), [L595–597](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L595-L597), [training.yaml L13–16](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L13-L16) | Override the release's 0.045 reporting threshold with the paper's 0.001. Score support post hoc and leave derivative predictions intact. |
| OOD-T3 without a shifted-data refit | [pendulum.py L219–225](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L219-L225), [train.py L167–196](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/training/train.py#L167-L196) | Run the released phase-1 fit, then score the same weights on ID and OOD-T3. Explicitly disable phase 2. |

### Mitigating the task card's `review: "revise"`

- [x] Set the reproduction's dispersion to sample SD (`n−1`, five seeds) for each arm and for the within-seed differences. The pinned experiment instructions mention five-seed error bars. Table 1 and the inspected release leave the paper's printed ± convention unresolved. A printed ±0.00 may reflect rounding.
- [x] Trace the inner-product penalty to the training objective and test it independently with a two-sample, two-output matrix. Treat the full-library penalty as the separation diagnostic. Its size depends on feature scales and the sampled distribution.
- [x] Preserve the ID/OOD tradeoff in the output schema. Report the ID derivative error even if support or OOD improves, and keep the pinned ID overlap and paper/release deviations visible.
- [x] Complete all 15 fits and compare paired directions. The observed mean F1 gap of +0.063 falls below the task card's approximate +0.15 reference and the paired sample SD of 0.174.

## Five-seed results

The Table 1 comparison uses the analytic vector field for derivative quantities, following Appendix G.1. The aggregate retains both target variants and three forms of each derivative metric. It stores elementwise MSE, normalized MSE, and Table 1 display values. Numerical agreement bands use one observed sample SD per arm and quantity to describe agreement at the observed seed spread. [Appendix G.1](https://arxiv.org/html/2606.19145v2#A7.SS1) · [Results](claims/pendulum_table1/results.json)

| OrthoReg − L2 within seed | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Support F1 | +0.1270 | −0.0682 | +0.1714 | −0.1667 | +0.2500 |
| Active terms | −2 | −5 | −3 | −2 | −8 |
| ID normalized derivative MSE, analytic | +6.272e−6 | +1.009e−4 | +8.985e−7 | +5.274e−6 | +5.663e−7 |
| OOD-T3 normalized derivative MSE, analytic | +2.060e−4 | +3.844e−4 | +2.178e−4 | +1.084e−4 | +2.233e−4 |

The released setup reproduced the sparser support and higher ID error directions. The F1 gains varied by seed. OOD-T3 error was higher for OrthoReg in all five pairs on both target types. Table 1 remains inconclusive because the released setup differs from the paper's stated time grid, network width and depth, and library size, and the sweep cannot isolate the effect of those differences. The unequal symbolic L1 weights also limit attribution to neural regularization alone. `train_matches_id` was true in all 15 audits. [Aggregate and within-seed differences](claims/pendulum_table1/logs/summary.json)

The measured hybrid OOD-T3 normalized derivative MSE is about 0.027 raw, or 2.7e-4 on the Table 1 display scale. The measured entries are roughly 2–5 orders of magnitude below the published 0.02, 7.90, and 34.00 (in units of ×10² for OrthoReg, L2, and pure symbolic). [Table 1](https://arxiv.org/html/2606.19145v2#S5.T1)

Both hybrids missed the in-library damping term `x1 → x1′` in every seed at the `1e-3` threshold. Pure symbolic retained it in every seed alongside more extra terms. [Coefficient support figure](figures/orthoreg_support_heatmap.png)

All 15 fits used 2,000 epochs on the L4. The collector preserved the original trajectory hashes. Four arm comparisons matched bitwise and six required a cache comparison. Each bounded comparison checked the six original dataset bundles, exact time grids and initial conditions, audit hashes, and maximum absolute differences. The observed maxima were `1.9073486328125e-6` for states and `1.062154769897461e-4` for smoothed derivatives. Aggregation completed from the saved audits after this check. [Suite completion](claims/pendulum_table1/logs/suite-complete.json)

### ApexPINN and portfolio

For a grey-box ApexPINN extension, define a small operator library for the known physics and let a learned residual cover missing terms. Measure empirical overlap on the same collocation samples before interpreting fitted coefficients as physical parameters. The pendulum comparison suggests testing known-parameter recovery and shifted-condition prediction together, since reducing overlap can come with a fit cost on the observed regime.

## Secondary Pendulum Ablation (`pendulum-ablation-v1`)

Appendix G.7 and the release use symbolic L1 weights of 0.003 for OrthoReg and 0.001 for L2. That comparison varies neural regularization and symbolic sparsity together. In the released architecture, equalizing L1 at 0.001 changed the mean paired OOD-T3 gap (OrthoReg minus L2) from +2.663e-4 to −9.787e-5 across three seeds (paired two-sided `p = 0.19`, statistically inconclusive). Equalizing at 0.003 left the mean positive (+3.179e-5). [Appendix G.7](https://arxiv.org/html/2606.19145v2#A7.SS7)

The L4 ablation compares seeds 0–2 across nine conditions, including a held-out ID split (seed 1001) and a linear damping diagnostic (`|W[x1 → v′]| > 1e-3`, true magnitude 0.20). The first 51 fits ran on app `ap-xvodGZ7uyA9QSWbARFgKeh` (1,947.481 s wall time, $2.30299393 recorded billing). App `ap-Izza7tfXE2C6mu5HXuO3oQ` reused those fits and added six `paper_g7_true` fits (507.176 s wall time, $0.18416394 recorded billing). [Ablation harness](orthoreg_ablation.py)

The table reports paired deltas as mean ± sample SD across three seeds. ID and OOD-T3 are raw normalized derivative MSE against the analytic field.

| Contrast (`OrthoReg arm − Matched baseline`, `n=3`, `Mean ± Sample SD`) | Δ Support F1 | Δ Active Terms | Δ Held-out ID Norm. MSE | Δ OOD-T3 Norm. MSE | OrthoReg / Baseline `α` > `1e-3` |
|---|---:|---:|---:|---:|---:|
| `baseline` (`600/64/18`, `l1: 0.003 vs 0.001`) | `+0.089 ± 0.142` | `−3.67 ± 1.53` | `+3.502e-5 ± 5.513e-5` | **`+2.663e-4 ± 1.028e-4`** | `0/3` vs `0/3` |
| `equal_l1_0001` (`both l1=0.001`) | `+0.046 ± 0.042` | `−3.67 ± 5.51` | `−1.489e-5 ± 2.099e-5` | **`−9.787e-5 ± 8.806e-5`** | `0/3` vs `0/3` |
| `equal_l1_0003` (`both l1=0.003`) | `−0.073 ± 0.126` | `+2.00 ± 3.46` | `+4.343e-5 ± 7.469e-5` | `+3.179e-5 ± 2.019e-4` | `0/3` vs `0/3` |
| `time_100` (`100` steps, `l1: 0.003 vs 0.001`) | `+0.051 ± 0.131` | `−2.33 ± 0.58` | `+3.853e-6 ± 1.701e-6` | `+1.813e-4 ± 1.544e-5` | `0/3` vs `0/3` |
| `width_128` (`hidden=128`, `l1: 0.003 vs 0.001`) | `+0.028 ± 0.211` | `−2.00 ± 1.00` | `+1.316e-5 ± 1.351e-5` | `+2.166e-4 ± 1.733e-5` | `0/3` vs `0/3` |
| `slots_20` (`include_bias=True`, `l1: 0.003 vs 0.001`) | `+0.159 ± 0.217` | `−5.67 ± 5.03` | `+3.858e-6 ± 4.212e-6` | `+1.701e-4 ± 8.667e-5` | `0/3` vs `1/3` |
| `centered_theta` vs `equal_l1_0001/l2` (`both l1=0.001`) | `+0.013 ± 0.087` | `−1.00 ± 3.46` | `+4.487e-6 ± 3.797e-6` | **`−9.492e-5 ± 3.772e-5`** | `0/3` vs `0/3` |
| `paper_aligned` (100/128/20 + equal L1=0.001, 2 hidden layers) | `−0.001 ± 0.071` | `−1.33 ± 0.58` | `−3.361e-6 ± 3.792e-6` | **`−5.617e-5 ± 8.801e-6`** | `0/3` vs `1/3` |
| `paper_aligned` with standardized features vs L2 (same grid, width, slots, depth, and L1) | `−0.005 ± 0.048` | `−2.00 ± 5.20` | `−3.510e-6 ± 9.274e-6` | **`−4.958e-5 ± 4.441e-6`** | `0/3` vs `1/3` |
| `paper_g7_true` (100/128/20, 3 hidden layers, L1 0.003 vs 0.001) | `+0.0641 ± 0.1134` | `−3.67 ± 1.53` | `+2.187e-5 ± 2.909e-5` | `+1.878e-4 ± 2.209e-5` | `0/3` vs `0/3` |

In `paper_g7_true`, mean F1 was 0.4167 for OrthoReg and 0.3526 for L2, with 5.67 and 9.33 active terms, respectively. Mean held-out ID error was 4.719e-5 vs 2.532e-5. Mean OOD-T3 error was 0.02734337 vs 0.02715561 on analytic targets and 0.02719509 vs 0.02700782 on smoothed targets. OrthoReg had higher OOD-T3 error in all three pairs on both target types. Across all 57 fits, damping was active in 0/33 OrthoReg fits and 2/24 L2 fits. The largest absolute difference between released and held-out ID error was 9.422e-6 on analytic targets.

[Ablation figure](figures/orthoreg_causal_ablation.png) · [Paired contrasts](figures/orthoreg_causal_ablation.csv) · [Per-fit metrics](figures/orthoreg_causal_ablation_per_fit.csv)
