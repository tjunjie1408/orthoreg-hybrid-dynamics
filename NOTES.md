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

These are published central values. The local fits have yet to run. The primary contrast is OrthoReg versus L2 within each seed. Pure symbolic is a reference arm. [Table 1](https://arxiv.org/html/2606.19145v2#S5.T1)

## Pass 2 · Data, model, and evaluation

- With state `(θ, v)`, the field is `θ′ = v` and `v′ = −ω₀² sin(θ) − αv + β₁ cos(3θ) + β₂ exp(−θ²) + β₃ tanh(v)`. Use regular, noiseless observations, with `(ω₀, α, β₁, β₂, β₃) = (1.0, 0.2, 0.3, 0.25, 0.15)`. OOD-T3 keeps the initial-condition rule and multiplies all five parameters by 1.2. The restoring coefficient consequently changes by 1.44×. [Generator](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L150-L242)
- The release uses degree-2 polynomial features without a bias and a unit-frequency sine and cosine for each state, giving 9 features and 18 coefficient slots. The true in-library slots are `v → θ′`, `v → v′` and `sin(θ) → v′`. The three β terms are out of library. This F1 uses the three representable slots as positives. [Library](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/feature_library.py#L85-L92) · [True coefficients](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L251-L274)
- The release runs 1,000 trajectories per split, each with 600 time points on [0, 6], in one trajectory batch per epoch (batch size 1,024). The model selects smoothed finite-difference targets. Both hybrids use the released width 64 and `num_layers=3` configuration. The paper describes 100 time points, width 128, and 20 coefficient slots. This workspace keeps the released grid, architecture, and library and records those differences when comparing to Table 1. [Pendulum config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/dataset/pendulum.yaml#L7-L33) · [Model config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/model/hybrid_sindy.yaml#L6-L17) · [Appendix G](https://arxiv.org/html/2606.19145v2#A7)
- Fit all arms with Adam for 2,000 epochs at initial LR 0.0089. Both hybrids use neural weight 0.005. Their symbolic L1 weights are 0.003 (OrthoReg) and 0.001 (L2). The release provides no pure-symbolic L1 default and the paper specifies Adam + L1 without stating an arm-specific weight. The harness uses 0.001, shared with the L2 arm, as a declared reproduction choice. [Training config](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L5-L39) · [Weight resolution](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L90-L105)
- The generator uses fixed synthetic data across model seeds, and the pinned train and ID calls have identical settings and a shared cache key. The ID score therefore measures fit on those trajectories. Export the overlap flag and ID/OOD fingerprints with each run. [Cache and generator seed](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L43-L116) · [Split calls](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L219-L242)

## Pass 3 · Formula-to-code audit

| Formula or operation | Pinned upstream file and lines | Reproduction check |
|---|---|---|
| Additive prediction `ΘW + g` and Eq. 7 objective | [experiment.py L154–175](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L154-L175), [L191–238](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L191-L238) | Use upstream model and training objective. Score the final phase-1 weights. |
| OrthoReg `Σⱼₖ [(Θᵀg)ⱼₖ/N]²` and L2 `meanᵢ Σₖ gᵢₖ²` | [orthoreg.py L58–84](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/regularization/orthoreg.py#L58-L84), [experiment.py L177–189](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L177-L189) | Flatten trajectory and time axes. Use raw features and all output channels. The hand-calculated cross-moments `[[1,1],[0,3]]` give a penalty of 11 before λ. |
| Smoothed derivative targets | [utils.py L74–93](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/utils.py#L74-L93), [datamodule.py L69–79](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datamodule.py#L69-L79) | Export scores on the released smoothed targets and on the analytic field from Eq. 9. Appendix G.1 describes ground-truth derivative scoring, while the release passes the configured finite-difference targets into its test step. |
| Elementwise derivative MSE divided by `meanᵢ(‖dyᵢ‖₂)² + 1e-8` | [experiment.py L201–208](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L201-L208), [L490–507](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L490-L507) | Compute a separate denominator on each split and target type. A printed 1.89 ID cell means 0.0189 raw. A printed 7.90 OOD-T3 cell means 790 raw. |
| Support from `abs(W) > 1e-3` and `F1 = 2 TP / (active + true)` | [experiment.py L39–65](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L39-L65), [L595–597](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/models/experiment.py#L595-L597), [training.yaml L13–16](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/configs/training/training.yaml#L13-L16) | Override the release's 0.045 reporting threshold with the paper's 0.001. Score support post hoc and leave derivative predictions intact. |
| OOD-T3 without a shifted-data refit | [pendulum.py L219–225](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/data/datasets/pendulum.py#L219-L225), [train.py L167–196](https://github.com/richtertill/OrthoReg/blob/b535dabf44e8993ae75d45bcdeb8dc761eae87c2/orthoreg/training/train.py#L167-L196) | Run the released phase-1 fit, then score the same weights on ID and OOD-T3. Explicitly disable phase 2. |

### Mitigating the task card's `review: "revise"`

- [x] Set the reproduction's dispersion to sample SD (`n−1`, five seeds) for each arm and for the within-seed differences. The pinned experiment instructions mention five-seed error bars. Table 1 and the inspected release leave the paper's printed ± convention unresolved. A printed ±0.00 may reflect rounding.
- [x] Trace the inner-product penalty to the training objective and test it independently with a two-sample, two-output matrix. Treat the full-library penalty as the separation diagnostic. Its size depends on feature scales and the sampled distribution.
- [x] Preserve the ID/OOD tradeoff in the output schema. Report the ID derivative error even if support or OOD improves, and keep the pinned ID overlap and paper/release deviations visible.
- [ ] Run the pilot and all paired fits. Compare higher F1, fewer terms, and lower OOD-T3 error against the paper's directions, alongside the ID cost. Examine the paired deltas and the task card's ~0.15 F1-gap reference before assigning a verdict.

### ApexPINN and portfolio

For a grey-box ApexPINN extension, define a small operator library for the known physics and let a learned residual cover missing terms. Measure empirical overlap on the same collocation samples before interpreting fitted coefficients as physical parameters. The pendulum comparison suggests testing known-parameter recovery and shifted-condition prediction together, since reducing overlap can come with a fit cost on the observed regime.

- **LinkedIn hook** — Can a neural residual hide the equation you were looking for? Plot paired ID-versus-OOD error arrows on log axes and show the recovered support by seed.
- **Resume hook after execution** — Reproduced a five-seed PyTorch/Hydra grey-box dynamics comparison on Modal and independently audited sparse support and parameter-shift error. Add measured effects and the observed ID tradeoff after reviewing the logs.
