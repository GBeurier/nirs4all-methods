# Mixed-effects optimizer comparison

The 12 December 2026 comparison used Methods 1.7.0 on four synthetic
designs. See [mixed effects](../MIXED_EFFECTS.md) for current defaults
and the refinement of the variance estimates.

The reference uses R 4.3.3 and lme4 2.0.1. It calls `lme4::lmer` with a
`bobyqa` evaluation limit of one million and computes conditional plug-in
GLS covariance and standard errors with NumPy 2.4.6. The native fit uses
`n4m_mixed_effects_fit_v1` with relative objective tolerance `1e-10` and
3,000 maximum evaluations. Both fits use the same fixed design (including an
explicit intercept) and group IDs from `design()` in
[`generate_mixed_effects_reference.py`](../../parity/generate_mixed_effects_reference.py).
There are 96 observations, three fixed effects and two random-intercept
terms per cell.

The two fits can have nearly identical likelihoods at different variance
estimates. To check convergence, form the marginal covariance `V` and
`P = V⁻¹ − V⁻¹ X (Xᵀ V⁻¹ X)⁻¹ Xᵀ V⁻¹`. For a variance component with
derivative `D = ∂V/∂θ` the score is

`(yᵀ P D P y − trace(Q D)) / 2`,

where `Q = V⁻¹` for profiled ML and `Q = P` for REML. This gives
one diagnostic per component. At a zero variance the derivative is
one-sided. Compare the component estimates, conditional covariance and
likelihood separately. The [stored examples](../../parity/fixtures/mixed_effects_reference_v1.json)
give the reference values for these four designs.
