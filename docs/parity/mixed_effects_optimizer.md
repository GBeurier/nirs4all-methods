# Mixed-effects optimizer comparison

The primary uses R 4.3.3 and lme4 2.0.1. It calls `lme4::lmer` with a
`bobyqa` evaluation limit of one million and computes conditional plug-in
GLS covariance and standard errors with NumPy 2.4.6. The native fit uses
`n4m_mixed_effects_fit_v1` with relative objective tolerance `1e-10` and
3,000 maximum evaluations. Both fits use the same fixed design (including an
explicit intercept) and group IDs from `design()` in
[`generate_mixed_effects_reference.py`](../../parity/generate_mixed_effects_reference.py).
There are 96 observations, three fixed effects and two random-intercept
terms per cell.

The log likelihood and fixed effects meet the elementwise limit
`1e-12 + 1e-10 * abs(reference)` in all four profiles. The other fields
exceed it. The table gives their maximum absolute differences.

| Profile | Variances | Covariance | Standard errors | Largest strict ratio |
| --- | ---: | ---: | ---: | ---: |
| crossed-ml | 1.02855e-07 | 1.11821e-08 | 1.41654e-08 | 1510.4 |
| crossed-reml | 2.57815e-07 | 5.24847e-08 | 6.25478e-08 | 12791.4 |
| nested-ml | 4.00696e-07 | 6.66008e-08 | 9.37588e-08 | 5395.0 |
| nested-reml | 2.0184e-07 | 3.33324e-08 | 4.2836e-08 | 2257.5 |

The scores below are gradients of the same (restricted for REML)
log likelihood with respect to the three variance components in order
residual, first grouping term, second grouping term. They are evaluated
from the fitted values with the dense covariance matrix. The trace term
uses its inverse for ML and the residual projection for REML.

| Profile | Native evaluations | Native variance score | lme4 variance score | Native log likelihood | lme4 log likelihood |
| --- | ---: | --- | --- | ---: | ---: |
| crossed-ml | 64 | 1.22738e-05, 8.71809e-07, -5.67626e-07 | 6.99998e-07, -5.60405e-07, 1.26784e-07 | 27.6631603758242 | 27.6631603758195 |
| crossed-reml | 76 | 9.65887e-05, -1.22924e-05, 6.72104e-07 | 3.67046e-06, -1.84103e-06, 3.68378e-07 | 20.8712152425767 | 20.8712152425769 |
| nested-ml | 59 | 2.7914e-05, 1.0252e-07, -6.68124e-06 | 8.98801e-05, -1.99014e-06, -2.99728e-06 | 6.99577717345782 | 6.99577717344809 |
| nested-reml | 55 | 6.52088e-06, -3.14658e-07, 1.62348e-06 | 1.169e-05, 2.91439e-07, -5.33979e-06 | 0.151351709971323 | 0.151351709964047 |

The declared warnings require an absolute gradient infinity norm at most
`1e-4` in both arms, likelihood agreement within `1e-11`, and the respective
field bounds `4.01e-7`, `6.67e-8` and `9.38e-8`. Native reported convergence
in all four profiles. The common budget and its measured ratio remain in
each reported validation record.

The former statsmodels 0.15.0 route was also run on all four designs using
`MixedLM` with `VCSpec`, L-BFGS and NumPy GLS. The maximum absolute
differences from the lme4 route were `6.8909e-4` in variance components,
`1.1451e-4` in covariance and `7.6610e-7` in log likelihood. The largest
differences occurred on nested REML. This comparison supports the declared
secondary status of known divergence.
