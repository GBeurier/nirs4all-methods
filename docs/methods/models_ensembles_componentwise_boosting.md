# `componentwise_boosting` — Componentwise L2 boosting

## Purpose

Build a quantitative spectral calibration by incrementally adjusting the contribution of individual wavelength channels to a continuous response.

## When to use

Use this regression when an early-stopped linear calibration is appropriate and a few wavelengths should enter first. Tune stopping and shrinkage inside calibration folds. Nearby correlated bands can enter in different orders across splits, even when they produce similar predictions.

## Principle

Begin with the training target mean or a scalar offset. At each step, fit a univariate least-squares model of the current residual for every wavelength. Select the wavelength with the smallest residual sum of squares and add a fraction of its fitted coefficient. Retain the accumulated coefficients and intercept.

## Mathematics

Let $z_j$ denote calibration column $j$ after optional mean centering and let
$r^{(0)}=y-o$ for scalar offset $o$. At step $m$ choose the first channel attaining

$$
j_m=\arg\max_j\frac{\lvert z_j^\top r^{(m-1)}\rvert}{\lVert z_j\rVert_2}.
$$

Update its coefficient by $\nu z_{j_m}^\top r^{(m-1)}/\lVert z_{j_m}\rVert_2^2$
and subtract that fitted increment from the residual. With row vector $z$ on the
fitted wavelength grid, the final prediction is $o+z\beta^{(M)}$.

## Parameters

| Parameter | Type | Default | Scientific meaning |
|---|---|---|---|
| `profile` | `enum` | `"paper"` | The paper profile uses ordinary univariate fits. The mboost profile preserves a unique nonzero constant column as an intercept learner and applies its small-norm rule. Values are `paper`, `mboost`. |
| `center` | `bool` | `true` | Subtract calibration wavelength means before fitting the learners, subject to the selected profile. |
| `nu` | `double` | `0.1` | Fraction of the selected least-squares update added at each stage. The valid interval is (0, 1]. Minimum `0.0`. Maximum `1.0`. |
| `mstop` | `int` | `100` | Number of boosting steps. Zero retains the initial constant prediction. Minimum `0`. |
| `offset` | `double_array` | `[]` | A single starting prediction. An empty array uses the calibration response mean. |

## Bibliographic source

Bühlmann, P. & Yu, B. (2003). Boosting with the L2 loss: regression and classification.
Journal of the American Statistical Association 98(462), 324–339.
[DOI](https://doi.org/10.1198/016214503000125).

Hothorn, T., Bühlmann, P., Kneib, T., Schmid, M. & Hofner, B. (2010).
Model-based Boosting 2.0. Journal of Machine Learning Research 11(71), 2109–2113.
[Journal article](https://jmlr.org/papers/v11/hothorn10a.html).

## Qualification

Primary reference: mboost::glmboost 2.9-11.
Gaussian loss with equal sample weights and a scalar offset.

[Package source or manual](https://github.com/cran/mboost/blob/2.9-11/man/glmboost.Rd)

profile=mboost; Gaussian; matching center, nu, mstop and scalar offset; [] means the calibration mean. 8/8 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 8.49237e-14.

Two 50 × 14 spectral calibrations, including an explicit intercept column, disabled centering and supplied scalar offsets.
Calibration and held-out predictions of the final affine predictor.

8/8 portable CLI cells within atol 1e-12 + rtol 1e-10. Maximum absolute 1.77636e-15 and relative 8.49237e-14.
`benchmarks/cross_binding/tests/test_s17a_published.py:test_componentwise_boosting`


## API and bindings

Python uses the generic regressor.

```python
from n4m.roles import ComponentwiseBoosting

model = ComponentwiseBoosting(mstop=30, nu=0.1).fit(X_train, y_train)
y_hat = model.predict(X_test)
```

In R, pass `n4m_componentwise_boosting()` to `n4m_estimator_fit()` and call `predict()`.
C callers use the generic estimator API with method ID
`models.ensembles.componentwise_boosting`. Fitted state supports N4ME export and import.

_See also_: [methods index](index.md).
