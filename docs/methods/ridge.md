# `ridge` - direct closed-form Ridge regression

_Group_: **Regularised** · _ABI_: `n4m_estimators_ridge_fit`

## Description

By default, centre X and Y and divide each X column by its population
standard deviation (divisor $n$). The penalty applies to the standardized
coefficients. The intercept is free. For positive `alpha` and predictor
scales $D$, the coefficients in the original units are

```text
Z = (X - x_mean) D^-1
beta = D^-1 (Z'Z + alpha I)^-1 Z'(Y - y_mean)
intercept = y_mean - x_mean beta
```

For $p\le n$, the solver uses Cholesky factorization with two refinement
steps when $\|Z\|_F^2\le 10^{13}\alpha$. It falls back to augmented QR
for smaller penalties or if factorization fails. For $p>n$, it solves
the dual system on samples. At zero penalty, SVD gives the minimum-norm
least-squares solution in the fitted coordinates.

## Python Usage

```python
from n4m.estimators.regression.regularized import ridge

res = ridge(X, y, alpha=0.1)
y_hat = res["predictions"]
coef = res["coefficients"]
intercept = res["intercept"]
```

Returned keys include `coefficients`, `intercept`, `x_mean`, `x_scale`,
`y_mean`, `predictions`, scalar `rmse`, and scalar `lambda`.

Reusable sklearn-style wrapper:

```python
from n4m.estimators.regression.regularized import Ridge

model = Ridge(alpha=0.1).fit(X, y)
y_hat = model.predict(X_test)
```

## C ABI

```c
n4m_estimators_ridge_fit(ctx, cfg, &x_view, &y_view,
              &alpha, 1, &result);
```
