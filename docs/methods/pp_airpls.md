# `pp_airpls` — Adaptive iteratively reweighted penalized least squares (airPLS)

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_airpls_*`

## Description

airPLS as the authors' airPLS.m (Zhang, Chen and Liang 2010).

<details>
<summary>Full binding docstring</summary>

```text
airPLS as the authors' airPLS.m (Zhang, Chen and Liang 2010).

``edge_fraction`` and ``edge_weight`` are the authors' edge weights (wep, p);
0 and 0 give Eq. 9 of the paper.
```
</details>

## Parameters

| Name | Type | Default |
|------|------|---------|
| `lam` | `float` | `1000000.0` |
| `max_iter` | `int` | `50` |
| `tol` | `float` | `0.001` |
| `edge_fraction` | `float` | `0.1` |
| `edge_weight` | `float` | `0.05` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_airpls_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L49) · [`n4m_transform_airpls_create_v2`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L54) · [`n4m_transform_airpls_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L58) · [`n4m_transform_airpls_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L59). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import AirPLS
```

Source signature: [`AirPLS(lam: float = 1000000.0, max_iter: int = 50, tol: float = 0.001, edge_fraction: float = 0.1, edge_weight: float = 0.05)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L58).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

- Zhang, Z.-M., Chen, S. & Liang, Y.-Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. Analyst 135(5), 1138-1146. https://doi.org/10.1039/B922045C

### Mathematical principle

As the authors' airPLS.m: for a spectrum $y$ of $n$ points, start from unit weights and solve at most `max_iter` + 1 Whittaker problems $(W+\lambda D_2^\top D_2)z=Wy$ with a second-order difference penalty. After solve $j$, with $d=y-z$ and $s=|\sum_{d_i<0} d_i|$, stop when $s<\mathrm{tol}\,\|y\|_1$; otherwise the next weights are 0 where $d_i\ge 0$, `edge_weight` on the first $\lceil n\,\mathrm{edge\_fraction}\rceil$ and the last channels from $\lfloor n-n\,\mathrm{edge\_fraction}\rfloor$ (1-based) where $d_i\ge 0$, and $\exp(j|d_i|/s)$ where $d_i<0$. The output is $y-z$.

### Appropriate uses

Removal of smooth fluorescence or background drift when peaks are expected to lie mainly above the baseline.

### Limits and validation

The defaults `edge_fraction` = 0.1 and `edge_weight` = 0.05 are the authors' edge weights (wep, p), which keep the baseline anchored at both ends; `edge_fraction` = `edge_weight` = 0 is Eq. 9 of the paper (as corrected by the authors) and the rule of pybaselines. Without edge weights a single negative residual leaves one positive weight and a singular system: such rows are refused (`N4M_ERR_NUMERICAL_FAILURE`), never returned from a rounding-determined solve. The result depends strongly on $\lambda$ and on stopping; on rows that do not converge the reweighting path is chaotic (the weights reach $e^{j}$), so solvers that differ only by rounding end on different baselines. Broad, dense or negative bands can be mistaken for baseline. Methods releases before 1.7.0 used the pybaselines rule (no edge weights, weight exponent capped at 50, early exit with fewer than two negative residuals).

### Implementation

`n4m.transform.baseline.AirPLS` and the generic role use `n4m_transform_airpls_create_v2` (`n4m_transform_airpls_create` applies the default edge weights); the loop is in `cpp/src/core/preprocessing/baselines/airpls.c`. Primary reference: the authors' airPLS.m (2011-03-30) under GNU Octave 10.3, order 2, itermax = `max_iter` + 1, wep = `edge_fraction`, p = `edge_weight`. At lam 4000 on the three campaign scenarios every row stops within 11 solves or after 36 to 51. Rows that stop early meet the Whittaker conditioning budget of their final system (max abs 1.2e-10, up to 11.5 times the strict budget). The 15 later rows fail against the primary: on that path dense and sparse LU replays of the same algorithm end up to 8.4e3 apart, native and authors' code differ by up to 3.49 on 9 of them. There the residual x - z cancels below one ulp at the heavily weighted channel, in airPLS.m and n4m alike, so neither follows the exact path of an 80-digit replay. The authors' chol refuses some singular rows and returns others; the native refuses all. Secondaries: pybaselines 1.2.1 `airpls` (equivalent on the paper-rule option, within 1e-10 on smooth spectra) and the authors' R airPLS 3.0.0. Set `endpoint_mode='authors_r'` for weights exp(j max(d⁻)/s) at both endpoints. `difference_order=0` resolves to the R default of 1 in this profile, with order 2 available explicitly. Map `max_iter=itermax-1` and match the smoothing penalty. Six cells match at order 1 and lam 10 or order 2 and lam 1. A separate tall order-2 case at lam 10 exceeds the budget by a factor of 2.97. The [numerical stopping study](../parity/airpls_stopping.md) documents the pybaselines stopping divergence.

The ABI-2 implementation is the `n4m_transform_airpls_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1039/B922045C; https://github.com/zmzhang/airPLS; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/airpls.c

### Agreement at large smoothing penalties

Large smoothing penalties make airPLS sensitive to floating-point rounding. At a penalty of 4,000, the largest differences in the earlier tests that used a scaled tolerance with pybaselines 1.2.1 ranged from 2.6e-12 to 3.8e-11. The authors' airPLS.m returns no final weights, so the repository comparison takes the condition number of each row's final system from a float64 replay of the same algorithm and applies it only to rows that stop within 11 solves. Rows that need 36 to 51 solves fail against the primary: no independent witness supports n4m on them. See the [Protocol](../benchmarks/methodology.md#tolerance-for-large-smoothing-penalties).


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)