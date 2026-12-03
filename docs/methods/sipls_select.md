# `sipls_select` — siPLS — Synergy Interval PLS

_Group_: **Variable selector** · _Registry tolerance_: `0.0`
 · **Original Methods operation**

## Description

siPLS synergistic interval selection (§18 Phase 5q)

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `2` | current public binding signature |
| `interval_width` | `int` | `10` | current public binding signature |
| `combination_size` | `int` | `2` | current public binding signature |
| `n_folds` | `int` | `3` | current public binding signature |

## Explanations

### Bibliographic source

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000). *Interval partial least-squares regression (iPLS): a comparative chemometric study with an example from near-infrared spectroscopy*. Applied Spectroscopy 54(3), 413–419 — same paper as `interval_select`; siPLS is the synergy-combinations extension proposed in §3. Verified primary link: [https://doi.org/10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).

### Mathematical principle

Exhaustively score every combination of $m$ fixed-size intervals (out of $I$ total) by CV-RMSE; return the best combination. This captures **synergy** — pairs (or triples) of intervals that work well together even if neither alone is the best single interval.

Combinatorial cost is $\binom{I}{m}$ which is manageable only for small $m$ (typically $m \le 4$ with $I \le 20$, giving up to ~5000 combinations). For larger search spaces use biPLS or interval-GA.

siPLS is the natural extension of iPLS when single-interval performance is unsatisfactory: it explicitly looks for complementary bands.

### Appropriate uses

Evaluating combinations of a small number of spectral intervals for interpretable regional models.

### Limits and validation

Combination count grows rapidly and results depend on the initial interval grid and validation split.

### Implementation

`n4m_feature_selection_sipls_select`. Reference: R `plsVarSel`.

### Sources and provenance

Current implementation: [cpp/src/core/sipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/sipls_selection.cpp).


### API and bindings

**C ABI (ABI 2):** [`n4m_feature_selection_sipls_select`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/feature_selection.h#L346). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.feature_selection.wrapper import SiPLS
```

Source signature: `SiPLS(*, n_components: int = 2, interval_width: int = 10, combination_size: int = 2, n_folds: int = 3)` ([`n4m/_impl/selection.py`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/selection.py#L565)).

**R (source-verified):** [`sipls_select(X, Y, n_components, interval_width = 10L, combination_size = 2L)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/methods_extra.R).

The source signature has additional required inputs, so no example call is fabricated.

**MATLAB / Octave (source-verified):** [`sipls_select(X, Y, n_components, interval_width, combination_size)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/sipls_select.m).

The source signature has additional required inputs, so no example call is fabricated.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- **Original Methods operation**. The qualification protocol below records its analytic tests.

- 📐 **`ref.r_pls`** (R · r) — `pls` 2.8.5 · strict (rmse_rel ≤ 0e+00) — R pls::simpls.fit on each interval combination and identical contiguous folds. The first minimum of pooled held-out error selects the combination.

:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)