# `mb_pls_standardized_simpls` — MB-PLS with standardized SIMPLS

_Group_: **Other** · _Registry tolerance_: `1e-08`

## Description

MB-PLS with standardized SIMPLS

> **Registry note** — Center and standardize columns, divide blocks by sqrt(width), then fit SIMPLS.

### Parameters

| Name | Type | Default | Notes |
|------|------|---------|-------|
| `n_components` | `int` | `3` | registry benchmark cell value |
| `n_blocks` | `int` | `3` | registry benchmark cell value |
| `standardized` | `bool` | `True` | registry benchmark cell value |

## Explanations

### Implementation

Python-only reference; no exported C symbol.


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

**Python:** no current AST-verified public `n4m` re-export was found for this method. The linked C ABI above is the documented surface in this checkout.

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

**Registry parity references** 📐

:::{card}
:class-card: external-refs

- 📐 **`ref.r_multiblock`** (R · r) — `multiblock` 0.8.10 · strict (rmse_rel ≤ 1e-08) — R multiblock::mbpls with calibration-only centering and scaling. The fitted coefficients predict on the explicitly transformed query blocks.

:::

_No benchmark rows recorded for this method._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)