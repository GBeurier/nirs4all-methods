# `pls_diagnostic_t2` — Hotelling T² score

_Group_: **Diagnostic**

## Description

PLS Hotelling T² (§9)

### Parameters

This value is one output of the [PLS diagnostics](diagnostics_pls_diagnostics.md), which lists the parameters.

## Explanations

### Bibliographic source

Hotelling, H. (1931). *The generalization of Student's ratio*. Annals of Mathematical Statistics 2(3), 360--378. DOI [10.1214/aoms/1177732979](https://doi.org/10.1214/aoms/1177732979).

### Mathematical principle

Hotelling T² measures how unusual a score vector is. By default $T^2=\sum_j t_j^2/s_j^2$, where $s_j^2$ is the centred calibration score variance with divisor $n-1$. For an independent new row in a fixed normal score model with $k$ variables and $n$ calibration rows, $n(n-k)T^2/[k(n^2-1)]$ follows $F_{k,n-k}$. Calibration distances follow a scaled beta law under this model and tend to be smaller. In a simulation with 30 calibration rows and three variables, 1.0% of calibration rows and 4.8% of new rows exceeded the nominal 5% limit. For PLS the limit is approximate because the fitted scores depend on y.

### Appropriate uses

Flagging observations with unusual leverage in the fitted PLS score space.

### Limits and validation

T-squared detects score-space leverage rather than large residuals; thresholds require an appropriate reference population.

### Implementation

Read `t2` from the PLS diagnostics result. It returns no limit. Use [PLS monitoring](pls_monitoring.md) for limits and alarms.

### Sources and provenance

Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).


### API and bindings

**C ABI:** no standalone exported symbol is declared for this method.

[See the PLS diagnostics examples](diagnostics_pls_diagnostics.md#api-surface).

:::{card} Reference calculation
R mdatools 0.15.0 provides T² and Q. It has no DModX output. An analytic calibration example checks DModX.
:::

### Benchmarks

_This source page has no benchmark results. Qualified documentation builds add the recorded scenarios here._

---

_See also_: [benchmark overview](../benchmarks/overview.md) · [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)