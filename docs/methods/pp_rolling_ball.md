# `pp_rolling_ball` — Rolling-ball morphological baseline correction

_Group_: **Baseline correction** · _C ABI_: `n4m_transform_rolling_ball_*`

## Description

Rolling-ball morphological baseline correction.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `half_window` | `int` | `20` |
| `smooth_half_window` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_transform_rolling_ball_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L124) · [`n4m_transform_rolling_ball_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L127) · [`n4m_transform_rolling_ball_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L129). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import RollingBall
```

Source signature: [`RollingBall(half_window: int = 20, smooth_half_window: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L193).

**R:** no current source-verified entry point was found for this catalog method.

**MATLAB / Octave:** no current source-verified entry point was found for this catalog method.

## Explanations

### Bibliographic source

Kneen, M. A. and Annegarn, H. J. (1996), *Algorithm for fitting XRF, SEM and PIXE X-ray spectra backgrounds*, Nuclear Instruments and Methods in Physics Research Section B 109–110, 209–213, https://doi.org/10.1016/0168-583X(95)00908-6.

Liland, K. H., Almøy, T. and Mevik, B.-H. (2010), *Optimal Choice of Baseline Correction for Multivariate Calibration of Spectra*, Applied Spectroscopy 64(9), 1007–1016, https://doi.org/10.1366/000370210792434350.

### Mathematical principle

A lower morphological envelope is estimated with a structuring radius `half_window`: a minimum filter followed by a maximum filter on centred windows clipped at the array ends. When `smooth_half_window` is positive the envelope is smoothed by a centred moving average over the available window (0 disables smoothing), and the result is subtracted from the spectrum.

### Appropriate uses

Removing slowly varying positive backgrounds without fitting a global polynomial.

### Limits and validation

The native fixed-width variant works in floating point with separately configurable morphology and smoothing radii. In the 1996 Pascal FitBack listing, SetWidth derives the half-width from channel energy and a detector peak-width model. FitBack uses that width for all three passes, restricts all windows to channels inside the spectrum, divides the smoothing sum by the number of available channels and rounds the background to integer counts. Select `profile='kneen_1996'` for variable radii across all three passes. The energy formula uses one-based channels and clips negative radii to zero. `channel_half_widths` accepts one nonnegative radius per channel. Set `round_background=False` to return the floating-point correction.

### Implementation

Primary R `baseline::baseline.rollingBall` 1.3-7 uses distinct running-window rules. All 12 CLI and all 10 strict in-n4a comparisons exceed the budget. Maximum absolute differences are 2.30 and 2.45, respectively. Secondary pybaselines 1.2.1 agrees with `edge_mode='linear_extrapolate'` over all channels in 13 CLI and 10 strict in-n4a cases (max absolute 2.67e-15 at atol 1e-12 + rtol 1e-10). The published Pascal listing is a pending CLI secondary. Its in-n4a cell is not applicable. See the discrepancy register and `benchmarks/cross_binding/model_references/rolling_ball.py`.

The ABI-2 implementation is the `n4m_transform_rolling_ball_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)