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

Kneen & Annegarn (1996), *Algorithm for fitting XRF, SEM and PIXE X-ray spectra backgrounds*, Nuclear Instruments and Methods in Physics Research B 109–110, 209–213, https://doi.org/10.1016/0168-583X(95)00908-6.

### Mathematical principle

A lower morphological envelope is estimated with a structuring radius `half_window`: a minimum filter followed by a maximum filter on centred windows clipped at the array ends. When `smooth_half_window` is positive the envelope is smoothed by a centred moving average over the available window (0 disables smoothing), and the result is subtracted from the spectrum.

### Appropriate uses

Removing slowly varying positive backgrounds without fitting a global polynomial.

### Limits and validation

The fixed-width variant follows Liland et al. (2010), Applied Spectroscopy 64(9), 1007–1016, https://doi.org/10.1366/000370210792434350. Their R implementation shortens the windows at both ends. The available text of the original energy-variable method does not establish the exact endpoint formula. Wide features can enter the envelope.

### Implementation

`n4m.roles.RollingBall` accepts `edge_mode='linear_extrapolate'` to match primary pybaselines 1.2.1: extrapolate the opened envelope before smoothing. Thirteen cases compare all channels (max absolute 2.67e-15 at atol 1e-12 + rtol 1e-10). The default truncates the averaging window. See the discrepancy register and `benchmarks/cross_binding/model_references/rolling_ball.py`.

The ABI-2 implementation is the `n4m_transform_rolling_ball_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)