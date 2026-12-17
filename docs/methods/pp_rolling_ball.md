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

**C ABI (ABI 2):** [`n4m_transform_rolling_ball_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L151) · [`n4m_transform_rolling_ball_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L154) · [`n4m_transform_rolling_ball_transform`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/transform/baseline.h#L156). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.transform.baseline import RollingBall
```

Source signature: [`RollingBall(half_window: int = 20, smooth_half_window: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/baseline.py#L235).

**R** · [Usage example](https://methods.nirs4all.org/methods/pp_rolling_ball.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L1519)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/pp_rolling_ball.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/RolePipeline.m)

## Explanations

### Bibliographic source

Kneen, M. A. and Annegarn, H. J. (1996). Algorithm for fitting XRF, SEM and PIXE X-ray
spectra backgrounds. Nuclear Instruments and Methods in Physics Research Section B 109-110,
209-213. [DOI](https://doi.org/10.1016/0168-583X(95)00908-6).

Liland, K. H., Almøy, T. and Mevik, B.-H. (2010). Optimal Choice of Baseline Correction for
Multivariate Calibration of Spectra. Applied Spectroscopy 64(9), 1007-1016.
[DOI](https://doi.org/10.1366/000370210792434350).

### Mathematical principle

Estimate a lower morphological envelope with a moving minimum followed by a moving maximum. Optionally smooth the envelope, then subtract it from the original spectrum.

For spectrum $x$ and fixed-radius neighbourhood $I_j$ at channel $j$, the opening is
$b_j=\max_{k\in I_j}\min_{\ell\in I_k}x_\ell$. The fixed-width default clips all windows at
the ends. Linear extrapolation extends the opened envelope before smoothing. The
variable-width mode uses one radius for each channel in all three passes. The Liland mode
uses inclusive interior radii, alternating edge spans for the running extrema, and a separate
right-edge running sum and edge denominators for smoothing.

### Appropriate uses

Subtract a smooth lower envelope to correct spectral background drift.

Use for slowly varying backgrounds under positive peaks. Choose a morphology window wider than the peaks to preserve them. Broad or overlapping bands can be absorbed into the estimated envelope.

### Limits and validation

The R primary matched exactly on 12 CLI and 10 paired in-n4a outputs. pybaselines passed all
13 CLI and 10 in-n4a comparisons, with maximum absolute differences 2.67e-15 and 1.78e-15.
The corrected Pascal harness under Free Pascal 3.2.2 matched all 1024 channels exactly on the
nonnegative integer fixture with 16-bit-safe sums. Its in-n4a route is inapplicable.

### Implementation

The generic rolling-ball transformer exposes the filter profiles, and it returns the
corrected spectrum after subtracting the estimated background. [Native
implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c).

The primary is Liland's R baseline 1.3-7 `baseline.rollingBall`. Set `preset=liland_2010`,
`half_window=wm` and `smooth_half_window=ws`. Use finite spectra, both radii at least two and
at least `2 * max(wm, ws) + 2` channels. This preset reproduces the package's endpoint
recurrences. <a href="../divergence-register.html#rolling-ball-r-baseline-window-recurrence">Liland recurrence</a>.

To reproduce secondary pybaselines 1.2.1 `Baseline.rolling_ball`, use `radius_rule=fixed`,
`edge_mode=linear_extrapolate` and match its morphology and smoothing radii. <a href="../divergence-register.html#rolling-ball-pybaselines-extrapolate-edges">pybaselines endpoint extrapolation</a>.

Kneen and Annegarn's 1996 Pascal listing (pp. 210–211) is a CLI-only secondary. Its printed
minimum and maximum comparisons are inverted, a documentation defect that leaves the extrema
at their initial sentinels on the measured nonnegative counts. The printed width formula also
gives negative radii on channels 1–263. The corrected harness reverses both comparisons and
clamps negative radii to zero so the smoothing window is nonempty. Use `preset=kneen_1996`,
empty `channel_half_widths` and `round_background=true` to reproduce that harness. <a href="../divergence-register.html#rolling-ball-kneen-printed-comparisons">Printed Pascal listing defect</a>.

The ABI-2 implementation is the `n4m_transform_rolling_ball_*` lifecycle in libn4m.

### Sources and provenance

https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)