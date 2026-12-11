---
orphan: true
---

# Augmentation timing audit

The CLI rerun covers 39 augmentation methods and 101 archived scenarios. Each portable C++ operation and its independent equation ran on the same recorded calibration inputs, with the same parameters and seed. Every sampled result reproduced the archived output for its arm. Mixup and LocalMixup also check the mixed targets, the ordered parents, and their weights.

The Python SDK rerun covers all 101 scenarios through the archived qualification source `c8c44647f29afced850cf7f26ba746c426697de7` (SDK 1.4.15). Each arm reproduced its archived executed recipe and output. Each fixture has both a method measurement inside a public SDK run and a separately measured end-to-end pipeline. The published SDK 1.4.16 refused the three archived supervised Mixup recipes in a separate probe. SDK spline measurements use SciPy 1.17.1, which reproduced both archived FITPACK outputs exactly. The standalone spline clock uses the original pinned SciPy 1.11.4.

## What changed

- The previous CLI comparison clocked a native `n4m_procedure_run` against Python estimator wrappers. The wrappers also selected fixtures, copied or checked inputs, and called an empty `fit` on many fixtures. In 62 shared spectral scenarios, a call trace directly observed a distance matrix and a full sort for unrelated LocalMixup fixtures. The two smoothing spline references use the same shared wrapper. The 16 physical scenarios rebuilt absorbance fixtures and verified inputs within the reference clock.
- The standalone mixture ratio already captured the native operation within the C++ process. It measured all native samples before all reference samples. Historical qualification runs also recorded a wider C++ clock that included process startup and data transfer.
- The old SDK method measurements clocked outer wrapper calls. Rebuilding the shared reference fixtures remained inside the Python method window. The revised clocks use the native ABI call and the selected independent equation on checked calibration inputs. Five timed samples follow three warm-up pairs for both method and pipeline measurements.
- The catalog had used an archived numerical comparison flag to divide individual CLI run times. Binding drivers could include file reads, input and output conversion, or file writes, while the paired native run used a different window. The run details and matrix now show these absolute clocks as observations. Dedicated timing receipts supply the displayed ratios.

## Measurement boundary

The portable CLI runner prepares the request before calling `n4m_procedure_run`. The reference resolves the selected equation before the clock. Each operation includes the seed reset, the method-specific calculations, and generation of its result arrays. Result capture, hashing, IPC and file I/O happen outside both clocks. Both workers run on the same logical CPU with a single native context thread and one thread per numerical library pool.

Three warm-up pairs precede 30 timed pairs per fixture. A targeted repeat used 40 pairs on the five Mixup and spline simplification fixtures selected for repeat checking. Each pair alternates its leading arm. Short operations repeat in equal-sized blocks and each sample reports the mean milliseconds per call. The chart and table use the median of those samples and expose the median absolute deviation (MAD). Each fixture's evidence retains the sample sequence, warm-up samples, repeat count, runtime versions, executable and native library digests, and archived output identities. The per-method summary is the geometric mean of the fixture ratios. Across the CLI arms, the median relative MAD was 5.2%. The highest was 24.1%, on the large uniform spline x simplification reference. The recorded dispersion limits how precisely the ratios can be read.

The CLI comparisons cover synthetic calibration matrices of 100 by 50, 20 by 220, 24 by 24, and 17 by 7. The independent reference is the declared NumPy/SciPy equation or FITPACK callable for each method. The other language routes are n4m bindings.

## Results by method

Ratios are reference time divided by measured n4m time. The previous ratios are included to show the impact of the clock correction.

| Method | Fixtures | Previous CLI | Matched CLI | SDK method | SDK pipeline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `drift.linear_drift` | 3 | 7.23× | 8.14× | 7.16× | 1.00× |
| `drift.path_length` | 3 | 9.53× | 7.68× | 5.96× | 1.00× |
| `drift.poly_drift` | 3 | 10.58× | 9.63× | 10.35× | 1.18× |
| `edge_artifacts.detector_rolloff` | 2 | 4.39× | 2.03× | 3.21× | 1.02× |
| `edge_artifacts.edge_artifacts` | 2 | 1.98× | 1.58× | 1.93× | 0.96× |
| `edge_artifacts.edge_curvature` | 2 | 1.95× | 0.48× | 2.11× | 1.01× |
| `edge_artifacts.stray_light` | 2 | 1.87× | 1.31× | 1.62× | 1.24× |
| `edge_artifacts.truncated_peak` | 2 | 15.61× | 13.63× | 11.39× | 1.06× |
| `environmental.moisture` | 2 | 4.36× | 3.93× | 3.78× | 1.05× |
| `environmental.temperature` | 2 | 4.32× | 2.64× | 4.08× | 1.00× |
| `mixup.local_mixup` | 2 | 32.63× | 47.76× | 14.82× | 1.02× |
| `mixup.mixup` | 1 | 12.30× | 15.75× | 9.51× | 1.07× |
| `noise.gaussian_noise` | 3 | 4.61× | 3.92× | 4.53× | 1.01× |
| `noise.hetero_noise` | 3 | 3.48× | 3.25× | 3.73× | 1.02× |
| `noise.multiplicative_noise` | 3 | 11.23× | 9.47× | 6.86× | 0.95× |
| `noise.spike_noise` | 2 | 69.96× | 31.20× | 14.01× | 0.99× |
| `random.random_x_op` | 6 | 22.61× | 1.83× | 3.15× | 0.96× |
| `random.rotate_translate` | 2 | 32.48× | 7.16× | 8.48× | 1.05× |
| `scattering.batch_effect` | 4 | 49.39× | 11.60× | 7.54× | 1.02× |
| `scattering.dead_band` | 4 | 52.23× | 14.47× | 7.21× | 0.96× |
| `scattering.emsc_distort` | 2 | 32.64× | 8.08× | 8.71× | 0.94× |
| `scattering.instrument_broaden` | 4 | 14.00× | 1.67× | 4.70× | 0.97× |
| `scattering.particle_size` | 2 | 2.40× | 1.60× | 2.67× | 0.99× |
| `scattering.scatter_sim_msc` | 2 | 70.61× | 8.49× | 5.14× | 0.99× |
| `spectral.band_mask` | 4 | 53.25× | 89.53× | 20.04× | 0.97× |
| `spectral.band_perturb` | 2 | 93.81× | 80.77× | 18.78× | 1.04× |
| `spectral.channel_dropout` | 4 | 11.20× | 2.65× | 3.27× | 1.00× |
| `spectral.gauss_jitter` | 2 | 22.03× | 11.86× | 11.99× | 1.08× |
| `spectral.local_clip` | 2 | 107.91× | 196.80× | 92.63× | 1.11× |
| `spectral.magnitude_warp` | 2 | 24.50× | 9.61× | 9.02× | 1.14× |
| `spectral.unsharp_mask` | 2 | 12.03× | 1.92× | 3.64× | 1.06× |
| `splines.spline_curve_simplification` | 4 | 61.46× | 57.10× | 44.31× | 1.19× |
| `splines.spline_smoothing` | 2 | 1.53× | 1.28× | 1.27× | 1.09× |
| `splines.spline_x_perturbations` | 2 | 11.89× | 11.57× | 12.64× | 1.16× |
| `splines.spline_x_simplification` | 4 | 71.27× | 66.84× | 41.83× | 1.22× |
| `splines.spline_y_perturbations` | 2 | 5.31× | 2.35× | 4.00× | 1.03× |
| `wavelength.local_warp` | 2 | 8.06× | 4.12× | 4.37× | 1.02× |
| `wavelength.wavelength_shift` | 2 | 9.59× | 2.76× | 4.24× | 0.93× |
| `wavelength.wavelength_stretch` | 2 | 8.60× | 3.31× | 3.99× | 1.00× |

## Screen across all categories

The audit scanned all 1,290 archived scenarios. Of 26,338 distinct raw CLI comparison edges marked as timing pairs, 22,056 declare different clock boundaries. The recurring differences are per-fixture host I/O in preprocessing, estimator construction charged on one side of model fits, and a typed binding call compared with a native runner in selection. A different label is a review signal. The paired receipt and executed call path are the evidence for a speed claim.

| Category | Archived scenarios | Raw CLI edges with different declared boundaries | Dedicated CLI receipts |
| --- | ---: | ---: | ---: |
| `aom_pop` | 82 | 1,560 | 5 |
| `augmentation` | 101 | 2,646 | 101 |
| `diagnostics` | 95 | 0 | 62 |
| `filters` | 34 | 0 | 34 |
| `model_selection` | 21 | 0 | 13 |
| `models` | 447 | 9,432 | 428 |
| `preprocessing` | 340 | 8,256 | 340 |
| `selection` | 62 | 162 | 62 |
| `splitters` | 83 | 0 | 83 |
| `utilities` | 25 | 0 | 17 |

Outside augmentation, 1,044 dedicated CLI receipts still use their earlier protocols. None retains individual samples in the current inventory, and 1,037 omit the native revision. For example, the standalone prediction and diagnostic timing paths collect the native samples before the reference samples. R and Python reference routes use different timing drivers. These receipts require their own callable, workload and clock review before they can use the augmentation protocol's evidence standard.

## Reproduce the checks

Configure the Methods build with its source revision. Run the same script for both clocks and supply the SDK environment and the qualified CLI FITPACK interpreter.

```bash
revision=$(git rev-parse HEAD)
cmake --preset dev-release -DN4M_BUILD_GIT_REVISION="$revision"
cmake --build --preset dev-release --target n4m_standalone_role_runner
python scripts/benchmark_timings.py augmentation \
  --python /path/to/sdk/bin/python \
  --sdk-source /path/to/qualified/sdk/source \
  --fitpack-python /path/to/fitpack/bin/python \
  --out /tmp/augmentation-timings
python scripts/benchmark_timings.py audit
```

The script accepts a reconstructed fixture only when its input bytes reproduce the archived SHA-256. A missing scenario, changed output, invalid sample, or mismatched native binary causes the augmentation rerun to fail.
