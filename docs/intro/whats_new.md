# What is new in Methods 1.11

Version 1.11 adds two classifiers, a PLS that forecasts and methods for synthetic spectra, corrects several
methods and gives more
methods the default settings of their paper. If you update from version 1.10,
read the two tables below: some results change when you leave a setting at its
default. A model that you saved with 1.10 keeps its predictions, and also its
settings when you load it and fit it again.

The [changelog](https://github.com/GBeurier/nirs4all-methods/blob/main/CHANGELOG.md)
lists every change, with its size on measured or simulated data.

## Two classifiers for spectra

Both choose the spectral preprocessing during the calibration, accept two or
more classes and return class probabilities. They exist in every language.

- [AOM-PLS-DA](../methods/aom_pop_aom_pls_da.md) (`AOMPLSDA` in Python) keeps
  the one preprocessing and the number of PLS components with the lowest
  cross-validation error.
- The [AOM-Ridge classifier](../methods/aom_pop_aom_ridge_classifier.md)
  (`AOMRidgeClassifier` in Python) uses all the preprocessings together in one
  ridge model.

```python
import numpy as np
from n4m.roles import AOMPLSDA

rng = np.random.default_rng(0)
wavelengths = np.linspace(1100, 2500, 120)
variety = np.repeat(["A", "B", "C"], 20)
centre = np.repeat([1450, 1940, 2100], 20)[:, None]
band = np.exp(-0.5 * ((wavelengths - centre) / 60) ** 2)
baseline = rng.normal(0.3, 0.1, size=(60, 1))
spectra = baseline + 0.05 * band + rng.normal(0, 0.02, size=(60, 120))

train = np.arange(60) % 4 != 0
model = AOMPLSDA().fit(spectra[train], variety[train])
print(model.predict(spectra[~train]))
print(model.predict_proba(spectra[~train]).round(2))
```

## A PLS that forecasts

[Koopman PLS](../methods/models_specialized_koopman_pls.md) (`KoopmanPLS` in Python) is for spectra acquired at
regular intervals. It fits a PLS, describes how its scores move from one step to the next, and predicts the
response `horizon` steps later. Without a forecast it gives the predictions of PLS regression.

## Is one model better than the other?

[`paired_bootstrap`](../methods/diagnostics_paired_bootstrap.md) (`PairedBootstrap` in Python) gives the confidence
interval of the difference between two models scored on the same samples. Repeated scans of one sample stay together.

## The preprocessing for a second instrument

[`transfer_choice`](../methods/utilities_transfer_choice.md) (`TransferChoice` in Python) ranks 18 usual preprocessing
steps, and chains of them, by how close they bring the spectra of two instruments. It needs no target and no sample
measured on both.

## Spectra of known composition

Five new methods make synthetic spectra step by step:
[concentrations](../methods/utilities_concentration_sampler.md),
[targets or classes](../methods/utilities_target_sampler.md),
[spectra of the mixtures](../methods/preprocessing_signal_conversion_component_mixture.md),
[ATR geometry](../methods/preprocessing_signal_conversion_to_atr.md) and
[detector noise](../methods/augmentation_noise_detector_noise.md). The same seed gives the
same spectra in every language.

```python
import numpy as np
from n4m.roles import ComponentMixture, ConcentrationSampler, DetectorNoise, TargetSampler

alpha = np.array([[2.0], [5.0], [3.0]])
concentrations = ConcentrationSampler(n_samples=100, seed=1).run(alpha)["concentrations"]
protein = TargetSampler(coefficients=[100.0, 0.0, 0.0], noise_std=0.5).run(concentrations)["y"]
mixture = ComponentMixture(
    wavelengths=np.linspace(1100, 2500, 200),
    band_centers=[2050.0, 2180.0, 2100.0, 1940.0],
    band_sigmas=[40.0, 45.0, 60.0, 50.0],
    band_amplitudes=[0.6, 0.5, 0.8, 1.2],
    band_components=[0, 0, 1, 2],
)
spectra = DetectorNoise(seed=1).augment(mixture.fit(concentrations).transform(concentrations))
print(spectra.shape, protein.ravel()[:3].round(1))
```

## Number of columns before a fit

Each method can tell how many columns it gives, before you fit it. A setting that the
spectra cannot support is refused at once:

```python
from n4m.roles import SNV, CropTransformer, PLSRegression

print(SNV().output_columns(200))                           # ('exact', 200)
print(CropTransformer(start=20, end=120).output_columns(200))         # ('exact', 100)
PLSRegression(n_components=50).output_columns(20)          # error: the upper bound is 20
```

The answer is `at_most` when the data decide, for example for a selection by threshold.
The other languages have [the same function](../abi/estimator_roles.md#number-of-columns-before-a-fit).

## New default settings

These defaults now come from the paper of the method or from its reference
package. The last column gives the result of version 1.10 again: we checked it
against the published 1.10.0 package, value for value.

| Method | New default | Where it comes from | Setting of version 1.10 |
|---|---|---|---|
| [Outlier filter on the reference values](../methods/filter_y_outlier.md) | `threshold=0`: 1.5 for `iqr`, 3 for `zscore`, 3.5 for `mad` | Usual limits; Iglewicz and Hoaglin (1993) for `mad` | `threshold=1.5` |
| [Random-subspace PLS](../methods/random_subspace_pls.md) | `features_per_subspace=0`: half of the wavelengths | Ho (1998) | `features_per_subspace=10` |
| [Locally weighted PLS](../methods/lw_pls.md) (`LWPLS`) | `lambda_in_similarity=1` | R package `lwpls` | `lambda_in_similarity=0` |
| [Sparse PLS-DA](../methods/sparse_pls_da.md) | `classifier="lda"` | Chung and Keleş (2010), R package `spls` | `classifier="indicator"` |
| [Robust PLS](../methods/robust_pls.md) | Centre at the L1 median, `huber_k=0` (the published constant: 4, or 1.345 for `huber` and 4.685 for `tukey`), 30 iterations | Serneels et al. (2005), R package `chemometrics` | `preset="chemometrics_1_4_4", huber_k=1.345, max_irls_iter=5` |
| [AOM-PLS](../methods/aom_pls.md) and [POP-PLS](../methods/pop_pls.md) | Nine preprocessings of the paper, up to 15 components, five folds | [Beurier et al. (2026)](https://arxiv.org/abs/2605.13587) | `max_components=3, cv=3` and the nine preprocessings that `AOMPLSSuperblock` still uses by default (`op_kinds`, `param_offsets`, `op_params`) |
| [Ridge-PLS on chains](../methods/aom_chain_ridge_pls.md), [AOM-PLS superblock](../methods/aom_pls_superblock.md) and [AOM-Ridge-PLS superblock](../methods/aom_ridge_pls_superblock.md) | `pls_components` from 1 to 15 | Beurier et al. (2026) | `pls_components=[2]` |
| [Backward interval PLS](../methods/bipls_select.md) | Up to 10 components | R package `mdatools` | `n_components=2` |
| [Subwindow permutation analysis](../methods/selection_swpa_pls.md) | Up to 10 components | R package `plsVarSel` | `n_components=2` |
| [Backward VIP elimination (REP)](../methods/rep_select.md) | `vip_threshold=0.5` | R package `plsVarSel` | `vip_threshold=1` |

## Settings that follow a package

Some packages differ from the published method. A `preset` gives the result of
the package:

| Method | Preset | Result |
|---|---|---|
| [Robust PLS](../methods/robust_pls.md) | `chemometrics_1_4_4_l1m` | R `chemometrics::prm` with its defaults |
| [Robust PLS](../methods/robust_pls.md) | `chemometrics_1_4_4` | R `chemometrics::prm(opt = "median")` |
| [CPPLS](../methods/cppls.md) | `pls_2_8_5` | R `pls::cppls` with several responses |
| [Genetic algorithm](../methods/ga_select.md) | `plsvarsel` | R `plsVarSel::ga_pls` |

The section "Reference presets" of a method page lists the presets of the other
methods.

## Corrected methods

The earlier results of these methods were wrong in the cases below.

- [Local ridge](../methods/models_local_local_ridge.md) now uses the calibration
  spectra nearest to the new spectrum. It took those with the largest product
  with the new spectrum after centring, which are often far from it.
- [CPPLS](../methods/cppls.md) uses the value of `gamma` that you give. It always
  took 0.5. With several responses its results change for every `gamma`.
- In Python, `Normalize` and `SimpleScale` of `n4m.transform.scaling` keep the
  ranges of the calibration spectra. They took those of the new spectra.
- [Sparse PLS](../methods/sparse_simpls.md) and sparse PLS-DA use the threshold
  that you give, in the functions and classes that ignored it.
- Several methods gave other results when the spectra or the reference values
  were in another unit, or when you asked for more components than the spectra
  hold. The changelog names them.

## Models saved before version 1.10

Version 1.10 corrected [EMSC](../methods/pp_emsc.md), [EPO](../methods/pp_epo.md),
[COW](../methods/pp_cow_align.md) and [icoshift](../methods/pp_icoshift_align.md). A
model with one of them, saved by version 1.6.1 or earlier, loaded in 1.10 but
predicted other values. Version 1.11 refuses it and asks you to fit it again.

## Packages

| Language | Package | Version |
|---|---|---|
| Python | `nirs4all-methods`, `pls4all` | 1.11.0 |
| R | `n4m`, `pls4all` | 1.11.0 |
| JavaScript | `@nirs4all/methods` | 1.11.0 |
| MATLAB and GNU Octave | sources of the repository | 1.11.0 |
| Rust | `n4m` | 0.8.0 |

[Get started](getting_started.md) gives the install line of each language. The C
interface is version 2.32; the
[changes log](../abi/changes_log.md) lists its new functions.
