# Current method-science reference index

This generated index covers the scientific records rendered in the method pages. It complements the [lossless historical bibliography](../bibliography.md): the records below retain their source text and DOI/URL provenance, but no new BibTeX is emitted without a separately reviewed structured source.

- Curated records: **311**
- Required fields: bibliographic source, principle, uses, limits, implementation, and provenance.
- Links are checked for offline DOI/URL syntax by this generator; they are not network-fetched.

## Source inputs

- `catalog/methods/selection.bipls.yaml` — SHA-256 `6f5f32296f1de81c3230fcbc4855388b9afe3b481e916617fe47171d1fc352c1`
- `catalog/methods/selection.interval_select.yaml` — SHA-256 `0f4e2f6d35ab4eafeeb632d3dbd0217f77df95e530bc6ea11680b25dba452928`
- `catalog/methods/selection.shaving.yaml` — SHA-256 `d993675bab97f95a03ba7f206ccc5b91454d6400d9f5bb1c3b7a4dd9f4855103`
- `catalog/methods/selection.sipls.yaml` — SHA-256 `cc726a30ecc9285a5e216e1c936a80fe79e67bcf8bb021f40bffcca059456486`
- `catalog/methods/selection.spa.yaml` — SHA-256 `884d541afbb5abea80a4cfc512935a9e38d6c2fd5b7996e91726f1154a29a2b4`
- `catalog/methods/selection.t2.yaml` — SHA-256 `a53204c959d1a0f0641ab19f19f401913c2fa5ed42c0241577eddee27feac259`
- `catalog/methods/selection.variable_select.yaml` — SHA-256 `c0ea28e749da55d86d1114265eb2cce287bb9eefe0baf0d49654dcf2fbc27da0`
- `catalog/methods/selection.vip_spa.yaml` — SHA-256 `33d3a7c11464efa22559c0ad5db10e890135a98fbac7b135bb36011a141d5a0a`
- `catalog/methods/selection.wvc.yaml` — SHA-256 `6f4ceb5b15b6b7495e0b2b8a673e6d2e0c33ef1a7551dc153c7649f8a1550f28`
- `catalog/methods/selection.wvc_threshold.yaml` — SHA-256 `dfbd233988ab6a97fc891a78dc224150af383c0f1ce1245204192405aa466b9f`
- `docs/_extras/method_articles/diagnostics.yaml` — SHA-256 `ed5c45a4870879c54931f73df19152d66b17c0c84c08107e09d937475561d878`
- `docs/_extras/method_articles/model_selection.yaml` — SHA-256 `5323bd94455f55dc50ea9e859c1becba090f09967478202fc89e4d15b8dc0b77`
- `docs/_extras/method_articles/preprocessing.yaml` — SHA-256 `81dda23eddf8cd737d9082dce414ee2722d1d47815705c45373ccb3d6a3ded1a`
- `docs/_extras/method_articles/utilities.yaml` — SHA-256 `926f7ff73de3fd2c342676206540f91c94be863ea084566c2a6f2c7c3557de62`
- `docs/_extras/methods_bibliography.py` — SHA-256 `be372297de5107f79029ab621148fe40c014c1cb24f3a6166a7f1ce4f3a5163d`
- `docs/_extras/scientific_aom.py` — SHA-256 `0e06e9adff2fb50c610ff1c86af786103c87ef1208e61c82177c0e05bab95f45`
- `docs/_extras/scientific_augmentation_filter_split.py` — SHA-256 `a794fb99f8edd5141e76ab904a37f04d5f5177ba4051d259ef4a642a1d4aed91`
- `docs/_extras/scientific_legacy.py` — SHA-256 `06961db531aee1f71c0dc7fcb648b4fe67cff0d2c010ee5990b9c451a4017949`
- `docs/_extras/scientific_remaining.py` — SHA-256 `97b07b472933ca123a6f270711a45b4a60650cb7edee1009c3e878230ed7106d`

## References by documentation page

### [`aom_chain_ridge_pls`](aom_chain_ridge_pls.md) — Strict-chain AOM Ridge-PLS selector

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

### [`aom_chain_sweep_run`](aom_chain_sweep_run.md) — AOM strict-chain sweep

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

### [`aom_operator_pls_stack`](aom_operator_pls_stack.md) — AOM operator latent-score Ridge stack

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_operator_pls_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py

### [`aom_pls`](aom_pls.md) — AOM-PLS (global adaptive operator selection)

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587.

**Provenance:** Current implementation: [cpp/src/core/aom_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp).

### [`aom_pls_superblock`](aom_pls_superblock.md) — AOM PLS superblock

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

### [`aom_pop_aom_chain_fixed_fit`](aom_pop_aom_chain_fixed_fit.md) — AOM fixed-chain refit

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp

### [`aom_pop_aom_chain_scores`](aom_pop_aom_chain_scores.md) — AOM explicit-chain batch scores

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp

### [`aom_pop_aom_chain_screen_refit`](aom_pop_aom_chain_screen_refit.md) — AOM chain screen and refit

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_campaign.py

### [`aom_pop_aom_pls_da`](aom_pop_aom_pls_da.md) — AOM-PLS discriminant analysis

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). The paper reports the method but does not define its encoding, its selection criterion or its logistic head. PLS-DA: Barker, M. and Rayens, W. (2003). [DOI](https://doi.org/10.1002/cem.785).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_pls_da_reference.py

### [`aom_pop_aom_ridge_classifier`](aom_pop_aom_ridge_classifier.md) — AOM-Ridge classifier

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). Ridge: Hoerl, A. and Kennard, R. (1970). [DOI](https://doi.org/10.1080/00401706.1970.10488634). Held-out outputs for the logistic head: Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/aom_ridge_classifier_reference.py

### [`aom_pop_calibration`](aom_pop_calibration.md) — Versioned AOM branch calibration

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_calibration.py

### [`aom_pop_linear_ridge_grid`](aom_pop_linear_ridge_grid.md) — Linear Ridge grid preparation

Original Methods Linear Ridge Stack penalty grid. https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_calibration.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp

### [`aom_pop_linear_ridge_stack`](aom_pop_linear_ridge_stack.md) — Nested-OOF linear Ridge stack

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/linear_stack.cpp

### [`aom_pop_linear_stack_compress`](aom_pop_linear_stack_compress.md) — Affine linear-stack compression

Affine composition of linear predictors. See https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ensemble.h.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/linear_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_linear_stack.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/linear_ridge_stack.py

### [`aom_preprocess`](aom_preprocess.md) — AOM (Adaptive Operator Mixture) preprocessing bank

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587 introduces AOM-PLS and POP-PLS.

**Provenance:** Current implementation: [cpp/src/core/estimator/aom_adapters.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/aom_adapters.cpp).

### [`aom_ridge_active_superblock`](aom_ridge_active_superblock.md) — Active AOM Ridge superblock

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

### [`aom_ridge_blender`](aom_ridge_blender.md) — AOM Ridge out-of-fold simplex blender

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_ridge_blender.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py

### [`aom_ridge_global`](aom_ridge_global.md) — AOM Ridge global selector

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). Section 3.3 describes AOM-Ridge.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

### [`aom_ridge_mkl_superblock`](aom_ridge_mkl_superblock.md) — AOM Ridge MKL-light superblock

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

### [`aom_ridge_pls_superblock`](aom_ridge_pls_superblock.md) — AOM Ridge-PLS superblock

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

### [`aom_ridge_superblock`](aom_ridge_superblock.md) — AOM Ridge superblock

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). Supplement S1.5 describes weighted mixtures of operator kernels.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/native.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/compose/aom_superblock.py

### [`aom_robust_hpo`](aom_robust_hpo.md) — Strict-linear AOM robust-HPO screen

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_robust_hpo.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_method_result.cpp

### [`aom_staged_chain_campaign`](aom_staged_chain_campaign.md) — Staged strict-chain AOM campaign

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_campaign.py

### [`aom_sweep_run`](aom_sweep_run.md) — AOM strict-chain sweep

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_sweep.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/aom_search.py

### [`approximate_press`](approximate_press.md) — PRESS by leave-one-out refitting

Allen, D. M. (1974). *The relationship between variable selection and data augmentation and a method for prediction*. Technometrics 16(1), 125–127. Verified primary link: [https://doi.org/10.1080/00401706.1974.10489157](https://doi.org/10.1080/00401706.1974.10489157).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`aug_band_mask`](aug_band_mask.md) — Random contiguous-band masking

No single spectroscopy paper defines this operator. It is analogous to structured feature dropout, with exact band sampling defined by the native source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/band_mask.h

### [`aug_band_perturb`](aug_band_perturb.md) — Local band gain-and-offset perturbation

No canonical paper specifies this bandwise affine perturbation. It is a native spectral corruption heuristic related to offset/gain augmentation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/band_perturb.h

### [`aug_batch_effect`](aug_batch_effect.md) — Offset, slope, and gain batch effects

No canonical publication defines this three-component simulator. It is an internal instrument/session perturbation model related to affine spectral augmentation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/batch_effect.h

### [`aug_channel_dropout`](aug_channel_dropout.md) — Independent spectral-channel dropout

No canonical NIR publication defines this cellwise dropout. The exact mask and replacement rules are implementation-defined.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/channel_dropout.h

### [`aug_dead_band`](aug_dead_band.md) — Random noisy detector dead bands

No canonical paper defines this simulator. The number, width, probability, and replacement-noise rules are implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/dead_band.h

### [`aug_detector_rolloff`](aug_detector_rolloff.md) — Detector sensitivity roll-off artifact

No single paper defines the five detector presets in this implementation. They are literature-inspired internal curves; the enum and native source are the auditable specification.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/detector_rolloff.h

### [`aug_edge_artifacts`](aug_edge_artifacts.md) — Configured pipeline of four edge artifacts

No paper defines this composite. It is an implementation-defined pipeline combining truncated peaks, curvature, stray light, and detector roll-off.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_augmenters_edge_splines_random.cpp#L426

### [`aug_edge_curve`](aug_edge_curve.md) — Smooth detector-edge curvature

No canonical paper defines the smile/frown/asymmetric templates. They are internal edge-response heuristics with formulas fixed by the native source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/edge_curvature.h

### [`aug_emsc_distort`](aug_emsc_distort.md) — Random EMSC-like affine and polynomial distortion

Martens & Stark (1991), *Extended multiplicative signal correction and spectral interference subtraction*, Journal of Pharmaceutical and Biomedical Analysis 9, 625–635, DOI 10.1016/0731-7085(91)80188-F (https://doi.org/10.1016/0731-7085(91)80188-F). This operator generates EMSC-shaped distortions; it does not perform EMSC correction.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/emsc_distort.h; https://doi.org/10.1016/0731-7085(91)80188-F

### [`aug_gauss_jitter`](aug_gauss_jitter.md) — Random Gaussian smoothing jitter

No unique paper defines randomizing the smoothing width. The operator is a stochastic Gaussian convolution whose source defines boundary behavior.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/gauss_jitter.h

### [`aug_gaussian_noise`](aug_gaussian_noise.md) — Gaussian additive noise scaled to each spectrum

There is no single canonical paper for additive-noise augmentation. Bjerrum, Glahder & Skov (2017), *Data Augmentation of Spectral Data for CNN Based Deep Chemometrics*, arXiv:1710.01927 (https://arxiv.org/abs/1710.01927), is a spectroscopy-specific precedent for perturbing spectra during training.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/gaussian_noise.h; https://arxiv.org/abs/1710.01927

### [`aug_hetero_noise`](aug_hetero_noise.md) — Signal-dependent heteroscedastic noise

No single publication defines this affine noise law. It is an internal measurement-noise heuristic documented by the native implementation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/hetero_noise.h

### [`aug_instrument_broaden`](aug_instrument_broaden.md) — Gaussian instrumental broadening from FWHM

No single paper defines this implementation; Gaussian line-spread convolution is a standard instrumental-resolution model, with exact kernel construction specified in source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/instrument_broaden.h

### [`aug_linear_drift`](aug_linear_drift.md) — Random affine baseline drift

No unique paper defines this augmenter. Additive offset and slope perturbation is a spectroscopy augmentation pattern used by Bjerrum et al. (2017), arXiv:1710.01927 (https://arxiv.org/abs/1710.01927).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/linear_drift.h; https://arxiv.org/abs/1710.01927

### [`aug_local_clip`](aug_local_clip.md) — Random local 90th-percentile clipping

No canonical paper specifies this saturation heuristic. Its fixed 90th-percentile rule is defined by the native implementation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/local_clip.h

### [`aug_local_mixup`](aug_local_mixup.md) — Nearest-neighbor constrained mixup

Zhang et al. (2018). *mixup: Beyond Empirical Risk Minimization*. [Table 5](https://arxiv.org/pdf/1710.09412#page=9) compares random and nearest-neighbour pairing.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/local_mixup.h; https://arxiv.org/abs/1710.09412

### [`aug_local_warp`](aug_local_warp.md) — Piecewise-linear local wavelength warp

No paper is canonical for this piecewise linear wavelength perturbation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/local_warp.h

### [`aug_magnitude_warp`](aug_magnitude_warp.md) — Smooth multiplicative magnitude warp

No paper is canonical for this exact spectral warp. The current native linear interpolation path is the normative algorithm.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/magnitude_warp.h

### [`aug_mixup`](aug_mixup.md) — Within-batch convex mixup of spectra

Zhang, Cisse, Dauphin & Lopez-Paz (2018), *mixup: Beyond Empirical Risk Minimization*, ICLR, arXiv:1710.09412 (https://arxiv.org/abs/1710.09412).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/mixup.h; https://arxiv.org/abs/1710.09412

### [`aug_moisture`](aug_moisture.md) — Water-activity and moisture-band perturbation

No canonical paper specifies this combined sigmoid/free-bound-water model. It is an internal heuristic with source-defined 1435 and 1930 wavelength bands.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/environmental/moisture.h

### [`aug_multiplicative_noise`](aug_multiplicative_noise.md) — Per-spectrum multiplicative gain noise

Iwana, B. K. & Uchida, S. (2021). *An empirical survey of data augmentation for time series classification with neural networks*. PLOS ONE 16(7), e0254841. https://doi.org/10.1371/journal.pone.0254841.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/multiplicative_noise.h; https://arxiv.org/abs/1710.01927

### [`aug_particle_size`](aug_particle_size.md) — Particle-size and path-length scatter heuristic

No single paper defines this simulator. It is physically motivated by diffuse scattering but uses an explicit empirical power law documented in the source, not a Mie or Kubelka–Munk solver.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/particle_size.h

### [`aug_path_length`](aug_path_length.md) — Multiplicative path-length perturbation

There is no paper canonical to this random simulator. Its physical motivation is the multiplicative path-length/scatter term treated by Martens & Stark (1991), DOI 10.1016/0731-7085(91)80188-F (https://doi.org/10.1016/0731-7085(91)80188-F).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/path_length.h; https://doi.org/10.1016/0731-7085(91)80188-F

### [`aug_poly_drift`](aug_poly_drift.md) — Random polynomial baseline drift

No canonical publication specifies these random coefficient ranges. The method is a controlled extension of offset/slope spectral augmentation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/drift/poly_drift.h

### [`aug_random_x_op`](aug_random_x_op.md) — Independent random elementwise arithmetic

No canonical paper defines this operator. It is a deliberately simple internal perturbation baseline; the native source is the algorithmic specification.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/random/random_x_op.h

### [`aug_rotate_translate`](aug_rotate_translate.md) — Random hinged rotation-and-translation pattern

No canonical publication defines this piecewise-linear augmenter. Its exact hinge construction and scaling are internal nirs4all behavior.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/random/rotate_translate.h

### [`aug_scatter_sim`](aug_scatter_sim.md) — MSC-style affine scatter simulation

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39, 491–500, DOI 10.1366/0003702854248656 (https://doi.org/10.1366/0003702854248656). The augmenter simulates the affine effects that MSC is designed to remove.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/scattering/scatter_sim_msc.h; https://doi.org/10.1366/0003702854248656

### [`aug_spike_noise`](aug_spike_noise.md) — Sparse impulsive spike injection

No canonical paper defines this exact spike simulator. It is an internal artifact model; the implementation source is the normative specification.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/spike_noise.h

### [`aug_spline_curve_simplify`](aug_spline_curve_simplify.md) — Curve-control cubic-spline simplification

No canonical paper defines this particular choice of cubic spline controls.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_curve_simplification.h

### [`aug_spline_smooth`](aug_spline_smooth.md) — FITPACK cubic smoothing

Reinsch (1967), *Smoothing by spline functions*, Numerische Mathematik 10, 177–183, DOI 10.1007/BF02162161 (https://doi.org/10.1007/BF02162161), provides the classical smoothing-spline basis; the exact fixed smoothing choice here is implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_smoothing.h; https://doi.org/10.1007/BF02162161

### [`aug_spline_x_perturb`](aug_spline_x_perturb.md) — Spline-based x-axis perturbation

No canonical paper defines this random perturbation of spline knots.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_x_perturbations.h

### [`aug_spline_x_simplify`](aug_spline_x_simplify.md) — Cubic-spline reconstruction from sparse x controls

No canonical paper defines this augmentation heuristic. It uses a classical interpolating B-spline but the choice of controls is implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_simplify_common.h

### [`aug_spline_y_perturb`](aug_spline_y_perturb.md) — Smooth additive spline perturbation

No publication canonically defines this control-point noise augmenter. Its random-control construction is specified by the native source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/splines/spline_y_perturbations.h

### [`aug_stray_light`](aug_stray_light.md) — Stray-light distortion in transmittance space

No canonical publication defines this edge-enhanced profile. The physical mixing equation is standard, while its wavelength profile and optional truncation are source-defined.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/stray_light.h

### [`aug_temperature`](aug_temperature.md) — Region-specific temperature perturbation heuristic

No publication canonically defines the six coefficient presets used here. This is an internal phenomenological model; source coefficients and regions are normative.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/environmental/temperature.h

### [`aug_truncated_peak`](aug_truncated_peak.md) — Off-range Gaussian peak tails

No canonical paper defines this artifact generator. It is an internal model of bands whose centers lie just outside the measured interval.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/edge_artifacts/truncated_peak.h

### [`aug_unsharp_mask`](aug_unsharp_mask.md) — Unsharp spectral masking

Unsharp masking is a classical signal/image sharpening construction, but no single NIR paper defines this stochastic parameterization; source code is normative.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/spectral/unsharp_mask.h

### [`aug_wavelength_shift`](aug_wavelength_shift.md) — Rigid wavelength-axis shift

No unique paper defines this interpolation augmenter. It is an internal model of wavelength-registration uncertainty.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/wavelength_shift.h

### [`aug_wavelength_stretch`](aug_wavelength_stretch.md) — Wavelength-axis stretch about its center

No canonical publication specifies this augmenter; it is a wavelength-scale calibration heuristic whose exact interpolation is defined by the source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/wavelength/wavelength_stretch.h

### [`augmentation_noise_detector_noise`](augmentation_noise_detector_noise.md) — Photodetector noise in electrons

[EMVA 1288](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf), release 4.0 linear (2021), equations 13 and 14. 1/f noise: Timmer, J. and König, M. (1995). On generating power law noise. Astronomy and Astrophysics 300, 707-710. Poisson numbers: Hörmann, W. (1993). Insurance: Mathematics and Economics 12(1), 39-45. [DOI](https://doi.org/10.1016/0167-6687(93)90997-4). Cross-check with GalSim: Rowe, B. T. P. et al. (2015). Astronomy and Computing 10, 121-150. [DOI](https://doi.org/10.1016/j.ascom.2015.02.002).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/noise/detector_noise.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

### [`bagging_pls`](bagging_pls.md) — Bagging PLS

Breiman, L. (1996). *Bagging predictors*. Machine Learning 24(2), 123–140. https://doi.org/10.1007/BF00058655.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`bipls_select`](bipls_select.md) — biPLS — Backward Interval PLS

Leardi, R. & Nørgaard, L. (2004). *Sequential application of backward interval partial least
squares and genetic algorithms for the selection of relevant spectral regions*. Journal of
Chemometrics 18(11), 486–497. [DOI](https://doi.org/10.1002/cem.893).

**Provenance:** Current implementation: [cpp/src/core/bipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bipls_selection.cpp).

### [`boosting_pls`](boosting_pls.md) — Boosting PLS

Zhang, M. H., Xu, Q. S. & Massart, D. L. (2005). *Boosting partial least squares*. Analytical Chemistry 77(5), 1423--1431. DOI [10.1021/ac048561m](https://doi.org/10.1021/ac048561m). Their boosting PLS combines shrunken PLS models, each with one component, fitted iteratively to the residuals; the shrinkage value and the number of iterations are its two tuning parameters.

Related stagewise fitting of residuals with shrinkage: Friedman, J. H. (2001). *Greedy function approximation: a gradient boosting machine*. Annals of Statistics 29(5), 1189--1232. DOI [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451). Bühlmann, P. & Yu, B. (2003). *Boosting with the L2 loss: regression and classification*. Journal of the American Statistical Association 98(462), 324--339. DOI [10.1198/016214503000125](https://doi.org/10.1198/016214503000125).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`bve_select`](bve_select.md) — BVE — Backward Variable Elimination

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. DOI [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27). The VIP backward elimination of this algorithm is R plsVarSel `bve_pls`. Backward variable selection for PLS: Fernández Pierna, J. A., Abbas, O., Baeten, V. & Dardenne, P. (2009). *A Backward Variable Selection method for PLS regression (BVSPLS)*. Analytica Chimica Acta 642(1–2), 89–93. [https://doi.org/10.1016/j.aca.2008.12.002](https://doi.org/10.1016/j.aca.2008.12.002).

**Provenance:** Current implementation: [cpp/src/core/bve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/bve_selection.cpp).

### [`cars_select`](cars_select.md) — CARS — Competitive Adaptive Reweighted Sampling

Li, H., Liang, Y., Xu, Q. & Cao, D. (2009). *Key wavelengths screening using competitive adaptive reweighted sampling method for multivariate calibration*. Analytica Chimica Acta 648(1), 77–84. DOI [https://doi.org/10.1016/j.aca.2009.06.046](https://doi.org/10.1016/j.aca.2009.06.046).

**Provenance:** Current implementation: [cpp/src/core/cars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/cars_selection.cpp).

### [`continuum_regression`](continuum_regression.md) — Continuum regression (Stone and Brooks 1990)

Stone, M. & Brooks, R. J. (1990). Continuum regression: cross-validated sequentially
constructed prediction embracing ordinary least squares, partial least squares and principal
components regression. Journal of the Royal Statistical Society: Series B 52(2), 237-258.
[DOI](https://doi.org/10.1111/j.2517-6161.1990.tb01786.x).

Wang, P., Wang, H., Li, Q., Shen, D. & Liu, Y. (2024). Joint and individual component
regression. Journal of Computational and Graphical Statistics 33(3), 763-773.
[DOI](https://doi.org/10.1080/10618600.2023.2284227).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`cppls`](cppls.md) — Canonical Powered PLS (CPPLS)

Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares---a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9--10), 495--504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`di_pls`](di_pls.md) — Domain-Invariant PLS (di-PLS)

Nikzad-Langerodi, R., Zellinger, W., Lughofer, E. & Saminger-Platz, S. (2018). *Domain-Invariant Partial Least Squares Regression*. Analytical Chemistry 90(11), 6693–6701. [DOI 10.1021/acs.analchem.8b00498](https://doi.org/10.1021/acs.analchem.8b00498).

**Provenance:** Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

### [`diagnostics_adjusted_rand_index`](diagnostics_adjusted_rand_index.md) — Adjusted Rand index between two partitions

Hubert & Arabie (1985), *Comparing partitions*, Journal of Classification 2, 193–218, https://doi.org/10.1007/BF01908075.

**Provenance:** https://doi.org/10.1007/BF01908075; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_hdbscan.cpp

### [`diagnostics_bh_adjust`](diagnostics_bh_adjust.md) — Benjamini–Hochberg adjusted p-values

Benjamini & Hochberg (1995), *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing*, Journal of the Royal Statistical Society Series B 57(1), 289–300, https://doi.org/10.1111/j.2517-6161.1995.tb02031.x (the step-up procedure and its guarantee for independent test statistics); Benjamini & Yekutieli (2001), *The control of the false discovery rate in multiple testing under dependency*, The Annals of Statistics 29(4), 1165–1188, https://doi.org/10.1214/aos/1013699998 (the same procedure keeps the guarantee under positive regression dependency; the harmonic-sum correction for arbitrary dependence of that paper is not implemented).

Reference implementations: R `stats::p.adjust(method = "BH")`, R Core Team (2024), *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels 0.15.0 `multipletests(method="fdr_bh")`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.

**Provenance:** https://doi.org/10.1111/j.2517-6161.1995.tb02031.x; https://doi.org/10.1214/aos/1013699998; https://doi.org/10.25080/Majora-92bf1922-011; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

### [`diagnostics_classification_metrics`](diagnostics_classification_metrics.md) — Classification metrics for hard labels, raw scores and probabilities

Cohen (1960), A coefficient of agreement for nominal scales, https://doi.org/10.1177/001316446002000104. Gorodkin (2004), Comparing two K-category assignments by a K-category correlation coefficient, https://doi.org/10.1016/j.compbiolchem.2004.09.006.

**Provenance:** https://doi.org/10.1177/001316446002000104; https://doi.org/10.1016/j.compbiolchem.2004.09.006; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/classification_metrics.cpp

### [`diagnostics_cluster_jaccard_matrix`](diagnostics_cluster_jaccard_matrix.md) — Jaccard overlap between the clusters of two partitions

Jaccard (1912), *The distribution of the flora in the alpine zone*, New Phytologist 11(2), 37–50, https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; Hennig (2007), *Cluster-wise assessment of cluster stability*, Computational Statistics & Data Analysis 52(1), 258–271, https://doi.org/10.1016/j.csda.2006.11.025.

**Provenance:** https://doi.org/10.1111/j.1469-8137.1912.tb05611.x; https://doi.org/10.1016/j.csda.2006.11.025; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/cluster_matching_null_v1.json

### [`diagnostics_correlation_test`](diagnostics_correlation_test.md) — Pearson and Spearman correlation with a permutation test

Pearson (1895), *Note on regression and inheritance in the case of two parents*, Proceedings of the Royal Society of London 58, 240–242, https://doi.org/10.1098/rspl.1895.0041; Spearman (1904), *The proof and measurement of association between two things*, American Journal of Psychology 15(1), 72–101, https://doi.org/10.2307/1412159; Phipson & Smyth (2010), *Permutation P-values Should Never Be Zero*, Statistical Applications in Genetics and Molecular Biology 9(1), https://doi.org/10.2202/1544-6115.1585.

**Provenance:** https://doi.org/10.1098/rspl.1895.0041; https://doi.org/10.2307/1412159; https://doi.org/10.2202/1544-6115.1585; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

### [`diagnostics_energy_distance`](diagnostics_energy_distance.md) — Energy distance between groups and K-sample energy test

Székely & Rizzo (2004), *Testing for equal distributions in high dimension*, InterStat 5; Rizzo & Székely (2016), *Energy distance*, WIREs Computational Statistics 8(1), 27–38, https://doi.org/10.1002/wics.1375; Székely & Rizzo (2013), *Energy statistics: A class of statistics based on distances*, Journal of Statistical Planning and Inference 143(8), 1249–1272, https://doi.org/10.1016/j.jspi.2013.03.018.

**Provenance:** https://doi.org/10.1002/wics.1375; https://doi.org/10.1016/j.jspi.2013.03.018; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/domain_shift_v1.json

### [`diagnostics_explain_linear_shap`](diagnostics_explain_linear_shap.md) — Exact interventional SHAP of affine models

Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions, Advances in Neural Information Processing Systems 30 (Corollary 1, Linear SHAP under input feature independence), https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html and https://arxiv.org/abs/1705.07874 (the paper has no DOI; title, authors and volume were checked against the proceedings record and the corollary against the arXiv text). The interventional value function follows Janzing, Minorics and Bloebaum (2020), Feature relevance quantification in explainable AI: A causal problem, Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics, PMLR 108, 2907-2916, https://proceedings.mlr.press/v108/janzing20a.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/linear_shap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md

### [`diagnostics_explain_model_agnostic`](diagnostics_explain_model_agnostic.md) — Ask/tell group Shapley, LIME and occlusion explanations of any model

Shapley (1953), A Value for n-Person Games, in Contributions to the Theory of Games II, Annals of Mathematics Studies 28, 307-317, https://doi.org/10.1515/9781400881970-018. Permutation sampling: Strumbelj and Kononenko (2014), Explaining prediction models and individual predictions with feature contributions, Knowledge and Information Systems 41(3), 647-665, https://doi.org/10.1007/s10115-013-0679-x; antithetic (forward/reverse) orders: Mitchell, Cooper, Frank and Holmes (2022), Sampling Permutations for Shapley Value Estimation, Journal of Machine Learning Research 23, https://www.jmlr.org/papers/v23/21-0439.html. Kernel SHAP: Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions, NeurIPS 30, https://arxiv.org/abs/1705.07874. LIME: Ribeiro, Singh and Guestrin (2016), "Why Should I Trust You?": Explaining the Predictions of Any Classifier, KDD, 1135-1144, https://doi.org/10.1145/2939672.2939778. Occlusion: Zeiler and Fergus (2014), Visualizing and Understanding Convolutional Networks, ECCV, LNCS 8689, 818-833, https://doi.org/10.1007/978-3-319-10590-1_53. Interventional value function: Janzing, Minorics and Bloebaum (2020), Feature relevance quantification in explainable AI: A causal problem, AISTATS, PMLR 108, 2907-2916, https://proceedings.mlr.press/v108/janzing20a.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_session.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/grouping.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_explain.mjs; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/explain/explanation_v1.schema.json

### [`diagnostics_explain_tree_shap`](diagnostics_explain_tree_shap.md) — Path-dependent TreeSHAP over generic flat tree ensembles

Lundberg, Erion, Chen, DeGrave, Prutkin, Nair, Katz, Himmelfarb, Bansal and Lee (2020), From local explanations to global understanding with explainable AI for trees, Nature Machine Intelligence 2, 56-67, Algorithm 2, https://doi.org/10.1038/s42256-019-0138-9.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/explain.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/tree_shap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/explain/explain_common.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_explain.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_explain.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/EXPLAIN.md

### [`diagnostics_factor_association_exact`](diagnostics_factor_association_exact.md) — Exact permutation distribution of a factor-target association

No single canonical paper; exhaustive permutation tests follow Fisher (1935), *The Design of Experiments*, Oliver & Boyd, and Good (2005), *Permutation, Parametric, and Bootstrap Tests of Hypotheses*, Springer, https://doi.org/10.1007/b138696.

**Provenance:** https://doi.org/10.1007/b138696; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

### [`diagnostics_genomic_panel_stability`](diagnostics_genomic_panel_stability.md) — Marker panel stability

SciPy. [Jaccard dissimilarity of binary vectors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/stability.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

### [`diagnostics_group_means`](diagnostics_group_means.md) — Equal-weight per-group column means

Arithmetic mean of replicate measurements, summed with the error-free TwoSum transformation of Møller (1965), *Quasi double-precision in floating point addition*, BIT 5, 37–50, https://doi.org/10.1007/BF01975722.

**Provenance:** https://doi.org/10.1007/BF01975722; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_group_means.cpp

### [`diagnostics_hdbscan`](diagnostics_hdbscan.md) — HDBSCAN* density-based hierarchical clustering

Campello, Moulavi & Sander (2013), *Density-Based Clustering Based on Hierarchical Density Estimates*, in Advances in Knowledge Discovery and Data Mining (PAKDD 2013), Lecture Notes in Computer Science 7819, 160–172, https://doi.org/10.1007/978-3-642-37456-2_14 (HDBSCAN*, mutual reachability and the cluster hierarchy); Campello, Moulavi, Zimek & Sander (2015), *Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection*, ACM Transactions on Knowledge Discovery from Data 10(1), 1–51, https://doi.org/10.1145/2733381 (cluster stability, optimal flat extraction by excess of mass, and the GLOSH outlier score); McInnes & Healy (2017), *Accelerated Hierarchical Density Based Clustering*, 2017 IEEE International Conference on Data Mining Workshops (ICDMW), 33–42, https://doi.org/10.1109/ICDMW.2017.12 (the accelerated algorithm of the `hdbscan` package; the accelerated tree search is not ported, the native code runs Prim on the implicit mutual-reachability graph as scikit-learn does).

Reference implementations: Python `hdbscan` 0.8.44, McInnes, Healy & Astels (2017), *hdbscan: Hierarchical density based clustering*, The Journal of Open Source Software 2(11), 205, https://doi.org/10.21105/joss.00205; scikit-learn 1.9.1 `sklearn.cluster.HDBSCAN`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

**Provenance:** https://doi.org/10.1007/978-3-642-37456-2_14; https://doi.org/10.1145/2733381; https://doi.org/10.1109/ICDMW.2017.12; https://doi.org/10.21105/joss.00205; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/clustering/_vendored/hdbscan.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/hdbscan_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/dev/hdbscan.md

### [`diagnostics_holm_adjust`](diagnostics_holm_adjust.md) — Holm step-down adjusted p-values

Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics 6, 65–70, https://www.jstor.org/stable/4615733.

Reference implementations: R `stats::p.adjust(method = "holm")`, R Core Team (2024), *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, https://www.R-project.org/ (R 4.3.3); statsmodels 0.15.0 `multipletests(method="holm")`, Seabold & Perktold (2010), *Statsmodels: Econometric and Statistical Modeling with Python*, Proceedings of the 9th Python in Science Conference, 92–96, https://doi.org/10.25080/Majora-92bf1922-011.

**Provenance:** https://www.jstor.org/stable/4615733; https://doi.org/10.25080/Majora-92bf1922-011; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

### [`diagnostics_linear_sum_assignment`](diagnostics_linear_sum_assignment.md) — Rectangular linear sum assignment

Crouse (2016), *On implementing 2D rectangular assignment algorithms*, IEEE Transactions on Aerospace and Electronic Systems 52(4), 1679–1696, https://doi.org/10.1109/TAES.2016.140952; Kuhn (1955), *The Hungarian method for the assignment problem*, Naval Research Logistics Quarterly 2, 83–97, https://doi.org/10.1002/nav.3800020109.

**Provenance:** https://doi.org/10.1109/TAES.2016.140952; https://doi.org/10.1002/nav.3800020109; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/optimization/_vendored/rectangular_lsap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/cluster_matching_null_v1.json

### [`diagnostics_local_density`](diagnostics_local_density.md) — Native Local Outlier Factor in the k-distance neighborhood

Breunig, Kriegel, Ng and Sander (2000), *LOF: identifying density-based local outliers*, ACM SIGMOD Record 29(2), 93–104, https://doi.org/10.1145/335191.335388.

Reference implementations: R `dbscan::lof` 1.3.0, Hahsler, Piekenbrock and Doran (2019), *dbscan: Fast Density-Based Clustering with R*, Journal of Statistical Software 91(1), 1–30, https://doi.org/10.18637/jss.v091.i01; scikit-learn 1.9.1 `sklearn.neighbors.LocalOutlierFactor`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_model_comparison`](diagnostics_model_comparison.md) — Paired comparisons of models

Nadeau and Bengio (2003), [Inference for the Generalization Error](https://doi.org/10.1023/A:1024068626366). Demšar (2006), [Statistical Comparisons of Classifiers over Multiple Data Sets](https://www.jmlr.org/papers/v7/demsar06a.html).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model_comparison.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/model_comparison_reference.py

### [`diagnostics_paired_bootstrap`](diagnostics_paired_bootstrap.md) — Interval of the difference between two models

Efron, B. (1987). Better Bootstrap Confidence Intervals. Journal of the American Statistical Association 82(397), 171-185. [DOI](https://doi.org/10.1080/01621459.1987.10478410). For groups: Field, C. A. and Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical Society Series B 69(3), 369-390. [DOI](https://doi.org/10.1111/j.1467-9868.2007.00593.x).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/paired_bootstrap.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/paired_bootstrap_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_paired_bootstrap.py

### [`diagnostics_paired_distances`](diagnostics_paired_distances.md) — Paired distances

Ledoit and Wolf (2004). [A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X(03)00096-4).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/row_distances.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

### [`diagnostics_pca_monitor`](diagnostics_pca_monitor.md) — PCA monitoring with out-of-fold empirical control limits

Jackson (1991), *A User's Guide to Principal Components*, Wiley, https://doi.org/10.1002/0471725331; Nomikos & MacGregor (1995), *Multivariate SPC charts for monitoring batch processes*, Technometrics 37(1), 41–59, https://doi.org/10.1080/00401706.1995.10485888.

**Provenance:** https://doi.org/10.1002/0471725331; https://doi.org/10.1080/00401706.1995.10485888; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/domain_shift_v1.json

### [`diagnostics_pca_reference_qc`](diagnostics_pca_reference_qc.md) — Exact calibration-reference PCA without full covariance moments

Principal-component projection under sample-covariance normalization (ddof1), with a declared numerical resolution. The independent full-SVD oracle is documented at https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_permanova`](diagnostics_permanova.md) — PERMANOVA of one categorical term on Euclidean distances

Anderson (2001), *A new method for non-parametric multivariate analysis of variance*, Austral Ecology 26, 32–46, https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; McArdle & Anderson (2001), *Fitting multivariate models to community data: a comment on distance-based redundancy analysis*, Ecology 82, 290–297, https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; Anderson & ter Braak (2003), *Permutation tests for multi-factorial analysis of variance*, Journal of Statistical Computation and Simulation 73, 85–113, https://doi.org/10.1080/00949650215733; Anderson (2001), *Permutation tests for univariate or multivariate analysis of variance and regression*, Canadian Journal of Fisheries and Aquatic Sciences 58, 626–639, https://doi.org/10.1139/f01-004.

**Provenance:** https://doi.org/10.1111/j.1442-9993.2001.01070.pp.x; https://doi.org/10.1890/0012-9658(2001)082[0290:FMMTCD]2.0.CO;2; https://doi.org/10.1080/00949650215733; https://doi.org/10.1139/f01-004; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/permanova_v1.json

### [`diagnostics_permdisp`](diagnostics_permdisp.md) — PERMDISP test of multivariate dispersion

Anderson (2006), *Distance-based tests for homogeneity of multivariate dispersions*, Biometrics 62, 245–253, https://doi.org/10.1111/j.1541-0420.2005.00440.x.

**Provenance:** https://doi.org/10.1111/j.1541-0420.2005.00440.x; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/permanova_v1.json

### [`diagnostics_pls_diagnostics`](diagnostics_pls_diagnostics.md) — PLS model diagnostics: Hotelling T², Q residuals, and DModX

Hotelling, H. (1931). The generalization of Student's ratio. The Annals of Mathematical
Statistics 2(3), 360-378. [DOI](https://doi.org/10.1214/aoms/1177732979).

Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With
Principal Component Analysis. Technometrics 21(3), 341-349.
[DOI](https://doi.org/10.1080/00401706.1979.10489779).

Wold, S., Sjöström, M., Eriksson, L. (2001). PLS-regression: a basic tool of chemometrics.
Chemometrics and Intelligent Laboratory Systems 58(2), 109-130.
[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1).

**Provenance:** https://doi.org/10.1214/aoms/1177732979; https://doi.org/10.1080/00401706.1979.10489779; https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/j.chemolab.2020.103937; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp

### [`diagnostics_preflight_factor_association`](diagnostics_preflight_factor_association.md) — Factor association

Good (2005), Permutation, Parametric, and Bootstrap Tests of Hypotheses. https://doi.org/10.1007/b138696.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

### [`diagnostics_preflight_noise_proxy`](diagnostics_preflight_noise_proxy.md) — Spectral noise proxy

Savitzky and Golay (1964), Smoothing and Differentiation of Data by Simplified Least Squares Procedures. https://doi.org/10.1021/ac60214a047

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

### [`diagnostics_preflight_pca`](diagnostics_preflight_pca.md) — Resolved spectral PCA

Pearson (1901), On Lines and Planes of Closest Fit to Systems of Points in Space. https://doi.org/10.1080/14786440109462720.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

### [`diagnostics_preflight_qualification`](diagnostics_preflight_qualification.md) — Preflight dataset-qualification diagnostics

This kernel bundle has no single canonical paper. The noise proxy smooths with the Savitzky–Golay filter (Savitzky & Golay, 1964, *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, https://doi.org/10.1021/ac60214a047). Repeatability reports the one-way random-effects ICC(1,1) (Shrout & Fleiss, 1979, *Intraclass correlations: uses in assessing rater reliability*, https://doi.org/10.1037/0033-2909.86.2.420). Factor association uses eta² with the one-way ANOVA F statistic, or Cramér's V with the Pearson chi-square statistic.

**Provenance:** https://doi.org/10.1021/ac60214a047; https://doi.org/10.1037/0033-2909.86.2.420; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_preflight.cpp

### [`diagnostics_preflight_repeatability`](diagnostics_preflight_repeatability.md) — Spectral repeatability

Shrout and Fleiss (1979), Intraclass correlations. https://doi.org/10.1037/0033-2909.86.2.420

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

### [`diagnostics_preflight_snv`](diagnostics_preflight_snv.md) — Grouped standard normal variate

Barnes, Dhanoa and Lister (1989), Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra. https://doi.org/10.1366/0003702894202201.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp

### [`diagnostics_regression_metrics`](diagnostics_regression_metrics.md) — Regression and NIR prediction metrics

Phil C. Williams and Douglas C. Sobering (1993), *Comparison of Commercial Near Infrared Transmittance and Reflectance Instruments for Analysis of Whole Grains and Seeds*, Journal of Near Infrared Spectroscopy 1(1), 25–32. https://doi.org/10.1255/jnirs.3. For background on RPIQ see Bellon-Maurel et al. (2010), https://doi.org/10.1016/j.trac.2010.05.006.

**Provenance:** https://doi.org/10.1255/jnirs.3; https://doi.org/10.1016/j.trac.2010.05.006; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/nirs_metrics.c

### [`diagnostics_regression_scores`](diagnostics_regression_scores.md) — RMSE, MAE and R² from explicit residuals

Standard regression scores, summed with the error-free TwoSum transformation of Møller (1965), *Quasi double-precision in floating point addition*, BIT 5, 37–50, https://doi.org/10.1007/BF01975722.

**Provenance:** https://doi.org/10.1007/BF01975722; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_preflight.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_group_means.cpp

### [`diagnostics_repetition_spread`](diagnostics_repetition_spread.md) — Repetition spread

Ledoit and Wolf (2004). [A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X(03)00096-4).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/row_distances.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

### [`diagnostics_spectral_events_qc`](diagnostics_spectral_events_qc.md) — Declared-axis derivative events and bounded clipping

A versioned descriptive threshold protocol: native first/second differences, normal-scaled MAD with a sample-standard-deviation fallback. NumPy defines the independent difference oracle: https://numpy.org/doc/stable/reference/generated/numpy.diff.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_spectral_noise_proxy`](diagnostics_spectral_noise_proxy.md) — Second-difference MAD high-frequency descriptive proxy

A declared noise proxy under an approximately smooth signal, using normal-scaled MAD. SciPy documents the median absolute deviation definition used by the independent oracle: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_spectral_population_events_qc`](diagnostics_spectral_population_events_qc.md) — Population-relative derivative events per band position

A versioned descriptive threshold protocol: at each band position, the normal-scaled median absolute deviation (Rousseeuw and Croux, 1993, Alternatives to the Median Absolute Deviation, https://doi.org/10.1080/01621459.1993.10476408) of the derivatives across spectra. NumPy defines the independent difference oracle: https://numpy.org/doc/stable/reference/generated/numpy.diff.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_spectral_reference_qc`](diagnostics_spectral_reference_qc.md) — Declared-reference spectral RMS, SAM and affine residuals

This descriptive protocol fixes the reference, valid coordinates, OLS normalization and finite-output availability explicitly. The least-squares reference definition is documented by NumPy: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/intrinsic_diagnostics.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_intrinsic_diagnostics.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/intrinsic_diagnostics_contract.v1.json

### [`diagnostics_variance_components`](diagnostics_variance_components.md) — One-way random-effects variance components (REML) and their intervals

Patterson, H. D., Thompson, R. (1971). Recovery of inter-block information when block sizes
are unequal. Biometrika 58(3), 545-554. [DOI](https://doi.org/10.1093/biomet/58.3.545).

Harville, D. A. (1977). Maximum Likelihood Approaches to Variance Component Estimation and to
Related Problems. Journal of the American Statistical Association 72(358), 320-338.
[DOI](https://doi.org/10.1080/01621459.1977.10480998).

Shrout, P. E. and Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater
reliability. Psychological Bulletin 86(2), 420–428.
[DOI](https://doi.org/10.1037/0033-2909.86.2.420).

**Provenance:** https://doi.org/10.1093/biomet/58.3.545; https://doi.org/10.1080/01621459.1977.10480998; https://doi.org/10.18637/jss.v067.i01; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variance_components.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_variance_components.cpp

### [`ds`](ds.md) — Direct Standardisation

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). Multivariate instrument standardization. Analytical Chemistry 63(23), 2750–2756. https://doi.org/10.1021/ac00023a016

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`ecr`](ecr.md) — ECR — Elastic Component Regression

Li, H.-D., Liang, Y.-Z. & Xu, Q.-S. (2010). *Uncover the path from PCR to PLS via elastic component regression*. Chemometrics and Intelligent Laboratory Systems 104(2), 341--346. DOI [10.1016/j.chemolab.2010.08.003](https://doi.org/10.1016/j.chemolab.2010.08.003).

**Provenance:** Current implementation: [cpp/src/core/ecr.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ecr.cpp).

### [`emcuve_select`](emcuve_select.md) — EMCUVE — Ensemble MC-UVE

Han, Q.-J., Wu, H.-L., Cai, C.-B., Xu, L. & Yu, R.-Q. (2008). *An ensemble of Monte Carlo uninformative variable elimination for wavelength selection*. Analytica Chimica Acta 612(2), 121–125. DOI [https://doi.org/10.1016/j.aca.2008.02.032](https://doi.org/10.1016/j.aca.2008.02.032). UVE: Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. DOI [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

**Provenance:** Current implementation: [cpp/src/core/emcuve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/emcuve_selection.cpp).

### [`filter_composite`](filter_composite.md) — Boolean composition of sample keep masks

No paper canonically defines this composition wrapper. Boolean aggregation of precomputed masks is an implementation utility, not a new outlier-detection algorithm.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/composite.h

### [`filter_correlation`](filter_correlation.md) — Absolute Pearson-correlation feature filter

There is no single canonical feature-selection paper for this use of Pearson correlation. The absolute-score threshold and top-k policy are implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`filter_leverage`](filter_leverage.md) — Hat-matrix or PCA-score leverage filter

Rousseeuw & van Zomeren (1990), *Unmasking Multivariate Outliers and Leverage Points*, JASA 85, 633–639, DOI 10.1080/01621459.1990.10474920 (https://doi.org/10.1080/01621459.1990.10474920), provides the leverage/outlier context; the fallback and thresholds here are implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/high_leverage.h; https://doi.org/10.1080/01621459.1990.10474920

### [`filter_quality`](filter_quality.md) — Rule-based row-level spectral quality filter

No canonical paper defines this conjunction of data-quality checks. It is an explicit internal quality-control rule set whose thresholds are user policy.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/spectral_quality.h

### [`filter_variance`](filter_variance.md) — Population-variance feature filter

Variance thresholding is a basic descriptive-statistics filter with no single canonical method paper. The shipped scoring and tie behavior are defined by the ABI implementation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`filter_x_outlier`](filter_x_outlier.md) — Multistrategy X-space outlier filter

Liu, Ting & Zhou (2008), *Isolation Forest*, IEEE ICDM, 413–422 ([DOI](https://doi.org/10.1109/ICDM.2008.17)); Breunig, Kriegel, Ng & Sander (2000), *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD, 93–104 ([DOI](https://doi.org/10.1145/342009.335388)); Rousseeuw & Van Driessen (1999), *A Fast Algorithm for the Minimum Covariance Determinant Estimator*, Technometrics 41(3), 212–223 ([DOI](https://doi.org/10.1080/00401706.1999.10485670)). Croux & Haesbroeck (1999), *Influence Function and Efficiency of the Minimum Covariance Determinant Scatter Matrix Estimator*, Journal of Multivariate Analysis 71(2), 161–190 ([DOI](https://doi.org/10.1006/jmva.1999.1839)); Pison, Van Aelst & Willems (2002), *Small Sample Corrections for LTS and MCD*, Metrika 55(1–2), 111–123 ([DOI](https://doi.org/10.1007/s001840200191)).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/x_outlier.h; https://doi.org/10.1109/ICDM.2008.17; https://doi.org/10.1145/342009.335388; https://doi.org/10.1080/00401706.1999.10485670

### [`filter_y_outlier`](filter_y_outlier.md) — Univariate target outlier filter

No single paper defines this four-rule facade. IQR fences, z scores, percentiles, and scaled MAD are classical robust/descriptive rules; the exact NumPy-compatible percentile interpolation is source-defined. The limit 3.5 of the MAD rule: Iglewicz, B. & Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. ASQC Quality Press.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/filters/y_outlier.h

### [`fused_sparse_pls`](fused_sparse_pls.md) — SIMPLS with global shrinkage and coefficient smoothing

Original n4m post-fit heuristic built on Sijmen de Jong (1993), *SIMPLS: An alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`ga_select`](ga_select.md) — GA-PLS — Genetic Algorithm variable selection

Leardi, R. (2000). *Application of genetic algorithm–PLS for feature selection in spectral data sets*. Journal of Chemometrics 14(5–6), 643–655. DOI [https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E](https://doi.org/10.1002/1099-128X(200009/12)14:5/6%3C643::AID-CEM621%3E3.0.CO;2-E). The hybrid algorithm with backward stepwise elimination: Leardi, R. & Lupiáñez González, A. (1998). *Genetic algorithms applied to feature selection in PLS regression: how and when to use them*. Chemometrics and Intelligent Laboratory Systems 41(2), 195–207. [https://doi.org/10.1016/S0169-7439(98)00051-3](https://doi.org/10.1016/S0169-7439(98)00051-3). Hasegawa, K., Miyashita, Y. & Funatsu, K. (1997). *GA strategy for variable selection in QSAR studies: GA-based PLS analysis of calcium channel antagonists*. Journal of Chemical Information and Computer Sciences 37(2), 306–310. [DOI](https://doi.org/10.1021/ci960047x).

**Provenance:** Current implementation: [cpp/src/core/ga_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ga_selection.cpp).

### [`gpr_pls`](gpr_pls.md) — Gaussian Process on PLS scores

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §6.4 (Gaussian Processes). — combined with a preliminary PLS dimensionality reduction for spectroscopy. [https://link.springer.com/book/9780387310732](https://link.springer.com/book/9780387310732).

**Provenance:** Current implementation: [cpp/src/core/gpr_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/gpr_pls.cpp).

### [`group_sparse_pls`](group_sparse_pls.md) — Group PLS (gPLS, Liquet et al. 2016)

Liquet, B., Lafaye de Micheaux, P., Hejblum, B. P. & Thiébaut, R. (2016). *Group and sparse group partial least square approaches applied in genomics context*. Bioinformatics 32(1), 35--42. DOI [10.1093/bioinformatics/btv535](https://doi.org/10.1093/bioinformatics/btv535). It defines gPLS (group selection) and sgPLS (group and within-group selection) by a group-lasso penalty on the PLS weight vectors; this method is gPLS. The record was checked against Crossref.

Group-lasso penalty: Yuan, M. & Lin, Y. (2006). *Model selection and estimation in regression with grouped variables*. Journal of the Royal Statistical Society: Series B 68(1), 49--67. DOI [10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`interval_generator`](interval_generator.md) — Fixed and overlapping interval expansion

No canonical paper: this is a deterministic interval-construction and column-copy operation; `interval_fit` is its normative definition.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp#L2150-L2178

### [`interval_select`](interval_select.md) — iPLS — Interval PLS (moving-window)

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000).
*Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an
Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419.
[DOI](https://doi.org/10.1366/0003702001949500).

**Provenance:** Current implementation: [cpp/src/core/interval_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/interval_selection.cpp).

### [`ipw_select`](ipw_select.md) — IPW — Iterative Predictor Weighting

Forina, M., Casolino, C. & Pizarro Millán, C. (1999). *Iterative predictor weighting (IPW) PLS: a technique for the elimination of useless predictors in regression problems*. Journal of Chemometrics 13(2), 165–184. DOI [https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y](https://doi.org/10.1002/(SICI)1099-128X(199903/04)13:2%3C165::AID-CEM535%3E3.0.CO;2-Y).

**Provenance:** Current implementation: [cpp/src/core/ipw_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ipw_selection.cpp).

### [`irf_select`](irf_select.md) — Interval Random Frog (IRF) selection

Yun, Y.-H., Li, H.-D., Wood, L. R. E., Fan, W., Wang, J.-J., Cao, D.-S., Xu, Q.-S. & Liang, Y.-Z. (2013). *An efficient method of wavelength interval selection based on random frog for multivariate spectral calibration*. Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy 111, 31–36. DOI [10.1016/j.saa.2013.03.083](https://doi.org/10.1016/j.saa.2013.03.083).

**Provenance:** Current implementation: [cpp/src/core/irf_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/irf_selection.cpp).

### [`iriv_select`](iriv_select.md) — IRIV — Iteratively Retaining Informative Variables

Yun, Y. H., Wang, W. T., Tan, M. L., Liang, Y. Z., Li, H. D., Cao, D. S., Lu, H. M. & Xu, Q. S. (2014). *A strategy that iteratively retains informative variables for selecting optimal variable subset in multivariate calibration*. Analytica Chimica Acta 807, 36–43. DOI [https://doi.org/10.1016/j.aca.2013.11.032](https://doi.org/10.1016/j.aca.2013.11.032).

**Provenance:** Current implementation: [cpp/src/core/iriv_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/iriv_selection.cpp).

### [`kernel_pls_rbf`](kernel_pls_rbf.md) — Centered-Gram SIMPLS kernel regression

Sijmen de Jong (1993). *SIMPLS: An alternative approach to partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251–263. https://doi.org/10.1016/0169-7439(93)85002-X.

**Provenance:** Current implementation: [cpp/src/core/kernel_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp).

### [`lw_pls`](lw_pls.md) — Locally weighted PLS (LW-PLS)

Kim, S., Kano, M., Nakagawa, H. & Hasebe, S. (2011). *Estimation of active pharmaceutical ingredients content using locally weighted partial least squares and statistical wavelength selection*. International Journal of Pharmaceutics 421(2), 269--274. DOI [10.1016/j.ijpharm.2011.10.007](https://doi.org/10.1016/j.ijpharm.2011.10.007). The similarity weight $\exp(-d_i/(\sigma_d\phi))$ used below is quoted from the documentation of the R package `lwpls` 0.3.0, which attributes the method to this paper and credits H. Kaneko's reference LW-PLS implementation; the paper itself was not read for this page.

Comparison of the two strategies of locally weighted PLS (weights on every calibration row, and weights on preselected nearest neighbours only): Lesnoff, M., Metz, M. & Roger, J.-M. (2020). *Comparison of locally weighted PLS strategies for regression and discrimination on agronomic NIR data*. Journal of Chemometrics 34(5), e3209. DOI [10.1002/cem.3209](https://doi.org/10.1002/cem.3209).

Reference package: Goueguel, C. L. (2026). *lwpls: locally-weighted partial least squares for 'tidymodels'*. R package version 0.3.0, <https://CRAN.R-project.org/package=lwpls>. The article records were checked against Crossref; the package citation is the output of R `citation("lwpls")`.

**Provenance:** Current implementation: [cpp/src/core/lw_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/lw_pls.cpp).

### [`mb_pls`](mb_pls.md) — Multi-block PLS (Westerhuis 1998)

Westerhuis, J. A., Kourti, T. and MacGregor, J. F. (1998). Analysis of multiblock and
hierarchical PCA and PLS models. Journal of Chemometrics 12(5), 301-321.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S).

Liland, K. H. (2025). multiblock: Multiblock Data Fusion in Statistics and Machine Learning.
R package version 0.8.10. [Publication](https://CRAN.R-project.org/package=multiblock).

Baum, A. and Vermue, L. (2019). Multiblock PLS: Block dependent prediction modeling for
Python. Journal of Open Source Software 4(34), 1190.
[DOI](https://doi.org/10.21105/joss.01190).

Bougeard, S. and Dray, S. (2018). Supervised Multiblock Analysis in R with the ade4 Package.
Journal of Statistical Software 86(1), 1–17. [DOI](https://doi.org/10.18637/jss.v086.i01).

**Provenance:** Current implementation: [cpp/src/core/mb_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp).

### [`mb_pls_standardized_simpls`](mb_pls_standardized_simpls.md) — Multi-block PLS with standardized SIMPLS

Westerhuis, J. A., Kourti, T. & MacGregor, J. F. (1998). *Analysis of multiblock and hierarchical PCA and PLS models*. Journal of Chemometrics 12(5), 301–321, https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S. The paper shows that multiblock PLS results can be computed from standard PLS on the concatenated blocks when the same variable scalings are applied; the block scaling and the SIMPLS solver (de Jong (1993), *SIMPLS: an alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, https://doi.org/10.1016/0169-7439(93)85002-X) are choices of this profile.

Reference implementations: R `multiblock::mbpls` 0.8.10, Liland (2025), *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*, R package version 0.8.10, https://CRAN.R-project.org/package=multiblock, which supports Smilde, Næs & Liland, *Multiblock Data Fusion in Statistics and Machine Learning*, Wiley, https://doi.org/10.1002/9781119600978; Python `mbpls` 1.0.3, Baum & Vermue (2019), *Multiblock PLS: Block dependent prediction modeling for Python*, Journal of Open Source Software 4(34), 1190, https://doi.org/10.21105/joss.01190; R `ade4::mbpls` 1.7.24, Bougeard & Dray (2018), *Supervised Multiblock Analysis in R with the ade4 Package*, Journal of Statistical Software 86(1), https://doi.org/10.18637/jss.v086.i01; R `MBAnalysis::MBPLS` 2.1.1, Mahieu, Tchandao Mangamana, Vigneau & Cariou (2025), *MBAnalysis: Multiblock Exploratory and Predictive Data Analysis*, R package version 2.1.1, https://CRAN.R-project.org/package=MBAnalysis.

**Provenance:** https://doi.org/10.1002/(SICI)1099-128X(199809/10)12:5%3C301::AID-CEM515%3E3.0.CO;2-S; https://doi.org/10.1016/0169-7439(93)85002-X; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/mb_pls.cpp

### [`mir_pls`](mir_pls.md) — MIR-PLS inverse-regression variant

Implementation-specific inverse-regression construction; no canonical paper is claimed.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`missing_aware_nipals`](missing_aware_nipals.md) — Missing-aware NIPALS

Rohart, F., Gautier, B., Singh, A. and Lê Cao, K.-A. (2017). mixOmics: An R package for
'omics feature selection and multiple data integration. PLOS Computational Biology 13(11),
e1005752. [DOI](https://doi.org/10.1371/journal.pcbi.1005752).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`model_selection_fanova`](model_selection_fanova.md) — Forest functional ANOVA under a declared uniform product measure

Hutter, Hoos and Leyton-Brown (2014), An Efficient Approach for Assessing Hyperparameter Importance, ICML, PMLR 32(1), 754-762, https://proceedings.mlr.press/v32/hutter14.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/component_analysis/fanova.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_fanova.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/fanova.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_fanova.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/rfr/README.md; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/FANOVA.md

### [`model_selection_mixed_effects`](model_selection_mixed_effects.md) — Gaussian ML/REML with explicit fixed designs and random-intercept factors

Bates, D., Maechler, M., Bolker, B., Walker, S. (2015). Fitting Linear Mixed-Effects Models
Using lme4. Journal of Statistical Software 67(1), 1-48.
[DOI](https://doi.org/10.18637/jss.v067.i01).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/src/lib.rs; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/backends/mixeff/Cargo.lock; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/mixed_effects.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_mixed_effects.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/mixed_effects_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_mixed_effects_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/MIXED_EFFECTS.md

### [`model_selection_normalize_loss`](model_selection_normalize_loss.md) — Dimensionless loss against an explicit matched baseline

The relative-baseline scale is defined by the native protocol at https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/component_analysis.h; this arithmetic utility does not claim a new statistical estimator.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_component_analysis.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/component_analysis.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_component_analysis.py

### [`model_selection_ranking`](model_selection_ranking.md) — Comparable-block rankings with explicit connectivity and approximation

Weng and Lin (2011), A Bayesian Approximation Method for Online Ranking, Journal of Machine Learning Research 12, 267-300: https://www.jmlr.org/papers/v12/weng11a.html. The two-player Gaussian moment update follows Microsoft's TrueSkill1 description: https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/. Friedman's available complete-block approximation is independently documented at https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ranking/ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ranking.py; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/fixtures/ranking_reference_v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/ranking_contract.v1.json; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/generate_ranking_fixtures.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_ranking.mjs

### [`model_selection_relative_gain`](model_selection_relative_gain.md) — Paired positive-loss relative gains and supplied-variance random effects

DerSimonian and Laird (1986), Meta-analysis in clinical trials, Controlled Clinical Trials 7, 177-188, https://doi.org/10.1016/0197-2456(86)90046-2. The inverse-variance random-effects assumptions and heterogeneity quantities are described in the Cochrane Handbook, Chapter 10: https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ranking/ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/ranking.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ranking.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_ranking.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_ranking.mjs; https://github.com/GBeurier/nirs4all-methods/blob/main/docs/RANKING.md

### [`models_classification_opls_da`](models_classification_opls_da.md) — Orthogonal partial least squares discriminant analysis

Bylesjö et al. (2006). OPLS discriminant analysis. [DOI](https://doi.org/10.1002/cem.1006).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_classification_pls_da`](models_classification_pls_da.md) — Partial least squares discriminant analysis

Barker, M. and Rayens, W. (2003). Partial least squares for discrimination. [DOI](https://doi.org/10.1002/cem.785).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/classifier_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_ensembles_componentwise_boosting`](models_ensembles_componentwise_boosting.md) — Componentwise L2 boosting

Bühlmann, P. & Yu, B. (2003). Boosting with the L2 loss: regression and classification.
Journal of the American Statistical Association 98(462), 324–339.
[DOI](https://doi.org/10.1198/016214503000125).

Hothorn, T., Bühlmann, P., Kneib, T., Schmid, M. & Hofner, B. (2010).
Model-based Boosting 2.0. Journal of Machine Learning Research 11(71), 2109–2113.
[Journal article](https://jmlr.org/papers/v11/hothorn10a.html).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/componentwise_boosting.cpp

### [`models_ensembles_moment_stack`](models_ensembles_moment_stack.md) — Moment-stack ensemble

Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1).

Breiman, L. (1996). [Stacked regressions](https://doi.org/10.1007/BF00117832).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/ensemble.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/moment_facade.py

### [`models_genomic_gblup`](models_genomic_gblup.md) — Genomic best linear unbiased prediction

VanRaden (2008). Efficient methods to compute genomic predictions. DOI [10.3168/jds.2007-0980](https://doi.org/10.3168/jds.2007-0980). Vitezica, Varona and Legarra (2013). On the additive and dominant variance and covariance of individuals within the genomic selection scope. [DOI](https://doi.org/10.1534/genetics.113.155176). Jiang and Reif (2015). Modeling epistasis in genomic selection. [DOI](https://doi.org/10.1534/genetics.115.177907).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prediction.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

### [`models_genomic_hybrid_gblup`](models_genomic_hybrid_gblup.md) — Hybrid genomic BLUP

Technow et al. (2014). Genome properties and prospects of genomic prediction of hybrid performance in a breeding program of maize. [DOI](https://doi.org/10.1534/genetics.114.165860). Griffing (1956). Concept of general and specific combining ability in relation to diallel crossing systems. [DOI](https://doi.org/10.1071/BI9560463). Cockerham and Weir (1977). Quadratic analyses of reciprocal crosses. [DOI](https://doi.org/10.2307/2529312).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/crosses.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

### [`models_genomic_rkhs`](models_genomic_rkhs.md) — Gaussian reproducing kernel Hilbert space regression

Gianola and van Kaam (2008). Reproducing kernel Hilbert spaces regression methods for genomic assisted prediction of quantitative traits. DOI [10.1534/genetics.107.084285](https://doi.org/10.1534/genetics.107.084285).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prediction.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

### [`models_genomic_two_stage`](models_genomic_two_stage.md) — Two-stage genomic prediction

Piepho et al. (2012). A stage-wise approach for the analysis of multi-environment trials. [DOI](https://doi.org/10.1002/bimj.201100219).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/stages.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

### [`models_local_local_ridge`](models_local_local_ridge.md) — Local Ridge with kernel neighborhoods

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. [arXiv:2605.13587](https://arxiv.org/abs/2605.13587). See Supplement S7, Tables S11–S14.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_superblock.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_mixed_mixed_model`](models_mixed_mixed_model.md) — Gaussian linear mixed model

Bates et al. (2015). Fitting Linear Mixed-Effects Models Using lme4. [DOI](https://doi.org/10.18637/jss.v067.i01). Covarrubias-Pazaran (2016). Genome-Assisted Prediction of Quantitative Traits Using the R Package sommer. [DOI](https://doi.org/10.1371/journal.pone.0156744).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/mixed_adapter.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/mixed_roles.R

### [`models_neural_multibranch_regressor`](models_neural_multibranch_regressor.md) — Jointly trained multibranch neural regressor for intermediate fusion

Implementation-specific compact architecture; no single canonical paper is asserted. Its components follow standard references: LeCun, Bottou, Bengio & Haffner (1998), *Gradient-based learning applied to document recognition*, Proceedings of the IEEE 86, 2278-2324, https://doi.org/10.1109/5.726791 (convolution and backpropagation); Kingma & Ba (2015), *Adam: a method for stochastic optimization*, https://arxiv.org/abs/1412.6980; Loshchilov & Hutter (2019), *Decoupled weight decay regularization*, https://arxiv.org/abs/1711.05101. No deep-learning framework parity is claimed.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/neural/multibranch_network.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/neural_adapters.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/models.neural.multibranch_regressor.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_multibranch_regressor.cpp

### [`models_pls_dynamic_pls`](models_pls_dynamic_pls.md) — Dynamic-inner partial least squares

Dong and Qin (2015). Dynamic-Inner Partial Least Squares for Dynamic Data Modeling. [Table 1](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0234.pdf).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_pls_kernel_rosipal_trejo`](models_pls_kernel_rosipal_trejo.md) — Rosipal–Trejo kernel PLS

Rosipal, R. and Trejo, L. J. (2001). Kernel Partial Least Squares Regression in Reproducing
Kernel Hilbert Space. Journal of Machine Learning Research 2, 97–123.
[Publication](https://www.jmlr.org/papers/v2/rosipal01a.html).

**Provenance:** https://www.jmlr.org/papers/v2/rosipal01a.html; https://search.r-project.org/CRAN/refmans/rchemo/html/kplsr.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp

### [`models_pls_kopls`](models_pls_kopls.md) — Kernel orthogonal projections to latent structures

Rantalainen et al. (2007). Kernel-based orthogonal projections to latent structures. [DOI](https://doi.org/10.1002/cem.1071).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/kernel_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_pls_pls_canonical`](models_pls_pls_canonical.md) — Canonical partial least squares (mode A)

Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. [DOI](https://doi.org/10.1214/19-SS125). See the two-block methods in section 2.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp and the [scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L660).

### [`models_pls_pls_regression`](models_pls_pls_regression.md) — PLS regression with a selectable solver

Wold, Sjöström & Eriksson (2001), *PLS-regression: a basic tool of chemometrics*, Chemometrics and Intelligent Laboratory Systems 58(2), 109–130, https://doi.org/10.1016/S0169-7439(01)00155-1 (the PLS regression model); Geladi & Kowalski (1986), *Partial least-squares regression: a tutorial*, Analytica Chimica Acta 185, 1–17, https://doi.org/10.1016/0003-2670(86)80028-9 (the NIPALS algorithm); de Jong (1993), *SIMPLS: an alternative approach to partial least squares regression*, Chemometrics and Intelligent Laboratory Systems 18(3), 251–263, https://doi.org/10.1016/0169-7439(93)85002-X; Lindgren, Geladi & Wold (1993), *The kernel algorithm for PLS*, Journal of Chemometrics 7(1), 45–59, https://doi.org/10.1002/cem.1180070104 and Rännar, Lindgren, Geladi & Wold (1994), *A PLS kernel algorithm for data sets with many variables and fewer objects. Part 1: Theory and algorithm*, Journal of Chemometrics 8(2), 111–125, https://doi.org/10.1002/cem.1180080204 (the kernel solvers). The `svd`, `power` and `randomized_svd` solvers are n4m variants of NIPALS and cite no separate paper.

Reference implementations: R `pls::plsr`, Mevik & Wehrens (2007), *The pls Package: Principal Component and Partial Least Squares Regression in R*, Journal of Statistical Software 18(2), https://doi.org/10.18637/jss.v018.i02, and Liland, Mevik & Wehrens (2024), *pls: Partial Least Squares and Principal Component Regression*, R package version 2.8-5, https://CRAN.R-project.org/package=pls; R `mixOmics::pls` 6.26.0, Rohart, Gautier, Singh & Lê Cao (2017), *mixOmics: An R package for 'omics feature selection and multiple data integration*, PLOS Computational Biology 13(11), e1005752, https://doi.org/10.1371/journal.pcbi.1005752; Python `ikpls` 6.3.0, Engstrøm, Dreier, Jespersen & Pedersen (2024), *IKPLS: Improved Kernel Partial Least Squares and Fast Cross-Validation Algorithms for Python with CPU and GPU Implementations Using NumPy and JAX*, Journal of Open Source Software 9(99), 6533, https://doi.org/10.21105/joss.06533; scikit-learn 1.9.1 `PLSRegression`, Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, https://jmlr.org/papers/v12/pedregosa11a.html.

**Provenance:** https://doi.org/10.1016/S0169-7439(01)00155-1; https://doi.org/10.1016/0003-2670(86)80028-9; https://doi.org/10.1016/0169-7439(93)85002-X; https://doi.org/10.1002/cem.1180070104; https://doi.org/10.1002/cem.1180080204; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp

### [`models_pls_pls_svd`](models_pls_pls_svd.md) — Partial least squares by singular value decomposition (PLS-SVD)

Lafaye de Micheaux, Liquet and Sutton (2019). PLS for Big Data. [DOI](https://doi.org/10.1214/19-SS125). Section 2 describes PLS-SVD.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp and the [scikit-learn reference](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cross_decomposition/_pls.py#L903).

### [`models_regularized_ridge`](models_regularized_ridge.md) — Ridge regression

Hoerl, A. E. & Kennard, R. W. (1970). *Ridge Regression: Biased Estimation for Nonorthogonal Problems*. Technometrics 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/ridge.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/estimators/regression/regularized.py

### [`models_specialized_exponential_pls`](models_specialized_exponential_pls.md) — Recursive exponentially weighted partial least squares

Dayal and MacGregor (1997). Recursive exponentially weighted PLS and its applications to adaptive control and prediction. [DOI](https://doi.org/10.1016/S0959-1524(97)80001-7).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`models_specialized_koopman_pls`](models_specialized_koopman_pls.md) — PLS regression with extended dynamic mode decomposition of its scores

PLS regression: Wold, S., Sjöström, M. and Eriksson, L. (2001). PLS-regression: a basic tool of
chemometrics. Chemometrics and Intelligent Laboratory Systems 58, 109–130.
[DOI](https://doi.org/10.1016/S0169-7439(01)00155-1).

Dynamics: Williams, M. O., Kevrekidis, I. G. and Rowley, C. W. (2015). A data-driven approximation of the
Koopman operator: extending dynamic mode decomposition. Journal of Nonlinear Science 25, 1307–1346.
[DOI](https://doi.org/10.1007/s00332-015-9258-5).

Random features: Rahimi, A. and Recht, B. (2007). Random features for large-scale kernel machines. Advances
in Neural Information Processing Systems 20.
[Publication](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/koopman_pls.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/koopman_pls_reference.py

### [`n_pls`](n_pls.md) — N-way PLS (trilinear PLS, Bro 1996)

Bro, R. (1996). Multiway calibration. Multilinear PLS. Journal of Chemometrics 10(1), 47-61.
[DOI](https://doi.org/10.1002/(SICI)1099-128X(199601)10:1%3C47::AID-CEM400%3E3.0.CO;2-C).

Andersson, C. A. & Bro, R. (2000). The N-way Toolbox for MATLAB. Chemometrics and Intelligent
Laboratory Systems 52(1), 1-4. [DOI](https://doi.org/10.1016/S0169-7439(00)00071-X).

Kossaifi, J., Panagakis, Y., Anandkumar, A. & Pantic, M. (2019). TensorLy: tensor learning in
Python. Journal of Machine Learning Research 20(26), 1-6.
[Publication](https://jmlr.org/papers/v20/18-277.html).

**Provenance:** Current implementation: [cpp/src/core/tensor_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/tensor_pls.cpp).

### [`o2pls`](o2pls.md) — O2-PLS (two-way orthogonal)

Trygg, J. & Wold, S. (2003). *O2-PLS, a two-block (X–Y) latent variable regression (LVR) method with an integral OSC filter*. Journal of Chemometrics 17(1), 53–64. DOI [10.1002/cem.775](https://doi.org/10.1002/cem.775). Implemented formulation and reference package: Bouhaddani, S. el, Uh, H.-W., Jongbloed, G., Hayward, C., Klarić, L., Kiełbasa, S. M. & Houwing-Duistermaat, J. (2018). *Integrating omics datasets with the OmicsPLS package*. BMC Bioinformatics 19, 371. DOI [10.1186/s12859-018-2371-3](https://doi.org/10.1186/s12859-018-2371-3). Both records were checked against the Crossref entry of their DOI.

**Provenance:** Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

### [`on_pls`](on_pls.md) — OnPLS (Orthogonal N-block PLS)

Löfstedt, T. & Trygg, J. (2011). *OnPLS — a novel multiblock method for the modelling of predictive and orthogonal variation*. Journal of Chemometrics 25(8), 441–455. [https://doi.org/10.1002/cem.1388](https://doi.org/10.1002/cem.1388).

**Provenance:** Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

### [`one_se_rule`](one_se_rule.md) — One-SE rule for component selection

Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., Springer, §7.10. Verified primary link: [https://doi.org/10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7).

**Provenance:** Current implementation: [cpp/src/core/model_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model_selection.cpp).

### [`opls`](opls.md) — Orthogonal PLS (OPLS)

Trygg, J. & Wold, S. (2002). *Orthogonal projections to latent structures (O-PLS)*. Journal of Chemometrics 16(3), 119--128. DOI [10.1002/cem.695](https://doi.org/10.1002/cem.695).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`pcr`](pcr.md) — Principal Components Regression

Massy, W. F. (1965). *Principal Components Regression in Exploratory Statistical Research*. Journal of the American Statistical Association 60(309), 234–256. DOI [10.1080/01621459.1965.10480787](https://doi.org/10.1080/01621459.1965.10480787). Reference package: Mevik, B.-H. & Wehrens, R. (2007). *The pls Package: Principal Component and Partial Least Squares Regression in R*. Journal of Statistical Software 18(2). DOI [10.18637/jss.v018.i02](https://doi.org/10.18637/jss.v018.i02). Both records were checked against the Crossref entry of their DOI.

**Provenance:** Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

### [`pds`](pds.md) — Piecewise Direct Standardisation

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991). Multivariate instrument standardization. Analytical Chemistry 63(23), 2750–2756. https://doi.org/10.1021/ac00023a016

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`pls`](pls.md) — PLS regression (SIMPLS)

de Jong, S. (1993). *SIMPLS: an alternative approach to partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 18(3), 251--263. DOI [10.1016/0169-7439(93)85002-X](https://doi.org/10.1016/0169-7439(93)85002-X).

**Provenance:** Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

### [`pls_cox`](pls_cox.md) — Deviance-residual PLS-Cox regression

Bastien, P. (2008). *Deviance residuals based PLS regression for censored data in high dimensional setting*. Chemometrics and Intelligent Laboratory Systems 91(1), 78--86. DOI [10.1016/j.chemolab.2007.09.009](https://doi.org/10.1016/j.chemolab.2007.09.009).

Reference package: Bastien, P., Bertrand, F., Meyer, N. & Maumy-Bertrand, M. (2015). *Deviance residuals-based sparse PLS and sparse kernel PLS regression for censored data*. Bioinformatics 31(3), 397--404. DOI [10.1093/bioinformatics/btu660](https://doi.org/10.1093/bioinformatics/btu660). The documentation of `plsRcox::coxplsDR` cites it for the deviance-residual method. R package `plsRcox` 1.8.2: Bertrand, F. & Maumy-Bertrand, M. (2026). *Partial Least Squares Regression for Cox Models and Related Techniques*. DOI [10.32614/CRAN.package.plsRcox](https://doi.org/10.32614/CRAN.package.plsRcox).

Cox model and Breslow ties: Cox, D. R. (1972). *Regression models and life-tables*. Journal of the Royal Statistical Society: Series B 34(2), 187--202. DOI [10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x). Breslow, N. (1974). *Covariance analysis of censored survival data*. Biometrics 30(1), 89--99. DOI [10.2307/2529620](https://doi.org/10.2307/2529620). The article records were checked against Crossref (the abstract of Bastien 2008 could not be retrieved); the package citation is the output of R `citation("plsRcox")`.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`pls_diagnostic_dmodx`](pls_diagnostic_dmodx.md) — DModX (distance to the model in X)

Eriksson, L., Byrne, T., Johansson, E., Trygg, J. & Vikström, C. (2013). *Multi- and Megavariate Data Analysis. Basic Principles and Applications*, 3rd ed., Umetrics Academy, §4.7. Verified primary catalogue: [https://search.worldcat.org/title/891362497](https://search.worldcat.org/title/891362497).

**Provenance:** Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).

### [`pls_diagnostic_q`](pls_diagnostic_q.md) — Q residual (squared prediction error)

Jackson, J. E. & Mudholkar, G. S. (1979). *Control procedures for residuals associated with principal component analysis*. Technometrics 21(3), 341–349. Verified primary link: [https://doi.org/10.1080/00401706.1979.10489779](https://doi.org/10.1080/00401706.1979.10489779).

**Provenance:** Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).

### [`pls_diagnostic_t2`](pls_diagnostic_t2.md) — Hotelling T² score

Hotelling, H. (1931). *The generalization of Student's ratio*. Annals of Mathematical Statistics 2(3), 360--378. DOI [10.1214/aoms/1177732979](https://doi.org/10.1214/aoms/1177732979).

**Provenance:** Current implementation: [cpp/src/core/pls_diagnostics.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_diagnostics.cpp).

### [`pls_glm`](pls_glm.md) — PLS generalized linear regression

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17--46. DOI [10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`pls_lda`](pls_lda.md) — PLS-LDA

Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. Journal of Chemometrics 17(3), 166--173. DOI [10.1002/cem.785](https://doi.org/10.1002/cem.785).

**Provenance:** Current implementation: [cpp/src/core/pls_lda.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_lda.cpp).

### [`pls_logistic`](pls_logistic.md) — PLS-logistic regression

Bastien, P., Esposito Vinzi, V. & Tenenhaus, M. (2005). *PLS generalised linear regression*. Computational Statistics & Data Analysis 48(1), 17–46. [https://doi.org/10.1016/j.csda.2004.02.005](https://doi.org/10.1016/j.csda.2004.02.005).

**Provenance:** Current implementation: [cpp/src/core/pls_logistic.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_logistic.cpp).

### [`pls_monitoring`](pls_monitoring.md) — PLS monitoring with Hotelling T² and Q limits

Kourti, T. & MacGregor, J. F. (1996). Multivariate SPC methods for process and product
monitoring. Journal of Quality Technology 28(4), 409-428.
[DOI](https://doi.org/10.1080/00224065.1996.11979699).

Kucheryavskiy, S. (2020). mdatools - R package for chemometrics. Chemometrics and Intelligent
Laboratory Systems 198, 103937. [DOI](https://doi.org/10.1016/j.chemolab.2020.103937).

**Provenance:** Current implementation: [cpp/src/core/pls_monitoring.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pls_monitoring.cpp).

### [`pls_qda`](pls_qda.md) — PLS-QDA

Pérez-Enciso, M. & Tenenhaus, M. (2003). *Prediction of clinical outcome with microarray data: a partial least squares discriminant analysis (PLS-DA) approach*. Human Genetics 112, 581--592. DOI [10.1007/s00439-003-0921-9](https://doi.org/10.1007/s00439-003-0921-9). Background on PLS-DA.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`pop_pls`](pop_pls.md) — POP-PLS (per-component operator selection)

Beurier, G., Reiter, R., Noûs, C., Rouan, L. & Cornet, D. (2026). *Reframing preprocessing selection as model-internal calibration in near-infrared spectroscopy: a large-scale benchmark of operator-adaptive PLS and Ridge models*. arXiv:2605.13587. https://arxiv.org/abs/2605.13587.

**Provenance:** Current implementation: [cpp/src/core/aom_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/aom_selection.cpp).

### [`pp_airpls`](pp_airpls.md) — Adaptive iteratively reweighted penalized least squares (airPLS)

Zhang, Z.-M., Chen, S. & Liang, Y.-Z. (2010), *Baseline correction using adaptive iteratively reweighted penalized least squares*, Analyst 135(5), 1138–1146, https://doi.org/10.1039/B922045C.

**Provenance:** https://doi.org/10.1039/B922045C; https://github.com/zmzhang/airPLS; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/airpls.c

### [`pp_area`](pp_area.md) — Area normalization

No single canonical paper: total-area normalization is a direct normalization rule. The exact sum, absolute-sum, and trapezoidal definitions are specified by the implementation source.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/area_normalization.c

### [`pp_arpls`](pp_arpls.md) — Asymmetrically reweighted penalized least squares (arPLS)

Baek, Park, Ahn & Choo (2015), *Baseline correction using asymmetrically reweighted penalized least squares smoothing*, The Analyst 140(1), 250–257, https://doi.org/10.1039/C4AN01061B.

**Provenance:** https://doi.org/10.1039/C4AN01061B; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/arpls.c

### [`pp_asls`](pp_asls.md) — Asymmetric least-squares baseline correction (AsLS)

Eilers & Boelens (2005), *Baseline correction with asymmetric least squares smoothing*, technical report, Leiden University Medical Centre (no DOI). It builds on the Whittaker smoother of Eilers (2003), *A Perfect Smoother*, Analytical Chemistry 75(14), 3631–3636, https://doi.org/10.1021/ac034173t.

**Provenance:** https://doi.org/10.1021/ac034173t; https://pypi.org/project/pybaselines/; https://CRAN.R-project.org/package=baseline; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/asls.c

### [`pp_baseline`](pp_baseline.md) — Training-set column mean centering

No single canonical paper: this is the standard centering operation used by PCA, PLS, and linear models. The implementation source is the normative definition.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/baseline.c

### [`pp_beads`](pp_beads.md) — Baseline estimation and denoising with sparsity (BEADS)

Ning, X., Selesnick, I. W. and Duval, L. (2014). Chromatogram baseline estimation and
denoising using sparsity (BEADS). Chemometrics and Intelligent Laboratory Systems 139,
156–167. [DOI](https://doi.org/10.1016/j.chemolab.2014.09.014).

**Provenance:** https://doi.org/10.1016/j.chemolab.2014.09.014; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/beads.c

### [`pp_correlation_weighted_snv`](pp_correlation_weighted_snv.md) — Correlation-weighted SNV

This is an original Methods weighting variant. The use of data-derived weights is motivated by Rabatel, G., Marini, F., Walczak, B. and Roger, J.-M. (2020). *VSN: Variable sorting for normalization*. Journal of Chemometrics 34(2), e3164. [DOI](https://doi.org/10.1002/cem.3164).

**Provenance:** https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_cow_align`](pp_cow_align.md) — Correlation optimized warping (COW)

Nielsen, N.-P. V., Carstensen, J. M. & Smedsgaard, J. (1998), *Aligning of single and multiple wavelength chromatographic profiles for chemometric data analysis using correlation optimised warping*, Journal of Chromatography A 805(1–2), 17–35, https://doi.org/10.1016/S0021-9673(98)00021-1. Tomasi, G., van den Berg, F. & Andersson, C. (2004), *Correlation optimized warping and dynamic time warping as preprocessing methods for chromatographic data*, Journal of Chemometrics 18(5), 231–241, https://doi.org/10.1002/cem.859, describe the authors' MATLAB implementation (cow.m) that this method follows.

**Provenance:** https://doi.org/10.1016/S0021-9673(98)00021-1; https://doi.org/10.1002/cem.859; https://sid.erda.dk/share_redirect/B83t79Rsim/WarpingTB.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_crop`](pp_crop.md) — Wavelength-column cropping

No canonical paper: cropping is an indexing operation, defined here by Python's half-open slice convention `[start, end)`.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/crop.c

### [`pp_derivate`](pp_derivate.md) — Order-$d$ finite-difference derivative

No unique canonical paper: this is repeated forward finite differencing. For the spectroscopic rationale see Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal*.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/derivate.c

### [`pp_detrend`](pp_detrend.md) — Polynomial spectral detrending

Barnes, Dhanoa & Lister (1989), *Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra*, Applied Spectroscopy 43(5), 772–777, https://doi.org/10.1366/0003702894202201.

**Provenance:** https://doi.org/10.1366/0003702894202201; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/detrend.c

### [`pp_direct_standardization`](pp_direct_standardization.md) — Direct standardization (DS)

Wang, Y., Veltkamp, D. J. & Kowalski, B. R. (1991), *Multivariate instrument standardization*, Analytical Chemistry 63(23), 2750–2756, https://doi.org/10.1021/ac00023a016.

**Provenance:** https://doi.org/10.1021/ac00023a016;https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_dtw_align`](pp_dtw_align.md) — Dynamic time warping spectral alignment

Sakoe & Chiba (1978), *Dynamic programming algorithm optimization for spoken word recognition*, IEEE Transactions on Acoustics, Speech, and Signal Processing 26(1), 43–49, https://doi.org/10.1109/TASSP.1978.1163055.

**Provenance:** https://doi.org/10.1109/TASSP.1978.1163055; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_emsc`](pp_emsc.md) — Extended multiplicative scatter correction (EMSC)

Martens, H. & Stark, E. (1991), *Extended multiplicative signal correction and spectral interference subtraction: new preprocessing methods for near infrared spectroscopy*, Journal of Pharmaceutical and Biomedical Analysis 9(8), 625–635, https://doi.org/10.1016/0731-7085(91)80188-F.

**Provenance:** https://doi.org/10.1016/0731-7085(91)80188-F; https://CRAN.R-project.org/package=EMSC; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/emsc.c

### [`pp_epo`](pp_epo.md) — External parameter orthogonalization (EPO)

For background on temperature correction, see Roger, Chauchard & Bellon-Maurel (2003), *EPO–PLS external parameter orthogonalisation of PLS application to temperature-independent measurement of sugar content of intact fruits*, Chemometrics and Intelligent Laboratory Systems 66(2), 191–204, https://doi.org/10.1016/S0169-7439(03)00051-0.

**Provenance:** https://doi.org/10.1016/S0169-7439(03)00051-0; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/epo.c

### [`pp_fck_static`](pp_fck_static.md) — Static fractional convolutional-kernel bank

The Gaussian bank is defined by the formula below. For fractional differentiation see Lubich, C. (1986). Discretized fractional calculus. SIAM Journal on Mathematical Analysis 17(3), 704-719. [DOI](https://doi.org/10.1137/0517050). On NIR spectra: Schmitt, J. M. (1998). Fractional derivative analysis of diffuse reflectance spectra. Applied Spectroscopy 52(6), 840-846. [DOI](https://doi.org/10.1366/0003702981944580).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/specialized/fck_static.c; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/common/fck_kernel.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_grunwald_letnikov.py

### [`pp_first_derivative`](pp_first_derivative.md) — Shape-preserving first numerical derivative

No unique paper defines `numpy.gradient`; the spectroscopic use of derivatives is discussed by Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal*.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/first_derivative.c; https://numpy.org/doc/stable/reference/generated/numpy.gradient.html

### [`pp_flex_pca`](pp_flex_pca.md) — Flexible principal component analysis

Pearson (1901), *On Lines and Planes of Closest Fit to Systems of Points in Space*, Philosophical Magazine 2, 559–572, https://doi.org/10.1080/14786440109462720.

**Provenance:** https://doi.org/10.1080/14786440109462720; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_pca.c

### [`pp_flex_svd`](pp_flex_svd.md) — Flexible truncated singular-value decomposition

Eckart & Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1, 211–218, https://doi.org/10.1007/BF02288367.

**Provenance:** https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/feature_selection/flexible_svd.c

### [`pp_frac_to_pct`](pp_frac_to_pct.md) — Fraction-to-percent signal conversion

No canonical paper: percent is exactly the conventional unit conversion $x_{\%}=100x$.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/fraction_to_percent.c

### [`pp_from_absorbance`](pp_from_absorbance.md) — Absorbance-to-reflectance/transmittance conversion

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162, 78–88, https://doi.org/10.1002/andp.18521620505.

**Provenance:** https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/from_absorbance.c

### [`pp_gaussian`](pp_gaussian.md) — Gaussian smoothing and derivative filtering

No single canonical spectroscopic paper: this is discrete Gaussian convolution. The public reference behaviour is SciPy `gaussian_filter1d`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html.

**Provenance:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/smoothing/gaussian.c

### [`pp_haar`](pp_haar.md) — Single-level Haar discrete wavelet transform

Haar (1910), *Zur Theorie der orthogonalen Funktionensysteme*, Mathematische Annalen 69, 331–371, https://doi.org/10.1007/BF01456326.

**Provenance:** https://doi.org/10.1007/BF01456326; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/haar.c

### [`pp_iasls`](pp_iasls.md) — Improved asymmetric least-squares baseline correction (IAsLS)

He, Zhang, Liu, Huang, He, Xie, Wu & Du (2014), *Baseline correction for Raman spectra using an improved asymmetric least squares method*, Analytical Methods 6(12), 4402–4407, https://doi.org/10.1039/C4AY00068D.

**Provenance:** https://doi.org/10.1039/C4AY00068D; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/iasls.c

### [`pp_icoshift_align`](pp_icoshift_align.md) — Interval correlation optimized shifting (icoshift)

Savorani, F., Tomasi, G. & Engelsen, S. B. (2010). icoshift: A versatile tool for the rapid
alignment of 1D NMR spectra. Journal of Magnetic Resonance 202(2), 190-202.
[DOI](https://doi.org/10.1016/j.jmr.2009.11.012).

**Provenance:** https://doi.org/10.1016/j.jmr.2009.11.012; https://sid.erda.dk/share_redirect/ahniduE2Fz/icoshift%203.0.zip; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_imodpoly`](pp_imodpoly.md) — Improved modified-polynomial baseline correction (IModPoly)

Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003. It improves the modified polynomial fit (see ModPoly: Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518; Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009).

**Provenance:** https://doi.org/10.1366/000370207782597003; https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/imodpoly.c

### [`pp_kbins_disc`](pp_kbins_disc.md) — Per-feature integer k-bin discretization

For uniform, quantile and one-dimensional k-means binning, see [KBinsDiscretizer in scikit-learn 1.9.1](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html).

**Provenance:** https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/kbins_discretizer.c

### [`pp_kubelka_munk`](pp_kubelka_munk.md) — Kubelka–Munk remission transform

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf.

**Provenance:** https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/kubelka_munk.c

### [`pp_local_centering`](pp_local_centering.md) — Source-to-target local centering

No unique canonical paper: this is a mean-shift domain-adaptation rule, fully specified by the implementation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_localized_msc`](pp_localized_msc.md) — Localized moving-window multiplicative scatter correction

No single paper canonically defines this implementation. It is a moving-window extension of Geladi, MacDougall & Martens (1985), https://doi.org/10.1366/0003702854248656.

**Provenance:** https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_log`](pp_log.md) — Element-wise logarithmic transform

No canonical paper: this is the mathematical logarithm with an implementation-defined offset policy.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/log_transform.c

### [`pp_lsnv`](pp_lsnv.md) — Local standard normal variate (LSNV)

No single canonical paper defines this sliding-window variant. It locally applies the SNV concept of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201.

**Provenance:** https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/local_snv.c

### [`pp_modpoly`](pp_modpoly.md) — Modified-polynomial baseline correction (ModPoly)

Lieber & Mahadevan-Jansen (2003), *Automated Method for Subtraction of Fluorescence from Biological Raman Spectra*, Applied Spectroscopy 57(11), 1363–1367, https://doi.org/10.1366/000370203322554518 (the default, `reference_spectrum = "original"`) and Gan, Ruan & Mo (2006), *Baseline correction by improved iterative polynomial fitting with automatic threshold*, Chemometrics and Intelligent Laboratory Systems 82(1–2), 59–65, https://doi.org/10.1016/j.chemolab.2005.08.009 (`reference_spectrum = "previous"`). The improved variant of Zhao, Lui, McLean & Zeng (2007), *Automated Autofluorescence Background Subtraction Algorithm for Biomedical Raman Spectroscopy*, Applied Spectroscopy 61(11), 1225–1232, https://doi.org/10.1366/000370207782597003 is IModPoly.

**Provenance:** https://doi.org/10.1366/000370203322554518; https://doi.org/10.1016/j.chemolab.2005.08.009; https://CRAN.R-project.org/package=baseline; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/modpoly.c

### [`pp_msc`](pp_msc.md) — Multiplicative scatter correction (MSC)

Geladi, MacDougall & Martens (1985), *Linearization and Scatter-Correction for Near-Infrared Reflectance Spectra of Meat*, Applied Spectroscopy 39(3), 491–500, https://doi.org/10.1366/0003702854248656.

**Provenance:** https://doi.org/10.1366/0003702854248656; https://CRAN.R-project.org/package=prospectr; https://CRAN.R-project.org/package=pls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/msc.c

### [`pp_normalize`](pp_normalize.md) — Column-wise normalization

No canonical paper: the default is column L2 normalization; a non-default feature range selects column-wise min–max scaling. The source defines this mode switch.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/normalize.c

### [`pp_norris_williams`](pp_norris_williams.md) — Norris–Williams segment-gap derivative

Norris & Williams (1984), *Optimization of mathematical treatments of raw near-infrared signal in the measurement of protein in hard red spring wheat. I. Influence of particle size*, [Cereal Chemistry 61(2), 158–165](https://www.cerealsgrains.org/publications/cc/backissues/1984/Documents/chem61_158.pdf).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/norris_williams.c

### [`pp_osc`](pp_osc.md) — Orthogonal signal correction (O-PLS orthogonal filter)

Trygg & Wold (2002), *Orthogonal projections to latent structures (O-PLS)*, Journal of Chemometrics 16(3), 119–128, https://doi.org/10.1002/cem.695. The earlier orthogonal signal correction of Wold, Antti, Lindgren & Öhman (1998), *Orthogonal signal correction of near-infrared spectra*, Chemometrics and Intelligent Laboratory Systems 44(1–2), 175–185, https://doi.org/10.1016/S0169-7439(98)00109-9, is the historical method; it is not the algorithm implemented here.

**Provenance:** https://doi.org/10.1002/cem.695; https://doi.org/10.1016/S0169-7439(98)00109-9; https://github.com/BiRG/pyopls; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/orthogonalization/osc.c

### [`pp_pct_to_frac`](pp_pct_to_frac.md) — Percent-to-fraction signal conversion

No canonical paper: this is exactly the unit conversion $x=x_{\%}/100$.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/percent_to_fraction.c

### [`pp_piecewise_direct_standardization`](pp_piecewise_direct_standardization.md) — Piecewise direct standardization (PDS)

Wang, Veltkamp & Kowalski (1991). *Multivariate instrument standardization*. [DOI](https://doi.org/10.1021/ac00023a016).

Wang & Kowalski (1992). *Calibration Transfer and Measurement Stability of Near-Infrared Spectrometers*. [DOI](https://doi.org/10.1366/0003702924124808).

Bouveresse & Massart (1996) discuss improvements to the existing procedure, including the choice of transfer samples. [DOI](https://doi.org/10.1016/0169-7439(95)00074-7).

**Provenance:** https://doi.org/10.1021/ac00023a016; https://doi.org/10.1366/0003702924124808; https://doi.org/10.1016/0169-7439(95)00074-7; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_piecewise_msc`](pp_piecewise_msc.md) — Piecewise multiplicative scatter correction

No single paper canonically defines this fixed-window variant. It applies the MSC model of Geladi, MacDougall & Martens (1985), https://doi.org/10.1366/0003702854248656, independently by interval.

**Provenance:** https://doi.org/10.1366/0003702854248656; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_piecewise_snv`](pp_piecewise_snv.md) — Piecewise standard normal variate

No single paper canonically defines this interval variant. It applies the SNV normalization of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201, independently by interval.

**Provenance:** https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_range_disc`](pp_range_disc.md) — Fixed-edge range discretization

No canonical paper: this is scalar quantization against user-supplied ordered edges, equivalent in concept to `numpy.digitize`: https://numpy.org/doc/stable/reference/generated/numpy.digitize.html.

**Provenance:** https://numpy.org/doc/stable/reference/generated/numpy.digitize.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/range_discretizer.c

### [`pp_resample`](pp_resample.md) — Fixed-length normalized-axis resampling

No unique canonical paper: this is piecewise-linear interpolation on normalized sample positions, matching SciPy `interp1d(kind='linear')`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html.

**Provenance:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/resample_transformer.c

### [`pp_resampler`](pp_resampler.md) — Wavelength-grid resampler

For the interpolation rules see [SciPy 1.17.1 interp1d](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html).

**Provenance:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/resampler.c

### [`pp_rnv`](pp_rnv.md) — Robust normal variate (RNV)

The calculation here is a row-wise robust z-score based on the median and median absolute deviation. Its equivalence to the transform in Guo, Wu & Massart (1999) has not been verified. [Related paper](https://doi.org/10.1016/S0003-2670(98)00737-5).

**Provenance:** https://doi.org/10.1016/S0003-2670(98)00737-5; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/robust_snv.c

### [`pp_robust_direct_standardization`](pp_robust_direct_standardization.md) — Trimmed robust direct standardization

No single canonical paper defines this implementation. It robustifies direct standardization from Wang et al. (1991), https://doi.org/10.1021/ac00023a016, by iterative residual trimming.

**Provenance:** https://doi.org/10.1021/ac00023a016; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_rolling_ball`](pp_rolling_ball.md) — Rolling-ball morphological baseline correction

Kneen, M. A. and Annegarn, H. J. (1996). Algorithm for fitting XRF, SEM and PIXE X-ray
spectra backgrounds. Nuclear Instruments and Methods in Physics Research Section B 109-110,
209-213. [DOI](https://doi.org/10.1016/0168-583X(95)00908-6).

Liland, K. H., Almøy, T. and Mevik, B.-H. (2010). Optimal Choice of Baseline Correction for
Multivariate Calibration of Spectra. Applied Spectroscopy 64(9), 1007-1016.
[DOI](https://doi.org/10.1366/000370210792434350).

**Provenance:** https://doi.org/10.1016/0168-583X(95)00908-6; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/rolling_ball.c

### [`pp_saps`](pp_saps.md) — Score-augmented projection standardization (SAPS)

This instrument transfer method augments direct standardization with source principal component scores. No publication has been verified for this specific combination.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_savgol`](pp_savgol.md) — Savitzky–Golay smoothing and differentiation

Savitzky & Golay (1964), *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, Analytical Chemistry 36, 1627–1639, https://doi.org/10.1021/ac60214a047.

**Provenance:** https://doi.org/10.1021/ac60214a047; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/savitzky_golay.c

### [`pp_second_derivative`](pp_second_derivative.md) — Shape-preserving second numerical derivative

No unique paper defines two `numpy.gradient` passes; the spectroscopic derivative rationale follows Norris & Williams (1984), while the numerical reference is https://numpy.org/doc/stable/reference/generated/numpy.gradient.html.

**Provenance:** https://numpy.org/doc/stable/reference/generated/numpy.gradient.html; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/derivatives/second_derivative.c

### [`pp_simple_scale`](pp_simple_scale.md) — Column-wise min–max scaling to [0, 1]

No canonical paper: this is the affine min–max transform $(x_j-\min x_j)/(\max x_j-\min x_j)$.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/simple_scale.c

### [`pp_slope_bias`](pp_slope_bias.md) — Slope-and-bias prediction correction

No single canonical paper defines this two-parameter post-calibration operation. It is ordinary least-squares bias/slope correction, with source code as the exact specification.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_snip`](pp_snip.md) — Statistics-sensitive nonlinear iterative peak clipping (SNIP)

Ryan, Clayton, Griffin, Sie & Cousens (1988), *SNIP, a statistics-sensitive background treatment for the quantitative analysis of PIXE spectra in geoscience applications*, Nuclear Instruments and Methods in Physics Research B 34(3), 396–402, https://doi.org/10.1016/0168-583X(88)90063-8.

**Provenance:** https://doi.org/10.1016/0168-583X(88)90063-8; https://pypi.org/project/pybaselines/; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/baselines/snip.c

### [`pp_snv`](pp_snv.md) — Standard normal variate (SNV)

Barnes, R. J., Dhanoa, M. S. and Lister, S. J. (1989). Standard Normal Variate Transformation
and De-Trending of Near-Infrared Diffuse Reflectance Spectra. Applied Spectroscopy 43(5),
772-777. [DOI](https://doi.org/10.1366/0003702894202201).

**Provenance:** https://doi.org/10.1366/0003702894202201; https://CRAN.R-project.org/package=prospectr; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/snv.c

### [`pp_to_absorbance`](pp_to_absorbance.md) — Reflectance/transmittance-to-absorbance conversion

Beer (1852), *Bestimmung der Absorption des rothen Lichts in farbigen Flüssigkeiten*, Annalen der Physik 162(5), 78–88, https://doi.org/10.1002/andp.18521620505.

**Provenance:** https://doi.org/10.1002/andp.18521620505; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/to_absorbance.c

### [`pp_vsn`](pp_vsn.md) — Variable sorting for normalization (VSN)

Rabatel, G., Marini, F., Walczak, B. and Roger, J.-M. (2020). *VSN: Variable sorting for
normalization*. Journal of Chemometrics 34(2), e3164. [DOI](https://doi.org/10.1002/cem.3164).

Mishra, P., Roger, J.-M., Rutledge, D. N., Biancolillo, A., Marini, F., Nordon, A. and
Jouan-Rimbaud Bouveresse, D. (2020). *MBA-GUI: A chemometric graphical user interface for
multi-block data visualisation, regression, classification, variable selection and automated
pre-processing*. Chemometrics and Intelligent Laboratory Systems 205, 104139.
[DOI](https://doi.org/10.1016/j.chemolab.2020.104139).

**Provenance:** https://doi.org/10.1002/cem.3164; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scatter/vsn.cpp

### [`pp_wavelet`](pp_wavelet.md) — Single-level discrete wavelet coefficient transform

Mallat (1989), *A theory for multiresolution signal decomposition: the wavelet representation*, IEEE TPAMI 11, 674–693, https://doi.org/10.1109/34.192463.

**Provenance:** https://doi.org/10.1109/34.192463; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet.c; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/common/wavelet_kernels.c

### [`pp_wavelet_denoise`](pp_wavelet_denoise.md) — Multilevel wavelet VisuShrink denoising

Donoho & Johnstone (1994), *Ideal spatial adaptation by wavelet shrinkage*, Biometrika 81, 425–455, https://doi.org/10.1093/biomet/81.3.425.

**Provenance:** https://doi.org/10.1093/biomet/81.3.425; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_denoise.c

### [`pp_wavelet_features`](pp_wavelet_features.md) — Multilevel wavelet summary features

No single canonical paper defines this exact four-statistic descriptor. It uses the multiresolution analysis of Mallat (1989), https://doi.org/10.1109/34.192463, with implementation-specific summaries.

**Provenance:** https://doi.org/10.1109/34.192463; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_features.c

### [`pp_wavelet_pca`](pp_wavelet_pca.md) — PCA of multilevel wavelet coefficients

No unique paper defines this composite. It combines Mallat's DWT (https://doi.org/10.1109/34.192463) with Pearson PCA (https://doi.org/10.1080/14786440109462720).

**Provenance:** https://doi.org/10.1109/34.192463; https://doi.org/10.1080/14786440109462720; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_pca.c

### [`pp_wavelet_svd`](pp_wavelet_svd.md) — Truncated SVD of multilevel wavelet coefficients

No unique paper defines this composite. It combines Mallat's DWT (https://doi.org/10.1109/34.192463) with Eckart–Young low-rank approximation (https://doi.org/10.1007/BF02288367).

**Provenance:** https://doi.org/10.1109/34.192463; https://doi.org/10.1007/BF02288367; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/wavelets/wavelet_svd.c

### [`pp_weighted_snv`](pp_weighted_snv.md) — Weighted standard normal variate

No single canonical paper defines this exact weighted estimator. It generalizes the SNV transform of Barnes, Dhanoa & Lister (1989), https://doi.org/10.1366/0003702894202201.

**Provenance:** https://doi.org/10.1366/0003702894202201; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`pp_xcorr_align`](pp_xcorr_align.md) — Whole-spectrum cross-correlation alignment

No single canonical paper defines this bounded implementation. It applies the standard discrete cross-correlation lag estimator; the source defines padding and tie behaviour.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/c_api/c_api_advanced.cpp

### [`preprocessing_feature_selection_spectral_descriptors`](preprocessing_feature_selection_spectral_descriptors.md) — Spectral descriptors

Virtanen et al. (2020). [SciPy 1.0](https://doi.org/10.1038/s41592-019-0686-2).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/spectral_descriptors.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_exploration.py

### [`preprocessing_feature_selection_spectral_encoding`](preprocessing_feature_selection_spectral_encoding.md) — Training-fitted LVSE and GCU spectral encoders

LVSE uses local singular value decomposition. GCU uses nonnegative matrix factorization with NNDSVDa initialization. The scaling and window rules are implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spectral_encoding.cpp

### [`preprocessing_feature_selection_umap`](preprocessing_feature_selection_umap.md) — Uniform Manifold Approximation and Projection

McInnes, Healy and Melville (2018). [UMAP](https://arxiv.org/abs/1802.03426). [Software DOI](https://doi.org/10.21105/joss.00861).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/umap.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/tests/test_exploration_references.py

### [`preprocessing_resampling_axis_unit_conversion`](preprocessing_resampling_axis_unit_conversion.md) — Spectral axis conversion between wavelength and wavenumber

IUPAC (2007), *Quantities, Units and Symbols in Physical Chemistry* (Green Book), 3rd ed., section 2.7: wavenumber $\tilde\nu=1/\lambda$ in vacuum; spectral densities transform with $|d\lambda/d\tilde\nu|$; https://doi.org/10.1039/9781847557889.

**Provenance:** https://doi.org/10.1039/9781847557889; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/resampling/axis_unit_conversion.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py

### [`preprocessing_scaling_block_rms`](preprocessing_scaling_block_rms.md) — Train-fitted block RMS scaling

The divisor is implementation-specific. Divide the Frobenius norm of the calibration matrix by the square root of the number of rows.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/block_rms_adapter.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/preprocessing.scaling.block_rms.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h

### [`preprocessing_scaling_row_l2_normalize`](preprocessing_scaling_row_l2_normalize.md) — Independent per-row Euclidean normalization

This is ordinary Euclidean normalization. The treatment of zero rows is implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/scaling/row_l2_normalize.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_estimator.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/js/test/run_row_l2_normalize.mjs

### [`preprocessing_scaling_standard_scale`](preprocessing_scaling_standard_scale.md) — Training-fitted column standardization

Population standardization uses the arithmetic mean and population variance. The public StandardScaler reference documents the same ddof=0 convention: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/fitted_core.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/preprocessing.scaling.standard_scale.yaml

### [`preprocessing_signal_conversion_component_mixture`](preprocessing_signal_conversion_component_mixture.md) — Spectra of mixtures from Voigt bands

Al Azah, M. and Chandler-Wilde, S. N. (2021). Computation of the complex error function using modified trapezoidal rules. SIAM Journal on Numerical Analysis 59(5), 2346-2367. [DOI](https://doi.org/10.1137/20M1373037). The Voigt profile with the parameters of [SciPy](https://doi.org/10.1038/s41592-019-0686-2). Cross-check with the HITRAN tools: Kochanov, R. V. et al. (2016). Journal of Quantitative Spectroscopy and Radiative Transfer 177, 15-30. [DOI](https://doi.org/10.1016/j.jqsrt.2016.03.005).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/component_mixture.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

### [`preprocessing_signal_conversion_from_kubelka_munk`](preprocessing_signal_conversion_from_kubelka_munk.md) — Inverse Kubelka–Munk remission function

Kubelka & Munk (1931), *Ein Beitrag zur Optik der Farbanstriche*, Zeitschrift für Technische Physik 12, 593–601; English translation: https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf.

**Provenance:** https://www.graphics.cornell.edu/~westin/pubs/kubelka.pdf; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp

### [`preprocessing_signal_conversion_reflectance_from_references`](preprocessing_signal_conversion_reflectance_from_references.md) — Reflectance or transmittance from sample, white and dark spectra

Milton, Schaepman, Anderson, Kneubühler & Fox (2009), *Progress in field spectroscopy*, Remote Sensing of Environment 113, S92–S109, https://doi.org/10.1016/j.rse.2007.08.001.

**Provenance:** https://doi.org/10.1016/j.rse.2007.08.001; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/reference_conversions.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/vendor_check.py

### [`preprocessing_signal_conversion_splice_correction`](preprocessing_signal_conversion_splice_correction.md) — Detector splice (jump) correction

Hueni & Bialek (2017), *Cause, effect, and correction of field spectroradiometer interchannel radiometric steps*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 10(4), 1542–1551, https://doi.org/10.1109/JSTARS.2016.2625043.

**Provenance:** https://doi.org/10.1109/JSTARS.2016.2625043; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/splice_correction.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/spectral_conversions/generate.py

### [`preprocessing_signal_conversion_to_atr`](preprocessing_signal_conversion_to_atr.md) — Attenuated total reflection absorbance

Harrick, N. J. and du Pré, F. K. (1966). Effective thickness of bulk materials and of thin films for internal reflection spectroscopy. Applied Optics 5(11), 1739-1743. [DOI](https://doi.org/10.1364/AO.5.001739). Exact reflectance: Byrnes, S. J. (2016). Multilayer optical calculations. [arXiv](https://arxiv.org/abs/1603.02720).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/preprocessing/signal_conversion/attenuated_total_reflection.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

### [`pso_select`](pso_select.md) — PSO-PLS — Particle Swarm Optimisation

Kennedy, J. & Eberhart, R. C. (1997). *A discrete binary version of the particle swarm algorithm*. IEEE International Conference on Systems, Man, and Cybernetics, vol. 5, 4104–4108. DOI [https://doi.org/10.1109/ICSMC.1997.637339](https://doi.org/10.1109/ICSMC.1997.637339). Particle swarm optimization: Kennedy, J. & Eberhart, R. (1995). IEEE ICNN 1995, vol. 4, 1942–1948. [https://doi.org/10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968).

**Provenance:** Current implementation: [cpp/src/core/pso_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/pso_selection.cpp).

### [`random_frog_select`](random_frog_select.md) — Random Frog

Li, H., Xu, Q. & Liang, Y. (2012). *Random frog: an efficient reversible jump Markov chain Monte Carlo-like approach for variable selection with applications to gene selection and disease classification*. Analytica Chimica Acta 740, 20–26. DOI [https://doi.org/10.1016/j.aca.2012.06.031](https://doi.org/10.1016/j.aca.2012.06.031).

**Provenance:** Current implementation: [cpp/src/core/random_frog_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/random_frog_selection.cpp).

### [`random_subspace_pls`](random_subspace_pls.md) — Random-subspace PLS

Ho, T. K. (1998). *The random subspace method for constructing decision forests*. IEEE Transactions on Pattern Analysis and Machine Intelligence 20(8), 832–844. https://doi.org/10.1109/34.709601.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`randomization_select`](randomization_select.md) — Randomisation test (Y-permutation)

Phipson, B. & Smyth, G. K. (2010). *Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn*. Statistical Applications in Genetics and Molecular Biology 9(1), article 39. DOI [https://doi.org/10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585).

**Provenance:** Current implementation: [cpp/src/core/randomization_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/randomization_selection.cpp).

### [`recursive_pls`](recursive_pls.md) — Recursive (moving-window) PLS

Helland, K., Berntsen, H. E., Borgen, O. S. & Martens, H. (1992). *Recursive algorithm for partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 14(1--3), 129--137. DOI [10.1016/0169-7439(92)80098-O](https://doi.org/10.1016/0169-7439(92)80098-O).

**Provenance:** Current implementation: [cpp/src/core/recursive_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/recursive_pls.cpp).

### [`rep_select`](rep_select.md) — REP-PLS — Regularized elimination procedure

Mehmood, T., Martens, H., Sæbø, S., Warringer, J. & Snipen, L. (2011). *A partial least squares based algorithm for parsimonious variable selection*. Algorithms for Molecular Biology 6, 27. DOI [https://doi.org/10.1186/1748-7188-6-27](https://doi.org/10.1186/1748-7188-6-27).

**Provenance:** Current implementation: [cpp/src/core/rep_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/rep_selection.cpp).

### [`ridge_pls`](ridge_pls.md) — Ridge-augmented PLS

Hoerl, A. E. & Kennard, R. W. (1970). *Ridge regression: biased estimation for nonorthogonal problems*. Technometrics 12(1), 55–67. [https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`robust_pls`](robust_pls.md) — Robust PLS (Partial Robust M-regression)

Serneels, S., Croux, C., Filzmoser, P. & Van Espen, P. J. (2005). *Partial robust M-regression*. Chemometrics and Intelligent Laboratory Systems 79(1--2), 55--64. DOI [10.1016/j.chemolab.2005.04.007](https://doi.org/10.1016/j.chemolab.2005.04.007).

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`rosa`](rosa.md) — ROSA (Response-Oriented Sequential Alternation)

Liland, K. H., Næs, T. & Indahl, U. G. (2016). *ROSA—a fast extension of partial least squares regression for multiblock data analysis*. Journal of Chemometrics 30(11), 651–662. DOI [10.1002/cem.2824](https://doi.org/10.1002/cem.2824). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. Canonical weights for several responses: Indahl, U. G., Liland, K. H. & Næs, T. (2009). *Canonical partial least squares—a unified PLS approach to classification and regression problems*. Journal of Chemometrics 23(9), 495–504. DOI [10.1002/cem.1243](https://doi.org/10.1002/cem.1243). The article records were checked against Crossref; the package citation is the output of R `citation("multiblock")`.

**Provenance:** Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

### [`scars_select`](scars_select.md) — SCARS — Stability-CARS

Zheng, K., Li, Q., Wang, J., Geng, J., Cao, P., Sui, T., Wang, X. & Du, Y. (2012). *Stability competitive adaptive reweighted sampling (SCARS) and its applications to multivariate calibration of NIR spectra*. Chemometrics and Intelligent Laboratory Systems 112, 48–54. DOI [https://doi.org/10.1016/j.chemolab.2012.01.002](https://doi.org/10.1016/j.chemolab.2012.01.002).

**Provenance:** Current implementation: [cpp/src/core/scars_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/scars_selection.cpp).

### [`selection_enpls_fs`](selection_enpls_fs.md) — Ensemble PLS feature importance

Cao, D.-S., Liang, Y.-Z., Xu, Q.-S., Yun, Y.-F. & Li, H.-D. (2011). *Toward better QSAR/QSPR modeling: simultaneous outlier detection and variable selection using distribution of model features*. Journal of Computer-Aided Molecular Design 25(1), 67–80. [DOI](https://doi.org/10.1007/s10822-010-9401-1).

Xiao, N., Cao, D.-S., Li, M.-Z. & Xu, Q.-S. (2025). *enpls: Ensemble Partial Least Squares Regression*, 6.1.1. [Package DOI](https://doi.org/10.32614/CRAN.package.enpls).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/enpls_selection.cpp

### [`selection_genomic_ld_prune`](selection_genomic_ld_prune.md) — Local linkage disequilibrium pruning

Purcell et al. (2007). PLINK, a tool set for whole-genome association and population-based linkage analyses. DOI [10.1086/519795](https://doi.org/10.1086/519795).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/prune.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

### [`selection_genomic_marker_qc`](selection_genomic_marker_qc.md) — Diploid marker quality control

Wigginton, Cutler and Abecasis (2005). A note on exact tests of Hardy-Weinberg equilibrium. DOI [10.1086/429864](https://doi.org/10.1086/429864).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/qc.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/parity/genomic/marker_roles.R

### [`selection_swpa_pls`](selection_swpa_pls.md) — Subwindow permutation analysis with PLS

Li, H.-D., Zeng, M.-M., Tan, B.-B., Liang, Y.-Z., Xu, Q.-S. & Cao, D.-S. (2010). *Recipe for revealing informative metabolites based on model population analysis*. Metabolomics 6(3), 353–361. [DOI](https://doi.org/10.1007/s11306-010-0213-z).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/swpa_selection.cpp

### [`shaving_select`](shaving_select.md) — Shaving (recursive elimination)

Mehmood, T., Liland, K. H., Snipen, L. & Sæbø, S. (2012). *A review of variable selection methods in Partial Least Squares Regression*. Chemometrics and Intelligent Laboratory Systems 118, 62–69. DOI [10.1016/j.chemolab.2012.07.010](https://doi.org/10.1016/j.chemolab.2012.07.010).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

**Provenance:** Current implementation: [cpp/src/core/shaving_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/shaving_selection.cpp).

### [`sipls_select`](sipls_select.md) — siPLS — Synergy Interval PLS

Munck, L., Pram Nielsen, J., Møller, B., Jacobsen, S., Søndergaard, I., Engelsen, S. B., Nørgaard, L. & Bro, R. (2001). *Exploring the phenotypic expression of a regulatory proteome-altering gene by spectroscopy and chemometrics*. Analytica Chimica Acta 446(1-2), 169–184. DOI [10.1016/S0003-2670(01)01056-X](https://doi.org/10.1016/S0003-2670(01)01056-X).

Nørgaard, L., Saudland, A., Wagner, J., Nielsen, J. P., Munck, L. & Engelsen, S. B. (2000). *Interval Partial Least-Squares Regression (iPLS): A Comparative Chemometric Study with an Example from Near-Infrared Spectroscopy*. Applied Spectroscopy 54(3), 413–419. DOI [10.1366/0003702001949500](https://doi.org/10.1366/0003702001949500).

**Provenance:** Current implementation: [cpp/src/core/sipls_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/sipls_selection.cpp).

### [`so_pls`](so_pls.md) — Sequential and Orthogonalised PLS (SO-PLS)

Næs, T., Tomic, O., Mevik, B.-H. & Martens, H. (2011). *Path modelling by sequential PLS regression*. Journal of Chemometrics 25(1), 28–40. DOI [10.1002/cem.1357](https://doi.org/10.1002/cem.1357). Reference package: Liland, K. H. (2025). *multiblock: Multiblock Data Fusion in Statistics and Machine Learning*. R package version 0.8.10, <https://CRAN.R-project.org/package=multiblock>. The article record was checked against Crossref (online 2010-12-29, issue 25(1) of January 2011); the package citation is the output of R `citation("multiblock")`.

**Provenance:** Current implementation: [cpp/src/core/multiblock_extensions.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/multiblock_extensions.cpp).

### [`spa_select`](spa_select.md) — SPA — Successive Projections Algorithm

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

Paiva, H. M., Soares, S. F. C., Galvão, R. K. H. & Araújo, M. C. U. (2012). *A graphical user interface for variable selection employing the Successive Projections Algorithm*. Chemometrics and Intelligent Laboratory Systems 118, 260–266. DOI [10.1016/j.chemolab.2012.05.014](https://doi.org/10.1016/j.chemolab.2012.05.014).

**Provenance:** Current implementation: [cpp/src/core/spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/spa_selection.cpp).

### [`sparse_pls_da`](sparse_pls_da.md) — Sparse PLS discriminant analysis

Chung, D. & Keleş, S. (2010). *Sparse Partial Least Squares Classification for High Dimensional Data*. Statistical Applications in Genetics and Molecular Biology 9(1), Article 17. DOI [10.2202/1544-6115.1492](https://doi.org/10.2202/1544-6115.1492).

Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression for simultaneous dimension reduction and variable selection*. Journal of the Royal Statistical Society: Series B 72(1), 3--25. DOI [10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).

PLS used for discrimination: Barker, M. & Rayens, W. (2003). *Partial least squares for discrimination*. Journal of Chemometrics 17(3), 166--173. DOI [10.1002/cem.785](https://doi.org/10.1002/cem.785). The paper relates PLS to canonical correlation analysis and linear discriminant analysis to explain why PLS locates group structure.

Related sparse PLS formulations, not implemented here: Lê Cao, K.-A., Rossouw, D., Robert-Granié, C. & Besse, P. (2008). *A sparse PLS for variable selection when integrating omics data*. Statistical Applications in Genetics and Molecular Biology 7(1). DOI [10.2202/1544-6115.1390](https://doi.org/10.2202/1544-6115.1390); its sparsity is a Lasso penalization of the PLS loading vectors in the singular value decomposition. Lê Cao, K.-A., Boitard, S. & Besse, P. (2011). *Sparse PLS discriminant analysis: biologically relevant feature selection and graphical displays for multiclass problems*. BMC Bioinformatics 12, 253. DOI [10.1186/1471-2105-12-253](https://doi.org/10.1186/1471-2105-12-253).

Reference package: Chung, D., Chun, H. & Keleş, S. (2025). *spls: sparse partial least squares (SPLS) regression and classification*. R package version 2.3-2, <https://CRAN.R-project.org/package=spls>. The article records were checked against Crossref (the abstracts of Barker and Rayens and of both Lê Cao papers were read); the package citation is the output of R `citation("spls")`.

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`sparse_simpls`](sparse_simpls.md) — Sparse SIMPLS (Chun & Keleş 2010)

Chun, H. & Keleş, S. (2010). *Sparse partial least squares regression for simultaneous dimension reduction and variable selection*. Journal of the Royal Statistical Society: Series B 72(1), 3--25. DOI [10.1111/j.1467-9868.2009.00723.x](https://doi.org/10.1111/j.1467-9868.2009.00723.x).

**Provenance:** Current implementation: [cpp/src/core/model.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/model.cpp).

### [`split_binned_strat_group_kfold`](split_binned_strat_group_kfold.md) — Binned, group-preserving round-robin folds

No canonical paper defines this simplified grouped heuristic. It is inspired by binned stratification and `StratifiedGroupKFold`, but the native source explicitly documents a different assignment algorithm.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/binned_strat_group_kfold.h

### [`split_kbins_stratified`](split_kbins_stratified.md) — Continuous-target binned stratified split

No single paper defines this composition of discretization and stratified shuffle split.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kbins_stratified.h; https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html

### [`split_kennard_stone`](split_kennard_stone.md) — Kennard–Stone maximin calibration split

Kennard & Stone (1969), *Computer Aided Design of Experiments*, Technometrics 11(1), 137–148, DOI 10.1080/00401706.1969.10490666 (https://doi.org/10.1080/00401706.1969.10490666). The secondary reference is described in Burns, Spiekermann, Bhattacharjee, Vlachos & Green (2023), *Machine Learning Validation via Rational Dataset Sampling with astartes*, Journal of Open Source Software 8(91), 5996, https://doi.org/10.21105/joss.05996.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kennard_stone.h; https://doi.org/10.1080/00401706.1969.10490666; https://doi.org/10.21105/joss.05996; https://CRAN.R-project.org/package=prospectr

### [`split_kmeans`](split_kmeans.md) — K-means++ representative-sample split

Arthur & Vassilvitskii (2007), *k-means++: The Advantages of Careful Seeding*, SODA, 1027–1035 (https://dl.acm.org/doi/10.5555/1283383.1283494). Lloyd (1982), *Least squares quantization in PCM*, IEEE Transactions on Information Theory 28(2), 129–137, https://doi.org/10.1109/TIT.1982.1056489. The surrounding representative split is implementation-specific.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/kmeans.h; https://dl.acm.org/doi/10.5555/1283383.1283494; https://doi.org/10.1109/TIT.1982.1056489

### [`split_split_splitter`](split_split_splitter.md) — Sequential data-twinning split

Vakayil, A. & Joseph, V. R. (2022). *Data Twinning*. Statistical Analysis and Data Mining 15(5), 598–610. https://doi.org/10.1002/sam.11574. The external reference is [R twinning::twin](https://cran.r-project.org/web/packages/twinning/refman/twinning.html) with the same starting row. The earlier support-points split was published separately as [SPlit](https://doi.org/10.1080/00401706.2021.1921037).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/split_splitter.h; https://doi.org/10.1080/00401706.2021.1921037

### [`split_spxy`](split_spxy.md) — SPXY joint X–Y maximin split

Galvão et al. (2005), *A method for calibration and validation subset partitioning*, Talanta 67, 736–740, DOI 10.1016/j.talanta.2005.03.025 (https://doi.org/10.1016/j.talanta.2005.03.025).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy.h; https://doi.org/10.1016/j.talanta.2005.03.025

### [`split_spxy_fold`](split_spxy_fold.md) — Alternating maximin SPXY K-fold assignment

This is an internal K-fold extension of Galvão et al.'s SPXY criterion (2005), DOI 10.1016/j.talanta.2005.03.025 (https://doi.org/10.1016/j.talanta.2005.03.025); the alternating fold assignment itself is not defined by that paper.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy_fold.h; https://doi.org/10.1016/j.talanta.2005.03.025

### [`split_spxy_g_fold`](split_spxy_g_fold.md) — Group-preserving SPXY K-fold assignment

This is an internal grouped extension of SPXY (Galvão et al., 2005, DOI 10.1016/j.talanta.2005.03.025, https://doi.org/10.1016/j.talanta.2005.03.025); no canonical paper defines its representative aggregation.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/spxy_g_fold.h; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/roles/_generated.py; https://doi.org/10.1016/j.talanta.2005.03.025

### [`split_systematic_circular`](split_systematic_circular.md) — Systematic circular sampling over sorted targets

No canonical paper defines this exact rotate-and-systematically-sample implementation. It is an internal systematic sampling heuristic whose seeded offset and rounding rules are source-defined.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/splitters/systematic_circular.h

### [`st_select`](st_select.md) — ST-PLS — Soft-threshold PLS

Sæbø, S., Almøy, T., Aarøe, J. & Aastveit, A. H. (2008). *ST-PLS: a multi-directional nearest shrunken centroid type classifier via PLS*. Journal of Chemometrics 22(1), 54–62. DOI [https://doi.org/10.1002/cem.1101](https://doi.org/10.1002/cem.1101).

**Provenance:** Current implementation: [cpp/src/core/st_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/st_selection.cpp).

### [`stability_select`](stability_select.md) — MC-UVE (Monte-Carlo coefficient stability)

Cai, W., Li, Y. & Shao, X. (2008). *A variable selection method based on uninformative variable elimination for multivariate calibration of near-infrared spectra*. Chemometrics and Intelligent Laboratory Systems 90(2), 188–194. DOI [https://doi.org/10.1016/j.chemolab.2007.10.001](https://doi.org/10.1016/j.chemolab.2007.10.001).

**Provenance:** Current implementation: [cpp/src/core/stability_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/stability_selection.cpp).

### [`t2_select`](t2_select.md) — Hotelling T² loading selection

Mehmood, T. (2016). *Hotelling T² based variable selection in partial least squares regression*. Chemometrics and Intelligent Laboratory Systems 154, 23–28. DOI [10.1016/j.chemolab.2016.03.001](https://doi.org/10.1016/j.chemolab.2016.03.001).

**Provenance:** Current implementation: [cpp/src/core/t2_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/t2_selection.cpp).

### [`utilities_concentration_sampler`](utilities_concentration_sampler.md) — Concentrations drawn from a statistical law

Aitchison, J. and Shen, S. M. (1980). Logistic-normal distributions: some properties and uses. Biometrika 67(2), 261-272. [DOI](https://doi.org/10.1093/biomet/67.2.261). Gamma variables: Marsaglia, G. and Tsang, W. W. (2000). ACM Transactions on Mathematical Software 26(3), 363-372. [DOI](https://doi.org/10.1145/358407.358414).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/concentration_sampler.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

### [`utilities_finite_column_quantiles`](utilities_finite_column_quantiles.md) — Finite-only column quantiles with caller-ordered probabilities

The primary comparison uses NumPy 1.26.4 nanquantile(method='linear') on columns where NaN is the only nonfinite value. On two 40-row designs the counts agree exactly and the maximum absolute quantile error is 1.39e-17. See https://numpy.org/doc/1.26/reference/generated/numpy.nanquantile.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/utilities.finite_column_quantiles.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/tests/test_finite_column_quantiles.c

### [`utilities_genomic_candidate_rank`](utilities_genomic_candidate_rank.md) — Candidate ranking

SciPy. [Rank data with the minimum convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/rank.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

### [`utilities_genomic_inbred_parents`](utilities_genomic_inbred_parents.md) — Inbred parent reconstruction

Python. [Cartesian product for exhaustive binary enumeration](https://docs.python.org/3/library/itertools.html#itertools.product).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/parents.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_breeding_roles.py

### [`utilities_genomic_parent_probabilities`](utilities_genomic_parent_probabilities.md) — Parental dose probabilities

Elston and Stewart (1971). A general model for the genetic analysis of pedigree data. [DOI](https://doi.org/10.1159/000152448). Cannings et al. (1978). Probability functions on complex pedigrees. [DOI](https://doi.org/10.2307/1426718).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/parentage.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_parent_probabilities.py

### [`utilities_genomic_pedigree`](utilities_genomic_pedigree.md) — Pedigree relationship

Henderson (1976). A simple method for computing the inverse of a numerator relationship matrix used in prediction of breeding values. [DOI](https://doi.org/10.2307/2529339). Quaas (1988). Additive genetic model with groups and relationships. [DOI](https://doi.org/10.3168/jds.S0022-0302%2888%2979691-5).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/pedigree.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_pedigree.py

### [`utilities_genomic_single_step`](utilities_genomic_single_step.md) — Single-step relationship

Legarra et al. (2009). A relationship matrix including full pedigree and genomic information. [DOI](https://doi.org/10.3168/jds.2009-2061). Christensen and Lund (2010). Genomic prediction when some animals are not genotyped. [DOI](https://doi.org/10.1186/1297-9686-42-2).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/genomic/pedigree.cpp and https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_pedigree.py

### [`utilities_hotelling_t2`](utilities_hotelling_t2.md) — Standalone PCA Hotelling T² statistic

Hotelling (1931), *The Generalization of Student's Ratio*, Annals of Mathematical Statistics 2, 360–378, https://doi.org/10.1214/aoms/1177732979.

**Provenance:** https://doi.org/10.1214/aoms/1177732979; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/hotelling_t2.c

### [`utilities_moments`](utilities_moments.md) — Moment sufficient-statistics utilities

No single canonical paper defines the ABI utility surface; it implements standard first- and second-moment sufficient statistics used by linear-model updates.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/lowlevel/moments.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/lowlevel.h

### [`utilities_q_residuals`](utilities_q_residuals.md) — Standalone PCA Q residuals (squared prediction error)

Jackson & Mudholkar (1979), *Control Procedures for Residuals Associated With Principal Component Analysis*, Technometrics 21, 341–349, https://doi.org/10.1080/00401706.1979.10489779.

**Provenance:** https://doi.org/10.1080/00401706.1979.10489779; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/q_residuals.c

### [`utilities_ragged_summary`](utilities_ragged_summary.md) — Deterministic ragged sequence summaries

Descriptive population statistics and explicit temporal support. This operator is specified by its native sequence contract rather than a separate learned model. NumPy documents the same population-standard-deviation convention (ddof=0): https://numpy.org/doc/stable/reference/generated/numpy.std.html.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/estimator.h; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/estimator/procedures.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/methods/utilities.ragged_summary.yaml; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_ragged_summary.py

### [`utilities_signal_type_detector`](utilities_signal_type_detector.md) — Heuristic spectral signal-type detector

No canonical scientific paper defines these thresholds. This is an n4m compatibility heuristic, and `signal_type_detector.c` is the authoritative specification.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/signal_type_detector.c

### [`utilities_sweep`](utilities_sweep.md) — Native candidate sweep utility

No canonical scientific paper defines this orchestration utility; it is a reproducible enumeration and scoring surface.

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/model_selection/sweep.py; https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/model_selection.h

### [`utilities_target_sampler`](utilities_target_sampler.md) — Targets and classes from concentrations

Beasley, T. M., Erickson, S. and Allison, D. B. (2009). Rank-based inverse normal transformations are increasingly used, but are they merited? Behavior Genetics 39(5), 580-595. [DOI](https://doi.org/10.1007/s10519-009-9281-0). Ordered classes from a cut score: McCullagh, P. (1980). Regression models for ordinal data. Journal of the Royal Statistical Society B 42(2), 109-127. [DOI](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/target_sampler.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/synthesis_reference.py; https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/tests/test_synthesis_references.py

### [`utilities_transfer_choice`](utilities_transfer_choice.md) — Choice of the preprocessing for a second instrument

The score is a rule of n4m. For the practice of calibration transfer: Workman, J. J. (2018). A Review of Calibration Transfer Practices and Instrument Differences in Spectroscopy. Applied Spectroscopy 72(3), 340-365. [DOI](https://doi.org/10.1177/0003702817736064).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_choice.cpp; https://github.com/GBeurier/nirs4all-methods/blob/main/parity/transfer_choice_reference.py

### [`utilities_transfer_metrics`](utilities_transfer_metrics.md) — Source–target representation transfer metrics

Kornblith, Norouzi, Lee & Hinton (2019), *Similarity of Neural Network Representations Revisited*, PMLR 97, 3519–3529 ([ICML proceedings](https://proceedings.mlr.press/v97/kornblith19a.html)). Venna & Kaski (2001), ICANN, LNCS 2130, 485–491 ([DOI](https://doi.org/10.1007/3-540-44668-0_68)); Lee & Verleysen (2009), *Quality assessment of dimensionality reduction: Rank-based criteria*, Neurocomputing 72(7–9), 1431–1443 ([DOI](https://doi.org/10.1016/j.neucom.2008.12.017)).

**Provenance:** https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/utilities/transfer_metrics.c

### [`uve_select`](uve_select.md) — UVE — Uninformative Variable Elimination

Centner, V., Massart, D. L., de Noord, O. E., de Jong, S., Vandeginste, B. M. & Sterna, C. (1996). *Elimination of uninformative variables for multivariate calibration*. Analytical Chemistry 68(21), 3851–3858. DOI [https://doi.org/10.1021/ac960321m](https://doi.org/10.1021/ac960321m).

**Provenance:** Current implementation: [cpp/src/core/uve_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/uve_selection.cpp).

### [`variable_select_coef`](variable_select_coef.md) — Coefficient-magnitude selection

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K. M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. DOI [10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

**Provenance:** Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).

### [`variable_select_sr`](variable_select_sr.md) — Selectivity Ratio

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K. M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. DOI [10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

**Provenance:** Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).

### [`variable_select_vip`](variable_select_vip.md) — VIP (Variable Importance in Projection)

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Rajalahti, T., Arneberg, R., Berven, F. S., Myhr, K. M., Ulvik, R. J. & Kvalheim, O. M. (2009). *Biomarker discovery in mass spectral profiles by means of selectivity ratio plot*. Chemometrics and Intelligent Laboratory Systems 95(1), 35–48. DOI [10.1016/j.chemolab.2008.08.004](https://doi.org/10.1016/j.chemolab.2008.08.004).

**Provenance:** Current implementation: [cpp/src/core/variable_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/variable_selection.cpp).

### [`vip_spa_select`](vip_spa_select.md) — VIP-seeded SPA

Wold, S., Sjöström, M. & Eriksson, L. (2001). *PLS-regression: a basic tool of chemometrics*. Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. DOI [10.1016/s0169-7439(01)00155-1](https://doi.org/10.1016/s0169-7439(01)00155-1).

Araújo, M. C. U., Saldanha, T. C. B., Galvão, R. K. H., Yoneyama, T., Chame, H. C. & Visani, V. (2001). *The successive projections algorithm for variable selection in spectroscopic multicomponent analysis*. Chemometrics and Intelligent Laboratory Systems 57(2), 65–73. DOI [10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8).

Galvão, R. K. H., Araújo, M. C. U., Fragoso, W. D., Silva, E. C., José, G. E., Soares, S. F. C. & Paiva, H. M. (2008). *A variable elimination method to improve the parsimony of MLR models using the successive projections algorithm*. Chemometrics and Intelligent Laboratory Systems 92(1), 83–91. DOI [10.1016/j.chemolab.2007.12.004](https://doi.org/10.1016/j.chemolab.2007.12.004).

**Provenance:** Current implementation: [cpp/src/core/vip_spa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vip_spa_selection.cpp).

### [`vissa_select`](vissa_select.md) — VISSA — Variable Iterative Space-Shrinkage

Deng, B.-C., Yun, Y.-H., Liang, Y.-Z. & Yi, L.-Z. (2014). *A novel variable selection approach that iteratively optimizes variable space using weighted binary matrix sampling*. Analyst 139(19), 4836–4845. DOI [https://doi.org/10.1039/C4AN00730A](https://doi.org/10.1039/C4AN00730A).

**Provenance:** Current implementation: [cpp/src/core/vissa_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/vissa_selection.cpp).

### [`weighted_pls`](weighted_pls.md) — Sample-weighted PLS

Dayal, B. S. & MacGregor, J. F. (1997). Improved PLS algorithms. Journal of Chemometrics 11(1), 73–85. https://doi.org/10.1002/(SICI)1099-128X(199701)11:1%3C73::AID-CEM435%3E3.0.CO;2-%23

**Provenance:** Current implementation: [cpp/src/core/extra_pls.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/extra_pls.cpp).

### [`wvc_select`](wvc_select.md) — WVC — Weighted Variable Contribution

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

**Provenance:** Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).

### [`wvc_threshold_select`](wvc_threshold_select.md) — WVC-threshold selection

Lin, W., Hang, H., Zhuang, Y. & Zhang, S. (2018). *Variable selection in partial least squares with the weighted variable contribution to the first singular value of the covariance matrix*. Chemometrics and Intelligent Laboratory Systems 183, 113–121. DOI [10.1016/j.chemolab.2018.11.003](https://doi.org/10.1016/j.chemolab.2018.11.003).

Mehmood, T., Sæbø, S. & Liland, K. H. (2020). *Comparison of variable selection methods in partial least squares regression*. Journal of Chemometrics 34(6), e3226. DOI [10.1002/cem.3226](https://doi.org/10.1002/cem.3226).

**Provenance:** Current implementation: [cpp/src/core/wvc_selection.cpp](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/wvc_selection.cpp).
