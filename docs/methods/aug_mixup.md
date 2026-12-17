# `aug_mixup` — Within-batch convex mixup of spectra

_Group_: **Augmentation** · _C ABI_: `n4m_augmentation_mixup_*`

## Description

Batch-wise mixup augmentation.

## Parameters

| Name | Type | Default |
|------|------|---------|
| `alpha` | `float` | `0.2` |
| `rng` | `Optional[PCG64]` | `None` |
| `seed` | `int` | `0` |

## API and bindings

**C ABI (ABI 2):** [`n4m_augmentation_mixup_apply`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L16) · [`n4m_augmentation_mixup_create`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L13) · [`n4m_augmentation_mixup_destroy`](https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/include/n4m/augmentation/mixup.h#L19). Use the linked public header for the exact signature, configuration, and result handles.

**Python (verified public re-export):**

```python
from n4m.augmentation.mixup import MixupAugmenter
```

Source signature: [`MixupAugmenter(alpha: float = 0.2, rng: Optional[PCG64] = None, seed: int = 0)`](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/src/n4m/_impl/augmentation.py#L712).

**R** · [Usage example](https://methods.nirs4all.org/methods/aug_mixup.html#panel-r) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/r/n4m/R/estimator_roles_generated.R#L745)

**MATLAB / Octave** · [Usage example](https://methods.nirs4all.org/methods/aug_mixup.html#panel-matlab) · [Binding source](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/+n4m/procedure.m)

## Explanations

### Bibliographic source

Zhang, Cisse, Dauphin & Lopez-Paz (2018), *mixup: Beyond Empirical Risk Minimization*, ICLR, arXiv:1710.09412 (https://arxiv.org/abs/1710.09412).

### Mathematical principle

A random permutation pairs rows. The role applies the same convex interpolation to spectra and targets. By default, an independent Beta(alpha, alpha) weight is sampled per row. Set per_batch to share a single weight across the minibatch, as the paper's training code does.

### Appropriate uses

Regularizing models by filling linear neighborhoods between observed spectra.

### Limits and validation

Pairing is restricted to the batch. The published Keras profile uses numeric targets that can be interpolated and compares the per-row weights on float64 input.

### Implementation

Use the generic Mixup augmenter to return mixed targets and optionally lineage. The dedicated ABI-2 augmenter retains its per-row draw profile.

The ABI-2 implementation is the `n4m_augmentation_mixup_*` lifecycle in libn4m.

### Sources and provenance

https://github.com/GBeurier/nirs4all-methods/blob/main/cpp/src/core/augmentation/mixup/mixup.h; https://arxiv.org/abs/1710.09412

## Qualification

Primary reference: Keras MixUp 3.13.2.
Dense float64 features and numeric regression targets with per_batch=false. Replay the recorded partner permutation and the per-row beta weights.

Two cells, exact transformed features, targets, weights and partner indices.
`benchmarks/cross_binding/tests/test_stochastic_augmentation_references.py:test_mixup_published_draws`


---

_See also_: [methods index](index.md) · [interactive dashboard](../landing/dashboard.md)