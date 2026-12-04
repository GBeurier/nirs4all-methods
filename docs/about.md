# nirs4all-methods documentation

A portable PLS / NIRS engine in C++17 with a stable C ABI and bindings for
Python, R, MATLAB / Octave, JavaScript / WebAssembly and Rust.

<a href="index.html">Method catalog</a>

## Quick links

- **R2 native artifact** — [preflight matrix](native-default-r2.md) · [wire contract](architecture/serialization.md)
- **Architecture** — [overview](architecture/overview.md) · [memory model](architecture/memory_model.md) · [error model](architecture/error_model.md) · [threading](architecture/threading.md) · [serialization](architecture/serialization.md)
- **ABI** — [reference](abi/reference.md) · [stability policy](abi/stability_policy.md) · [changes log](abi/changes_log.md) · [ABI 2.0 migration guide](MIGRATION_ABI2.md)
- **Explanations** — [SHAP family, LIME, occlusion and TreeSHAP](EXPLAIN.md) · [envelope schema](explain/explanation_v1.schema.json)
- **Bindings** — [Python](bindings/python.md) · [R](bindings/r.md) · [MATLAB / Octave](bindings/matlab.md) · [JavaScript / WebAssembly](bindings/js.md) · [Rust crate](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/rust/n4m)
- **Parity** — [methodology](parity/methodology.md) · {doc}`tolerances <parity/tolerances>`
- **About** — [global bibliography](bibliography.md)
- **Benchmarks** — [index](benchmarks/index.md) · [overview](benchmarks/overview.md) · [cross-binding parity + timing](benchmarks/cross_binding.md) · [methodology](benchmarks/methodology.md)
- **Development** — [Coding agent instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/AGENT_OPERATIONS.md) · [documentation](dev/documentation.md) · [workflow](dev/workflow.md) · [build](dev/build.md) · [testing](dev/testing.md) · [style](dev/style.md) · [release process](dev/release_process.md)

```{toctree}
:hidden:
:maxdepth: 2

ARCHITECTURE
abi/reference
abi/estimator_roles
abi/multimodal_classifier
abi/multimodal_pipeline
abi/stability_policy
abi/changes_log
MIGRATION_ABI2
EXPLAIN
FANOVA
MIXED_EFFECTS
RANKING
RANKING_EXTERNAL_DEPENDENCIES
SHARED_SCORING_CONTRACT
COMPONENT_ANALYSIS_VALIDATION
intro/overview
intro/getting_started
intro/concepts
architecture/overview
architecture/memory_model
architecture/error_model
architecture/threading
architecture/serialization
architecture/aom_routing
architecture/ordered_search_space
native-default-r2
benchmarks/index
benchmarks/overview
benchmarks/cross_binding
benchmarks/cross_binding_threads
benchmarks/methodology
benchmarks/representative_nirs_pca
benchmarks/cuda_diagnostic
datasets_kernel_reuse_inventory
diagnostics_reuse
landing/dashboard
dashboard_contract
integration_boundaries
bibliography
methods/index
bindings/python
bindings/r
bindings/matlab
bindings/js
parity/methodology
parity/tolerances
parity/estimator_roles_coverage
parity/beads_solver_sensitivity
parity/airpls_stopping
parity/missing_aware_nipals_imputation
parity/portable_stack_recipes
parity/preflight_pca_weak_scores
ranking_external_probes/README
dev/index
```

## Method and evidence coverage

The [method index](methods/index.md) links to each catalog entry's scientific
notes and available APIs. The [parity methodology](parity/methodology.md)
explains fixture replay, reference comparisons and binding agreement.

## The nirs4all ecosystem

<!-- RTD slugs are assumed equal to the repo name; edit a :link: URL below if a slug differs at import. -->

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} nirs4all
:link: https://nirs4all.readthedocs.io/en/latest/
Main Python modelling library — pipelines, SpectroDataset, predictions.
:::
:::{grid-item-card} nirs4all-formats
:link: https://nirs4all-formats.readthedocs.io/en/latest/
Rust readers for ~58 NIRS/spectroscopy file formats.
:::
:::{grid-item-card} nirs4all-io
:link: https://nirs4all-io.readthedocs.io/en/latest/
Dataset-assembly bridge → SpectroDataset.
:::
:::{grid-item-card} nirs4all-datasets
:link: https://nirs4all-datasets.readthedocs.io/en/latest/
Curated DOI-pinned NIRS dataset catalog (n4a-datasets).
:::
:::{grid-item-card} nirs4all-core
:link: https://nirs4all-core.readthedocs.io/en/latest/
Canonical portable aggregate distribution (Rust, Python, R, WASM, MATLAB/Octave).
:::
:::{grid-item-card} dag-ml
:link: https://dag-ml.readthedocs.io/en/latest/
Reproducible, OOF/leakage-safe ML coordinator.
:::
:::{grid-item-card} dag-ml-data
:link: https://dag-ml-data.readthedocs.io/en/latest/
Typed sample-aligned multi-source data contracts.
:::
::::
