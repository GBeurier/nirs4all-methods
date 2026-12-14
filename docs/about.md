# Methods documentation

Use nirs4all Methods for spectral preprocessing, calibration, validation and
interpretation from Python, R, MATLAB or Octave, JavaScript, Rust and C.

**Defaults follow the paper** where it specifies the procedure. Select a named
preset to apply the conventions of a published package. The parameter tables
show fixed rules and overridable defaults. See the [estimator role contract](abi/estimator_roles.md)
for option resolution and refusals.

- [Get started](intro/getting_started.md) with installation and your first calibration.
- [Core concepts](intro/concepts.md) describes inputs, fitted state and method roles.
- [Methods catalogue](methods/index.md) helps you choose by analytical task.
- [Validation protocol](benchmarks/protocol.md) explains the evidence on method pages.
- <a href="divergence-register.html">Reference problems</a> records implementation differences and compatibility options.
- [Developer documentation](developer.md) and [Coding agent instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/AGENT_OPERATIONS.md) cover contributions and verification.
- [Bibliography](bibliography.md) collects method papers and software citations.

```{toctree}
:hidden:
:maxdepth: 2

intro/getting_started
intro/concepts
intro/overview
methods/index
benchmarks/protocol
bibliography
developer
```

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
