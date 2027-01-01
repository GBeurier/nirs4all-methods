# Methods documentation

nirs4all Methods is one reference source for spectroscopy and chemometrics
methods. Each method follows its paper, is checked against the published
implementations that scientists already use, and is available in many
programming languages from the same validated core. Read the pages below in
order for a first visit.

1. [What nirs4all Methods is, and why](intro/overview.md): what this means for
   your results, and the difference between a language binding and a full SDK.
2. [Get started](intro/getting_started.md): install for your language and run a
   first calibration on spectra.
3. [How we validate scientifically](intro/concepts.md): paper defaults,
   references, agreement, package presets and the method statuses.
4. [Protocol](benchmarks/protocol.md): how the validation campaign is run.
5. [What is new in Methods 1.11](intro/whats_new.md): new classifiers, new
   default settings and corrected methods.
6. [Catalogue](methods/index.md): choose a method by analytical task and open
   its page. The <a href="index.html">campaign catalogue</a>, the
   <a href="validation.html">matrix</a> and the
   <a href="divergence-register.html">Reference problems</a> show the results.

The [bibliography](bibliography.md) gives the references of the methods and the
citation of the software.

## For developers and API reference

The [developer documentation](developer.md) covers the programming interface of
each language, the C library and its stability rules, fitted-model formats,
architecture and the contributor workflow. The
[coding agent instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/AGENT_OPERATIONS.md)
describe the same workflow for automated contributors.

```{toctree}
:hidden:
:caption: Start here
:maxdepth: 2

intro/overview
intro/getting_started
intro/concepts
benchmarks/protocol
intro/whats_new
methods/index
bibliography
```

```{toctree}
:hidden:
:caption: For developers and API reference
:maxdepth: 2

developer
```

## The nirs4all ecosystem

<!-- RTD slugs are assumed equal to the repo name; edit a :link: URL below if a slug differs at import. -->

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} nirs4all
:link: https://nirs4all.readthedocs.io/en/latest/
The main Python framework: datasets, modelling pipelines and predictions.
:::
:::{grid-item-card} nirs4all-formats
:link: https://nirs4all-formats.readthedocs.io/en/latest/
Readers for about 58 spectrometer and spectroscopy file formats.
:::
:::{grid-item-card} nirs4all-io
:link: https://nirs4all-io.readthedocs.io/en/latest/
Assembles spectra, reference values and metadata into a dataset.
:::
:::{grid-item-card} nirs4all-datasets
:link: https://nirs4all-datasets.readthedocs.io/en/latest/
A curated catalogue of published NIRS datasets, each with its DOI.
:::
:::{grid-item-card} nirs4all-core
:link: https://nirs4all-core.readthedocs.io/en/latest/
The shared core of the nirs4all SDKs, for Rust, Python, R, JavaScript and MATLAB or Octave.
:::
:::{grid-item-card} dag-ml
:link: https://dag-ml.readthedocs.io/en/latest/
Runs model training, cross-validation and selection reproducibly, without data leakage.
:::
:::{grid-item-card} dag-ml-data
:link: https://dag-ml-data.readthedocs.io/en/latest/
Keeps samples aligned across several data sources, such as spectra and reference values.
:::
::::
