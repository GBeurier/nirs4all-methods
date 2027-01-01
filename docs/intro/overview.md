# What nirs4all Methods provides

The library implements preprocessing, calibration, classification,
variable selection, sample splitting, diagnostics and data augmentation
for spectroscopy and chemometrics.

## What this means for your work

- **Compare implementations.** The method pages describe the algorithm,
  defaults and references. When a package makes a different choice, look
  for a preset and check the measured difference on the relevant inputs.
- **Compare languages.** Python, R, MATLAB or GNU Octave, JavaScript with
  WebAssembly and Rust call a common native core. The
  <a href="../validation.html">matrix</a> shows the operations tested
  on each host. Agreement within tolerance can include rounding differences.
- **Repeat an analysis.** Keep the software version, parameters, inputs,
  sample order, splits and random seeds. Check the
  [state format](../architecture/inputs_and_state.md) before transferring a fit.

## Language bindings and SDKs

- A **language binding** makes the methods directly callable from a language:
  you pass a matrix of spectra and receive the result. Methods has bindings for
  Python, R, MATLAB and GNU Octave, JavaScript (in the browser, through
  WebAssembly), Rust and C.
- A **software development kit (SDK)** is the full nirs4all framework for a
  language: datasets, pipelines, cross-validation, model selection and saved
  experiments, built on these methods. Some languages with a binding also have
  an SDK; others have the binding only, and new languages may be added either
  way.

You do not need an SDK to use a method: the binding is enough for a script or
an analysis. Choose an SDK when you want complete, reproducible modelling
pipelines.

## Where to go next

1. [Get started](getting_started.md): install for your language and run a
   first calibration on spectra.
2. [How we validate](concepts.md): how the comparisons are made and what the status labels mean.
3. [Protocol](../benchmarks/protocol.md): how the validation campaign is run.
4. [Catalogue](../methods/index.md): choose a method by analytical task and
   read its page.
