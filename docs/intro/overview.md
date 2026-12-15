# What nirs4all Methods is, and why

nirs4all Methods is one reference source for spectroscopy and chemometrics
methods: preprocessing, calibration, classification, variable selection,
sample splitting, diagnostics and data augmentation. It rests on three
commitments.

**Each method follows its paper.** The defaults are the ones the original
publication describes. When a widely used package does something else, the
difference is recorded, explained and available as a named option.

**Each method is checked against the published implementations.** The same
inputs are given to n4m and to the packages that chemometricians already use,
in R, Python and MATLAB, and the results must agree within 1e-12, about
twelve significant digits. The outcome of every comparison is public, method by method.

**Each method is available in many programming languages from the same
validated core.** The numerical work is written once, in C++, and every
language calls that same code. A result checked once is therefore the same
result in every language.

## What this means for your work

- **The same result whatever the language.** A model calibrated in R and
  applied in Python, or a preprocessing chain shared between a laboratory
  script and a web application, gives identical numbers. The campaign checks
  this for every method in Rust, Python, R, JavaScript and GNU Octave.
- **Known differences with the packages you already use.** If your previous
  results came from pls, prospectr, scikit-learn, pybaselines or another
  package, the method page and the
  <a href="../divergence-register.html">Reference problems</a> page tell you
  whether that package agrees with the paper and, if not, how n4m can
  reproduce it.
- **Reproducibility.** Defaults are stable and documented, random procedures
  take an explicit seed, and a fitted model can be exported in a documented,
  versioned format.

## Language bindings and SDKs

These are two different things.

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
2. [How we validate](concepts.md): what "Pass", "faulty reference",
   "reference variant" and "Original" mean, and how the comparisons are made.
3. [Protocol](../benchmarks/protocol.md): how the validation campaign is run.
4. [Catalogue](../methods/index.md): choose a method by analytical task and
   read its page.
