# Validation protocol

## In short

The validation campaign gives the same inputs to n4m and to the published
implementations of each method, then compares the outputs number by number.

- **What is compared.** For each method, n4m with its paper defaults is
  compared with every published package that implements the method: a main
  reference and, where they exist, secondary references. The method page names
  each package, its version and the function used.
- **On which data.** Each method runs on several test datasets: simulated
  spectra with known properties, realistic near-infrared designs, and edge
  cases such as constant spectra, ties or missing values. Random procedures use
  recorded random draws, so both sides make the same choices.
- **How it is compared.** Each comparison is made directly, and where possible
  a second time with n4m running inside the package's own language (R, Python
  or Octave), so both sides read exactly the same data. Results agree when they
  differ by at most 1e-12, or are identical for discrete outputs such as
  selected wavelengths or classes.
- **Every language.** The same datasets run through every language that can
  call n4m and through each optional faster build, which must give the result
  of the standard C++ build.
- **Explaining differences.** Every remaining difference is investigated. When a
  package departs from the paper, the departure is described and, where
  possible, reproduced by a preset. When the cause is numerical precision, a
  calculation with 50 or more significant digits decides which side is right.
- **Publishing.** Every comparison, including the failed ones, is published
  with its data, so anyone can check or reproduce it.

The rest of the page explains the statuses, then gives the technical details.

(how-verdicts-are-assigned)=
## How statuses are assigned

Every method shows one of four statuses. The same rule gives the status on the
catalogue, the matrix, the method pages and the reference problems page. The rule
considers every published reference of a method, main and secondary, in both
comparison modes: a direct comparison with the standard C++ build, and n4m running
inside the reference’s own language. Comparisons with n4m or the nirs4all SDK
itself, and out-of-domain probes, do not count.

A reference **agrees** with n4m when the largest difference is at most 1e-12, in
absolute or relative terms. Discrete outputs, such as selected variables, classes,
clusters or splits, must be identical.

- **Pass**: n4m, with its paper defaults, agrees with every published reference.
- **Pass, reference deviates**: n4m follows the paper. At least one package departs
  from the paper for a documented reason, and an n4m package preset reproduces that
  package exactly. The method’s note names the difference and the preset.
- **Warning**: a difference larger than 1e-12 remains that n4m does not reproduce
  exactly. Typical causes are a reference proven inaccurate by a high-precision
  control, an optimizer that stops before the optimum, or rounding that grows with
  the number of iterations. The method’s note gives the size of the difference,
  its cause and which side is right.
- **Fail**: a difference that nothing explains.

A method whose largest displayed difference exceeds 1e-12 therefore never shows a
plain Pass. A language binding or an optional build that differs from the standard
C++ build also lowers the status. The current campaign gives 235 Pass, 3 Pass with
a deviating reference, 31 Warning and no Fail.
The [site rule](https://github.com/GBeurier/nirs4all-methods/blob/main/docs/_extras/method_status.py)
is the written form of these definitions. The
<a href="../divergence-register.html">reference problems</a> page lists the
unexplained differences and, separately, the documented choices of each package.

(how-to-read-the-tables)=
## Read the results

A card shows a reference only when an independent published implementation exists.
Original methods, and comparisons with n4m or the nirs4all SDK itself, show no
reference or difference. Δ is the largest difference with any published reference,
for the named output. Relative RMS is the RMS of the difference divided by the
reference RMS. Mismatch fractions count disagreeing entries, so 0.01 means 1 percent.

Open a score to select the comparison mode. Change the mode, implementation, metric
or fixture to update the chart and comparison table together. In the matrix, each
reference has its own column, followed by one column per language and one per
optional build. Hover a mark for the library, version, function and difference;
click it to open the run details.

## Technical details

### Campaign scope

The Methods 1.7.0 campaign (MF2b, ABI 2.29.0) covers 269 methods on Linux x86-64.
The measured owner revision is `bf15b19e8`. The 4,901 scopes comprise 2,940 CLI scopes,
63 supplemental CLI scopes and 1,898 scored SDK scopes. Several scopes can share
an input and each may test several output fields.

### Direct and in-language comparisons

Two terms appear in the run details. **CLI** (command line) is the direct
comparison: a test program runs n4m's C++ core and the reference on the same
input files. **n4a** names a run inside an SDK pipeline: n4m runs inside the
reference's own language, and the pipeline is saved in the `.n4a` format of
nirs4all.

**Direct comparison.** The harness records the portable native output and the
stock implementation on matched inputs, then compares bindings and build variants
against portable C++. The campaign includes partial-output controls, recorded draws
and expected refusals. Internal traces available only through the CLI stay in that mode.

**In-language comparison.** Each SDK runs the operation through its public entry point.
The same-host rule pairs a stock callback with n4m in the SDK of the reference
language. Both arms receive the ordered inputs. The n4m arm receives no expected
outputs. Comparisons cover shared public fields. The authors’ MATLAB VSN code ran
under Octave.

| SDK | Reference pairs | Scored scopes | Direct vs SDK checks passed |
|---|---:|---:|---:|
| Rust/Core | 0 | 0 | 275 |
| Python | 195 | 964 | 275 |
| R | 113 | 780 | 275 |
| WASM | 0 | 0 | 275 |
| Octave | 21 | 154 | 275 |

The five host catalogues exercise 275 roles across the 269 methods. Rust/Core and WASM
have no stock comparator in their language. Two Pascal Kneen–Annegarn listings run
in CLI only. MATLAB `wden` needs the unavailable Wavelet Toolbox and remains an
unmeasured secondary. The campaign excludes 56 unscored SDK requests, including
unsupported sample counts and a singular airPLS probe. Coverage is per method.
It does not imply a full host matrix on every fixture.

Python, R and Octave agree with Rust on all 275 direct outputs. WASM matches 259
digests. The host gate uses other exact direct observations where available.
Eight operations use measured numerical limits across the catalogue, band spectra
and dyadic transfers. See the <a href="../divergence-register.html#wasm-controls">WASM controls</a>
for the libm differences, errors and limits. Metadata and discrete choices stay exact.

### Main and secondary references

The model declares 211 primary and 121 secondary pairs. There are 210 methods
with a primary. Wavelet denoising has separate scikit-image and PyWavelets
primary profiles. The latter uses symmetric db4, level two, and soft universal
thresholding with finest-detail MAD divided by 0.6745. Each result applies to
the recorded version, options, inputs and outputs. Defaults follow the paper
where specified. The method pages list the presets for reproducing package rules.

For 43 methods the primary reference composes stock primitives. For example,
the stratified splitter uses scikit-learn binning followed by a stratified
shuffle split. Each composition checks the listed fields on its declared
domain. The AOM calibration profile checks the raw one-stage grid. Its
predictions do not establish parity for the fast or deeper search modes.
A package used only to fit an inner PLS model cannot validate a locally
written outer search such as particle swarm selection.

**Original (no external reference)** describes the 59 profiles without a qualified
primary. Their checks use native results, analytic controls, invariants and host
evidence. The profile may have a published paper. For example, SCARS checks
stability, folds and elimination with recorded draws. Moment stacking checks
fold-local predictions and the out-of-fold meta-fit. MIR-PLS checks a reverse
calibration slope and fused sparse PLS checks a closed-form shrinkage case.
For 38 profiles a secondary control supplies a descriptive comparison.

### Numerical acceptance

```{include} methodology.md
:start-line: 1
```

### Reproduce a comparison

Start with the <a href="../_static/anchored-campaign/measurements.json.gz">campaign measurements</a>
and <a href="../_static/anchored-campaign/reference-problems.json.gz">problem projection</a>.
Select a method, mode, scenario and fixture SHA-256. Match parameters, draw order,
input scope and output identity before comparing numbers.
The [campaign drivers](https://github.com/GBeurier/nirs4all-methods/tree/main/benchmarks/campaign)
record the commands and input contracts for each phase.
