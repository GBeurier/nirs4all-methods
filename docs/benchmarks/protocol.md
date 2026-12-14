# Validation protocol

The Methods 1.7.0 campaign (MF2b, ABI 2.29.0) covers 269 methods on Linux x86-64.
The measured owner revision is `bf15b19e8`. The 4,901 scopes comprise 2,940 CLI scopes,
63 supplemental CLI scopes and 1,898 scored SDK scopes. Several scopes can share
an input and each may test several output fields.

## CLI and n4a

**Phase 1 · standalone CLI.** The harness records the portable native output and the
stock implementation on matched inputs, then compares bindings and build variants
against portable C++. The campaign includes partial-output controls, recorded draws
and expected refusals. Internal traces available only through the CLI stay in that mode.

**Phase 2 · in-n4a.** Each SDK runs the operation through its public entry point.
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

## Primary and secondary references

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

## How verdicts are assigned

- **Fail** follows any failed binding or build check, or any failed primary cell
  without an applicable independent witness. An explanatory link alone cannot qualify it.
- **Insufficient evidence** applies below two scored clean primary fixtures,
  including at least one realistic NIRS case. A fixture is counted by mode and input
  digest. Clean means all scored primary fields pass or carry justified warnings.
  Probe fixtures and measurement-only rows are excluded.
- **Warning** takes precedence over a documented pass. VCA and lme4 retain bounded
  optimizer warnings. A near-equal likelihood can hide different variance scores.
- **Pass with witnessed discrepancy** requires the clean minimum and an explanation
  for every failed primary cell. The register must match the reference, mode,
  scenario, digest, metric and validation rule. A second published implementation
  or a control of at least 50 significant digits must corroborate the native result
  within budget. The failed cell and its delta remain visible.
- **Pass** records successful qualification with the required coverage. Missing
  required coverage is a **coverage gap**. Secondary differences never decide a verdict.

The [verdict implementation](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/method_verdict.py)
gives 257 passes, 10 passes with witnessed discrepancy and two warnings. The
<a href="../divergence-register.html">reference problems</a> include 63 documented
primary cells and 307 secondary discrepancies, including 21 witnessed secondary cells.

(how-to-read-the-tables)=
## Read the results

A card uses the declared headline primary or a labelled secondary control when
there is no primary. Δ is the mean for the named output and metric. Relative RMS
is RMS of the difference divided by reference RMS. Mismatch fractions count
disagreeing entries. The display uses fractions, so 0.01 means 1 percent.
Near-zero references with undefined relative error are excluded from that mean.
The recorded absolute difference remains available. The acceptance score uses
the worst budget ratio. An average can hide a single failure.

Open a score to select CLI or n4a. Change the mode, implementation, metric or fixture
to update the chart and comparison table together. The five-SDK table shows
absolute catalogue times separately from the external reference comparisons.
The matrix shows CLI then n4a in the reference columns. Each mark retains the
raw result and links to the run details.

### What the clocks measure

Card ratios are geometric means of reference time divided by n4m time on matched
pairs for the displayed reference. The CLI receipts contain 1,027 pairs
across 248 methods. The 775 adapter pairs use one warm-up and five timed
observations with the same fixture and both output hashes verified.
Adapter clocks include costs such as conversion, process startup or
output capture where the route requires them. The other clocks use the
specialized measurement routes recorded in each receipt. Nine of those
show absolute calls only because of pair-confusion overhead in adjusted
Rand or per-spectrum pandas work in splice correction. The separate
adapter ratios for these methods include those costs.

The conditional SHAP secondary uses stochastic estimates. Its repeated
outputs changed, so it has no matched CLI timing. The interventional
primary supplies the card ratio. A dash on a card means that no qualified
comparator is available.

SDK operator and pipeline clocks are single paired observations. Operator time can
include conversion, loading, setup or calibration. Pipeline time can also include
process overhead and direct replay. Treat ratios as observations on this host.
They do not estimate normalized throughput.

## Numerical acceptance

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
