# Validation protocol

## In short

The validation campaign gives the same inputs to n4m and to the published
implementations of each method, then compares the outputs number by number.

- **What is compared.** The tests pair the paper method or a documented package
  preset with a primary reference and any measured secondary references. The method page names
  each package, its version and the function used.
- **On which data.** Each method runs on several test datasets: simulated
  spectra with known properties, realistic near-infrared designs, and edge
  cases such as constant spectra, ties or missing values. Random procedures use
  recorded random draws, so both sides make the same choices.
- **How it is compared.** Each comparison is made directly, and where possible
  a second time with n4m running in R, Python, Octave or JavaScript with WASM.
  The first check requires agreement within 1e-12 absolute plus 1e-12 relative, or exact equality for discrete outputs such as
  selected wavelengths or classes.
- **Every language.** The same datasets run through every language that can
  call n4m and through each optional faster build, which must give the result
  of the standard C++ build.
- **Explaining differences.** Every remaining difference is investigated. When a
  package departs from the paper, the departure is described and, where
  possible, reproduced by a preset. When the cause is numerical precision, a
  calculation with 50 or more significant digits decides which side is right.
- **Publishing.** Every comparison, including the failed ones, is published
  with its input digest and output differences. Raw datasets stay local.

The rest of the page explains the statuses, then gives the technical details.

(how-verdicts-are-assigned)=
## How statuses are assigned

The primary reference determines the method's status. Each secondary reference
has its own flag, so you can see which package disagrees and why. A comparison
uses the same inputs and checks every output. For a reference value $b$, the
allowed absolute difference is $10^{-12} + 10^{-12}|b|$. Labels, variable
selections and sample partitions must match exactly.

- **Pass** means the primary comparison agrees or independent 50- and
  80-digit controls show that n4m meets all three rounding criteria below.
- **Pass · reference variant** means a package differs from the paper and
  n4m reproduces the package rule with the corresponding settings.
- **Pass · faulty reference** means an independent high-precision calculation
  or a verified optimum supports n4m and shows where the reference is wrong.
- **Original** means there is no independent implementation of the complete
  profile. Tests check the equations or a known solution. A comparison of
  one stage alone cannot establish equivalence of the full method.

The engine has two further statuses, for a difference that this evidence does
not explain and for a failed comparison; no method has either in this
campaign. The {{ campaign_methods }} methods are {{ campaign_pass }} Pass,
{{ campaign_deviates }} Pass · reference variant, {{ campaign_faulty }} Pass · faulty reference
and {{ campaign_original }} Original.

The [Methods verdict engine](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/method_verdict.py)
assigns these statuses after checking qualification coverage. The site reads
that decision from the campaign. See <a href="../divergence-register.html">Reference problems</a>
for package conventions, defects and references that implement another method.

(how-to-read-the-tables)=
## Read the results

A card shows a reference only when an independent published implementation exists.
Independent partial checks can appear beside an Original method. Δ is the
largest difference between n4m and the references that agree with it, for each
comparison mode. When a reference is flagged faulty or variant, a ⚑ line gives
that package's own deviation, and for a variant the difference once the n4m
preset reproduces it. A flagged deviation is never an n4m error. Mismatch
fractions count disagreeing entries, so 0.01 means 1 percent.

Each card and method page gives the number of comparisons in each mode. The
in-language mode is a subset of the native-library mode: some requests cannot be
expressed through a language's SDK (unsupported shapes, metadata or
ordering), and the stress cases where packages fail mostly
run in the native library only. Native-library differences can therefore look
larger than in-language ones.

Open a score to select the comparison mode. Change the mode, implementation, metric
or fixture to update the chart and comparison table together. In the matrix, each
reference has its own column, followed by one column per language and one per
optional build. Hover a mark for the library, version, function and difference;
click it to open the run details.

## Technical details

### Campaign scope

This campaign covers {{ campaign_methods }} methods and {{ campaign_references }} references
on Linux x86-64, in {{ campaign_comparisons }} comparisons, {{ campaign_native_comparisons }} of them in the
native library. The measured source revisions are {{ campaign_revisions }}.
Each comparison records one design and can cover several output fields.

### Direct and in-language comparisons

Two terms appear in the run details. **CLI** (command line) is the direct
comparison: a test program runs n4m's C++ core and the reference on the same
input files. **n4a** names a run inside an SDK pipeline: n4m runs inside the
reference's own language, and the pipeline is saved in the `.n4a` format of
nirs4all.

The column **Where it ran** of the run details tells how each function was
called:

- **Called directly**: the function received the data itself, as in your own
  script. The published packages normally run this way.
- **In a nirs4all pipeline**: the function ran as one step of a nirs4all
  analysis, with its data handling and its sample splits.
- **Not recorded**: an older campaign did not keep this information.

**Direct comparison.** The harness records the portable native output and the
stock implementation on matched inputs, then compares bindings and build variants
against portable C++. The campaign includes partial-output controls, recorded draws
and expected refusals. Internal traces available only through the CLI stay in that mode.

**In-language comparison.** Each SDK runs the operation through its public entry point.
The same-host rule pairs a stock callback with n4m in the SDK of the reference
language. Both arms receive the ordered inputs. The n4m arm receives no expected
outputs. Comparisons cover shared public fields. The authors’ MATLAB VSN code ran
under Octave.

The five host catalogues cover all {{ campaign_methods }} methods. The JavaScript comparisons
execute the pinned stock function and the WebAssembly SDK in the same Chromium
page. The Pascal Kneen–Annegarn control runs in the CLI only. MATLAB `wden`
requires the unavailable Wavelet Toolbox and remains an unmeasured secondary.
The <a href="../divergence-register.html#wasm-controls">WASM controls</a>
identify platform differences. Host coverage is per method and does not imply
a full matrix on every fixture.

### Main and secondary references

There are {{ campaign_primaries }} methods with a primary reference. Wavelet denoising has separate scikit-image and PyWavelets
primary profiles. The latter uses symmetric db4, level two, and soft universal
thresholding with finest-detail MAD divided by 0.6745. Each result applies to
the recorded version, options, inputs and outputs. Defaults follow the paper
where specified. The method pages list the presets for reproducing package rules.

Some primary references compose stock primitives. For example,
the stratified splitter uses scikit-learn binning followed by a stratified
shuffle split. Each composition checks the listed fields on its declared
domain. The AOM calibration profile checks the raw one-stage grid. Its
predictions do not establish parity for the fast or deeper search modes.
A package used only to fit an inner PLS model cannot validate a locally
written outer search such as particle swarm selection.

**Original (no external reference)** describes the {{ campaign_original }} profiles without a qualified
primary. Their checks use native results, analytic controls, invariants and host
evidence. The profile may have a published paper. For example, SCARS checks
stability, folds and elimination with recorded draws. Moment stacking checks
fold-local predictions and the out-of-fold meta-fit. MIR-PLS checks a reverse
calibration slope and fused sparse PLS checks a closed-form shrinkage case.
Secondary checks on individual stages remain separate from this qualification.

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
