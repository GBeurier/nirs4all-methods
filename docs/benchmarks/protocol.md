# Validation protocol

## In short

The published study compares matched inputs, parameters and output fields
at the revisions listed under [campaign scope](#campaign-scope). These are
archived measurements. The [changelog](https://github.com/GBeurier/nirs4all-methods/blob/main/CHANGELOG.md)
lists subsequent changes, including changes to defaults and fitted state.

The study uses simulated spectra, realistic near-infrared designs and edge
cases such as ties and missing values. Some stochastic comparisons replay
recorded draws. Check the recorded inputs before interpreting agreement
between two random procedures. A common seed alone need not produce the same draws.

The campaign first checks the outputs and coverage, then assigns a status to
each reference. For ordinary binary64 arrays the initial tolerance is
`1e-12 + 1e-10 × |reference|`. The publication test below is stricter.

(how-verdicts-are-assigned)=
## How statuses are assigned

A method with a primary reference needs at least two scored cases, including
at least one realistic case. The count uses distinct pairs of execution mode
and fixture digest. A case counts only if all scored primary comparisons pass
or carry justified warnings. Deliberate probes of a registered discrepancy
do not count. An unexplained primary failure or a failed required binding or
build comparison prevents a pass.

For each ordinary numerical reference comparison, the publication test
requires $|a-b| \le 10^{-12} + 10^{-12}|b|$ at every finite coordinate,
where $b$ is the reference value. Exact and bitwise tests retain their
own rules. A declared comparator without this elementwise result must pass
its own test and report zero difference to establish direct agreement.

After coverage checks, the least favourable primary status determines the
method status. The validation matrix calls a reference variant “matched
settings” and an independent check a “numerical control”. Secondary references have separate results.

- **Pass** means direct agreement or rounding supported by the independent
  controls described below.
- **Pass · reference variant** (matched settings) means the comparison
  reproduces a documented convention. Every differing case must have a
  successful replay. When full replay is required, this includes cases that
  already agreed. Only declared differences in support size or the handling
  of an undefined index can qualify a structural mismatch this way.
- **Pass · faulty reference** (numerical control in the matrix) means an
  independent check supports n4m on the recorded discrepancy. Consult
  Reference problems for the mechanism and its practical effect.
- **Original** means there is no qualified independent primary for the
  complete profile. Checks can use equations, known solutions or invariants.
  A comparison of one stage alone cannot establish equivalence of the full method.

The engine has two further statuses, for a difference that this evidence does
not explain and for a failed comparison; no method has either in this
campaign. The {{ campaign_methods }} methods are {{ campaign_pass }} Pass,
{{ campaign_deviates }} Pass · reference variant, {{ campaign_faulty }} Pass · faulty reference
and {{ campaign_original }} Original.

The [status calculation](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/cross_binding/method_verdict.py)
assigns these statuses after checking qualification coverage. The site reads
that decision from the campaign. See <a href="../divergence-register.html">Reference problems</a>
for package conventions, defects and references that implement another method.

(how-to-read-the-tables)=
## Read the results

For each mode, Δ is the largest reported difference among primary and
secondary references classified as passing. Measurement-only rows are excluded.
The difference is normally the maximum absolute error in output units.
When a mismatch fraction is shown, 0.01 means 1 percent of entries differ.
A card can combine fields with different units. Inspect the metric and its
tolerance in the run details before interpreting the magnitude.

The ⚑ symbol marks separate reference differences above `1e-12`. The tooltip
can also show the largest difference after applying a preset, across the
available replays for that method and reference. Open **?** for the explanation.
The two modes can include different cases and therefore have different maxima.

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
Each comparison counted here is one recorded test case, which can include
several output fields and pairs of implementations.

(cli-and-n4a)=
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

**Direct comparison.** The test program records the portable native output and the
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
the recorded version, options, inputs and outputs. Check the settings recorded for each comparison. The method pages list the presets for reproducing package rules.

Some primary references compose stock primitives. For example,
the stratified splitter uses scikit-learn binning followed by a stratified
shuffle split. Each composition checks the listed fields on its declared
domain. The AOM calibration profile checks the raw one-stage grid. Its
predictions do not establish parity for the fast or deeper search modes.
A package used only to fit an inner PLS model cannot validate a locally
written outer search such as particle swarm selection.

**Original** describes the {{ campaign_original }} profiles without a qualified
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

(speed-on-large-data)=
### Speed on large data

The developer details of a method page give the speed of n4m relative to a
published package on two simulated sets of spectra: 5,000 samples with 200
variables, and 200 samples with 2,000 variables. Each run uses one core, and
both sides receive the same data and comparable settings. The computer was
busy with other work, so the figures are rounded and only indicative. They do
not enter the validation statuses.

The [measurement program](https://github.com/GBeurier/nirs4all-methods/tree/main/benchmarks/campaign/large_data)
contains the data, the settings and the raw results.

### Reproduce a comparison

Start with the <a href="../_static/anchored-campaign/measurements.json.gz">campaign measurements</a>
and <a href="../_static/anchored-campaign/reference-problems.json.gz">problem projection</a>.
Select a method, mode, scenario and fixture SHA-256. Match parameters, draw order,
input scope and output identity before comparing numbers.
The [campaign drivers](https://github.com/GBeurier/nirs4all-methods/tree/main/benchmarks/campaign)
record the commands and input contracts for each phase.
