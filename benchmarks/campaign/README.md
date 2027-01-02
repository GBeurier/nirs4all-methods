# Methods reference campaign

The CLI measures Methods against the primary and secondary callables in
[`reference_model.json`](../../parity/reference_model.json).
[`discrepancy_register.json`](../../parity/discrepancy_register.json) records
conventions and defects. A reference comparison, a comparison between
references, and parity with a direct binding answer different questions.

## Reproduce the CLI measurements

Use a clean checkout and a local qualification archive with its pinned
interpreters, reference packages, licensed sources and fixture manifests.
The archive is never downloaded by the driver. Set `CAMPAIGN_ARCHIVE`,
`CAMPAIGN_CONDA`, `CAMPAIGN_NODE` and `TMPDIR` to absolute local paths.
The special lanes use the interpreter and R library variables in
`campaign.py`. Check the generated commands before running on a new host.
Install the pinned JavaScript references with `npm ci --ignore-scripts --prefix benchmarks/campaign/javascript`.
For the [authors’ K-OPLS releases](https://sourceforge.net/projects/kopls/files/)
install R kopls 1.1.2 in `N4M_KOPLS_R_LIB` and point `N4M_KOPLS_OCTAVE` at
the extracted `kopls_MATLAB_1.1.0` directory. Both are GPL version 2.
Verify the respective archive SHA-256 digests before use.

- `kopls_1.1.2.tar.gz` has digest `a1fbb9f2a515904abf8520e51e9f9b008afb9790214edd02931c230d08aa2ef1`.
- `kopls_MATLAB_1.1.0.zip` has digest `daa00f13f379ff71a3398c9af17f1c5f8b3a55abbd940994a0731559dee41ea4`.

Use an output directory below the workspace's `.campaign-v2` directory.

```bash
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog" --list
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog"
```

The owner revision identifies the measured library. Changes between it and
the clean driver revision are limited by the campaign path list. The compiled owner and all existing reference declarations remain frozen.
Only new secondaries in the extended lane may be appended. Replay checks
the prior model digest against Git and reconstructs its exact bytes before
allowing a fresh extended lane and assembly. Publication locks the full new
model and register. The catalog evidence directory contains the five per-host
`records.jsonl` files and `evidence-sha.log`. The catalog checks use each
host's direct output and preserve differences from native Rust. The
per-method identity gate can also use an exact same-fixture CLI comparison.
The per-build fixture matrix is retained separately in `coverage.json`.

A refresh requires a new output directory. With `--replay-from "$cli"`,
name each changed lane with `--lane`. The driver verifies hashes, commands,
fixtures, dependencies and owner revision before linking unchanged results.
Keep the source directory for as long as a refreshed campaign uses it.

### Labelled and restored CLI profiles

The extended lane sends the same labelled inputs to the public Python roles
and to separate reference processes. Set `CAMPAIGN_PARTIAL_PYTHON` to Python
3.11.14 with NumPy 1.26.4 and SciPy 1.11.4. The main campaign interpreter
uses SciPy 1.17.1, statsmodels 0.14.6, scikit-posthocs 0.20.0, scikit-learn
1.9.1 and PyWavelets 1.9.0. Include lme4 2.0-1, nlme 3.1-168, sommer 4.5.32,
caret 6.0-94, pls 2.8-5, klaR 1.7-4, rchemo 0.1-4 and prospectr 0.2.8
in `CAMPAIGN_REFERENCE_R_LIBS`.

Seeds 375 and 376 cover complete and incomplete trials. The standard
absolute and relative comparison applies to both. The named R optimizers
can stop at different variance ratios. On these fits only, component,
adjusted mean, standard error and prediction differences outside the
standard budget are warnings up to an absolute difference of 1e-5.
The live tests also check log likelihood per residual degree of freedom
within 1e-7. The CLI keeps the standard budget for likelihood.
ASReml-R printed tables remain separate evidence in the discrepancy register.

## Measure large inputs

On Linux, use the reference environment above and a Python interpreter with
NumPy. Point `N4M_LIB_PATH` at the library to measure. Set `CAMPAIGN_PYTHON`,
`CAMPAIGN_REFERENCE_PYTHONPATH`, `CAMPAIGN_REFERENCE_R_LIBS` and the special
interpreters as in `campaign.py`. The selectors use `N4M_QUALIFICATION_ENVS`
or `N4M_AUSWAHL_PYTHON`. Keep the published sources available locally.

```bash
python benchmarks/campaign/large_data/measure.py --out "$out/large-data.json" \
    --sizes 5000x200 200x2000 --limit 20 --jobs 2
```

Each arm runs in a fresh process with one numerical thread. The JSON reports
the best CPU seconds per call, the actual input width and any changes of
settings or partial comparisons. The limit applies to each arm at each size.
The Python and R reference for AOM-PLS-DA needs two worker slots.
Use `--methods models.regularized.ridge`, `--arms native` or `--sizes 200x200`
for a subset. Repeat the command with the same output to resume. Add
`--retry-errors` to repeat failed calls.

`large_data/results.json` feeds the developer details of the method pages.
Cases where Methods was slower were measured four times and keep the best
time of each side.

## Measure the catalogue

[The host driver](catalog_host.py) runs the same recipes in Rust, Python,
R, Octave and a Chromium page. [The catalogue helpers](catalog/) build the
inputs and check exact agreement with a direct call in each language.
A method with two roles contributes two records. The additional option
checks include the normal law for five augmenters. The driver regenerates
the inventory from the Methods crosswalk and the loaded library manifest.
Use the Methods revision of the installed products to render the crosswalk.
The driver rejects a change of ABI, method IDs or roles.

Set `CAMPAIGN_SDK_ENV` to a local script selecting the frozen installed
SDKs. Set `SDKPY` to their Python interpreter, `CT` to the directory holding
`examples/catalog_runner`, and `B` to a new evidence directory. Set
`SDK_SRC` to the parent of the source checkouts and `CORE` to its
`nirs4all-core` directory. Put the installed R libraries on `R_LIBS` and
the two Octave bindings on `OCTAVE_PATH`. Set `PRODUCTS` to the build
directory containing `node/client/node_modules`. The offline page loads
`nirs4all` and `@nirs4all/methods` there. Use a Python interpreter with
Playwright for that host. The catalogue needs no SDK test directories on
`PYTHONPATH`.

From the Methods checkout, after loading that environment, run the following
commands. Point `N4M_LIB_PATH`, `N4M_LIBRARY_PATH` and `NIRS4ALL_METHODS_LIB`
at the same native library. Set `N4M_EXPECTED_LIBRARY_SHA256` to its digest.
Python passes the catalogue record to `nirs4all.command("run", …)` to retain
the feature names, wavelength axis and fold IDs together.

```bash
runner="$CT/examples/catalog_runner"
catalog=$B
mkdir -p "$B"
"$runner" --manifest > "$B/manifest.json"
python catalog/scripts/render_profile_crosswalk.py --output "$B/crosswalk.json"
for sdk in rust python r octave wasm; do
    interpreter=python
    output=$sdk
    if [ "$sdk" = python ]; then interpreter=$SDKPY; output=python-final; fi
    "$interpreter" benchmarks/campaign/catalog_host.py "$B/crosswalk.json" \
        "$runner" "$B/$output" --sdk "$sdk" || exit 1
done
(cd "$B" && sha256sum */records.jsonl > evidence-sha.log)
```

For a short check, use a separate output directory and append
`--methods models.regularized.ridge preprocessing.scatter.snv` to the
host command. Only full runs write the supplementary checks and index.

## Measure through the SDKs

Use `run_sdk.sh` with the CLI environment, the same `CAMPAIGN_SDK_ENV`
and the catalogue evidence in `B`.

```bash
printf '%s\n' "$owner" > "$sdk/owner"
python benchmarks/campaign/cohort.py "$catalog" "$owner" "$sdk/catalog.json.gz"
benchmarks/campaign/run_sdk.sh "$cli" "$sdk" --all
python benchmarks/campaign/project_sdk.py "$sdk" "$owner" --cli "$cli"
python benchmarks/campaign/publish.py "$cli" "$sdk" "$destination"
```

Replace `--all` with individual stock lane names to refresh those inputs.
Use `SDK_ONLY=1` to replay existing SDK requests. The reference runs in its
pinned environment. The SDK worker receives operands and ordered identities
without reference values. It executes the public SDK entry point in the
language of the reference. The held-out regressor probe predicts from the
refit. Recorded draws for resampling must match the candidate, ordered fit
population and fold. Input or identity mismatches refuse a comparison.

In these lanes the SDK runs `n4m` and the reference runs directly, in the
same language. The site reads `mode: sdk` for both. The field `executed_in`
of each run is `sdk` or `direct` and says where it ran.

### Both implementations in the pipeline

`host_nodes.json` lists the references of `parity/reference_model.json` that a
third-party controller of the SDK of their language can host. The
`host-controllers` lane gives four runs for each on the same operands: `n4m`
and the reference, each called directly and inside a public `nirs4all.run`.
It needs the installed SDK only.

```bash
CAMPAIGN_SDK_ENV=env.sh benchmarks/campaign/run_sdk.sh host-controllers "$out/host.json"
CAMPAIGN_SDK_ENV=env.sh benchmarks/campaign/run_sdk.sh host-controllers "$out/quick.json" \
    --methods models.regularized.ridge filters.correlation
```

`n4m` holds the `n4m` parameters and `nodes` the library classes, where
`$name` takes the value of the `n4m` parameter `name`. A pipeline returns
predictions, so the same Methods ridge follows a transform in all four runs.
Three folds and held-out rows answer two separate questions:

* `direct = pipeline`: the same code must give the same bits. The operands
  are multiples of 2^-12, which float32 holds exactly, and a first step
  returns float64. A difference is a defect of the pipeline or controller.
* `n4m = reference`: the equivalence budget of the model applies to the
  predictions. For a transform, `spectra` also scores the transformed
  spectra, with the conditioning budget when the model declares one. No
  recorded draw enters a pipeline: references that need them are unscored.

`publish.py` reads `nodes-python.json` and `nodes-r.json` next to the catalogue. The
run details of each method show the judgements, not the outputs.

`--rscript "$CAMPAIGN_CONDA/bin/Rscript"` runs the R pairs instead, with the
installed R packages on `R_LIBS`. The reference is an expression in
`nirs4all_controller(fit, predict)`, where the `n4m` parameters are variables.
One `nirs4all_run` gives the predictions of the three folds, and its final model
predicts the held-out rows, for `n4m` as for the reference.

The options of `benchmarks/cross_binding` that call an SDK (`sdk`, `sdk_recipe`) belong to
the qualification of December 2026, with the packages of that date. The campaign uses
the direct calls of these drivers only: the lanes above measure the SDKs.

Check `pairs/*.errors` and `unscored.json` before interpreting coverage.
An omitted field is outside the measured SDK comparison. JavaScript runs
in the Chromium page that executes the WASM SDK. The CLI uses Node with
the same package lock. Run `python benchmarks/campaign/javascript_precision.py`
to check the two-component PLS predictions in the Krylov subspace.

Only publish compressed projections and their SHA-256 manifest. The
campaign is a candidate while a required comparison or identity check
is missing. Never substitute catalogue binding parity for an external
scientific verdict. Preserve the licenses of the original sources and
keep the raw outputs, datasets and work directories local.

For additional direct WASM evidence, use the same Playwright browser,
Rust runner and JavaScript entry as in the catalogue.

```bash
entry=benchmarks/campaign/catalog/catalog_wasm.mjs
python benchmarks/campaign/host_transfer.py "$runner" "$entry" "$catalog" \
    "$sdk/catalog.json.gz" "$sdk/transfer.jsonl"
```

Repeat the cohort check with `--transfer "$sdk/transfer.jsonl"` and supply
the same option to the CLI assembler. This records every attempted design.
A match only establishes identity for the measured inputs. For Octave
selectors the restored N4ME step exposes selected indices. Intermediate
fit traces are explicitly excluded from that host projection.


## Interpret the projections

The supplemental profiles derive channel subsets, responses, losses or
partitions from the qualification suite's latent reflectance spectra.
The same in-memory callback produces a CLI observation and the reference
input to the language-matched run. The SDK runs in a separate process.
Partial checks name the outputs shared by both public APIs.

* OnPLS uses joint scores, with component signs oriented by the largest
  absolute entry. The CLI additionally measures block reconstruction.
* WVC uses the support of the largest final scores. MC-UVE ranks absolute
  reliability for the top-k operation while the CLI also compares the
  signed order reported by libPLS.
* Linear regression slopes are obtained from predictions on the zero row
  and the coordinate basis. At rank one, the normalized slope is the
  continuum direction up to sign. No higher rank uses this projection.
* Missing-aware NIPALS has a complete-observation profile on the finite
  JSON route. The CLI exercises the non-finite observations.
* The catalog orders some training identities lexically. When necessary
  the transport attaches an ordinal and decodes each returned ID through
  the inverse map. The original arrays stay in order.

The manifest names one combined campaign, a companion for each shipped
SDK, and a register projection. Each companion carries the campaign hash,
direct catalog measurements and external comparisons for that language.
A candidate with `complete: false` must not replace a qualified default campaign.

## Read the owner verdicts

The combined export checks fixture coverage, the five hosts and the native
controls before assigning a scientific status. The primary determines the
method verdict. Each secondary carries a separate result. The reporting
budget is elementwise absolute plus relative error, both at 1e-12, and exact
agreement on discrete outputs. The broader qualification budgets are kept
in each cell for diagnosis. A package variant needs a matching profile across
the tested fixtures. A faulty reference needs an independent control.
Original methods require their named equation tests. References for other
methods remain in the register, which also records profile reassignments.

Rounding review is automatic for registered conditioning evidence.
Run the following from the repository root with the archived CLI and SDK
observations, a fresh VSN replay and the campaign Python environment
(including mpmath, SciPy, PyWavelets and PyTorch).

```sh
python benchmarks/campaign/qualify_rounding.py CLI SDK REFRESH controls.json
python benchmarks/campaign/publish.py CLI SDK_EXPORT OUT --refresh REFRESH
(cd OUT && sha256sum --check SHA256SUMS)
```

Review the controls and record them in the matching discrepancy assessments
before publication. Each proof binds the scenario and fixture to all CLI
and SDK output digests and measured differences. The engine requires matched
50- and 80-digit controls, backward error at most 10 machine epsilons,
forward error at most 8 times the condition estimate times machine epsilon
and at most twice the reference error. The raw comparison stays visible.
A reference outside its forward bound and less accurate than a qualifying
native result is flagged as faulty on an out-of-tolerance comparison.

The `composed` lane uses independent stock operations selected by the
reference model. The nine spectral profiles reuse the archived recipes.
Their provenance distinguishes component checks from published
implementations of a complete algorithm. Only the named outputs and
tested options are covered, including column signs canonicalized for
the latent spectral encoding and unordered randomization supports.

The CLI and SDK counters in `reference-problems.json.gz` are per output
comparison. A secondary disagreement remains visible even when the
primary passes. Only an exact, witnessed attribution changes the
classification of an out-of-budget primary.

To inspect a sealed local export in the documentation build, set
`N4M_ANCHORED_CAMPAIGN` to the absolute path of the exported
`anchored-campaign.json.gz`. Keep all six companions in the same
directory. The method panels show same-language SDK results when the
campaign provides those receipts. The historical default stays separate.

Use the browser cache belonging to the Playwright interpreter for the
WASM SDK lane. If the stock interpreter uses an isolated XDG cache, set
`PLAYWRIGHT_BROWSERS_PATH` explicitly in the SDK environment.

Selector SDK transforms expose feature IDs in source column order. Compare
these IDs exactly with the selected stock columns in the same order, retaining
cardinality and rejecting duplicates. A transform cannot attest the order
of a ranking by score. The CLI comparison keeps the native ranked fields.
