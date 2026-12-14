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
Use an output directory below the workspace's `.campaign-v2` directory.

```bash
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog" --list
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog"
```

The owner revision identifies the measured library. Changes between it and
the clean driver revision may only touch this directory, the direct R qualification driver and the discrepancy
register. The catalog evidence directory contains the five per-host
`records.jsonl` files and `evidence-sha.log`. The catalog checks use each
host's direct output and preserve differences from native Rust. The
per-method identity gate can also use an exact same-fixture CLI comparison.
The per-build fixture matrix is retained separately in `coverage.json`.

A refresh requires a new output directory. With `--replay-from "$cli"`,
name each changed lane with `--lane`. The driver verifies hashes, commands,
fixtures, dependencies and owner revision before linking unchanged results.
Keep the source directory for as long as a refreshed campaign uses it.

## Measure through the SDKs

Use `run_sdk.sh` with the CLI environment and `CAMPAIGN_SDK_ENV` pointing
to a local script selecting the frozen installed SDKs. That script must set
`SDKPY` (Python interpreter), `CORE` and `RS` (Core and R sources), `CT`
(the directory containing `examples/catalog_runner`), and `B` (catalog
evidence including `manifest.json`). Put the installed Python and Core
catalog runners on its `PYTHONPATH`, the installed R libraries on
`R_LIBS`, and the two Octave bindings on `OCTAVE_PATH`. Use the same
native Methods library as the catalog measurement.

```bash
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

The local artifacts include reference outputs, SDK requests, timing
boundaries, SDK results, refused requests and unscored outputs. Check
`pairs/*.errors` and `unscored.json` before interpreting coverage. Timings
include adapter costs according to their recorded boundaries. A stock
process wall clock and a native SDK call do not establish an operator
speedup. An omitted reference field is outside the measured SDK comparison.

Only publish compressed projections and their SHA-256 manifest. The
campaign is a candidate while a required comparison or identity check
is missing. Never substitute catalogue binding parity for an external
scientific verdict. Preserve the licenses of the original sources and
keep the raw outputs, datasets and work directories local.

For additional direct WASM evidence, use the same Playwright browser,
Core catalog runner and JS entry as the catalog qualification. Run
`host_transfer.py "$runner" "$entry" "$catalog" "$sdk/catalog.json.gz" "$sdk/transfer.jsonl"`.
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
The Rust and browser companions have only binding measurements when there
is no declared external implementation in those languages. A candidate
with `complete: false` must not replace a qualified default campaign.

Use the optional `--cli-timings FILE` argument of `publish.py` to attach
the repeated CLI measurements. The file must hash the source CLI
campaign exactly. The exporter checks both output hashes again and keeps
paired primary and secondary comparisons in the site timing file.
For the live adapters, use the Python executable and environment from the
corresponding CLI lane. Run `repeat_cli.py LABEL REVISION CLOCKS/LABEL --samples 5`
once per lane. The optional `--selection FILE` restricts expensive replay
to the listed fixtures (JSON map from lane to method/scenario pairs).
The composed lane captures observations directly in its raw file.
Pass `--clock-root CLOCKS` alongside `--cli-timings` at publication.
Each adapter pair includes a warm-up and five observations of the exact
CLI calls including adapter costs. Reject any changed output, fixture,
implementation or owner build. A secondary clock never affects a verdict.

The `composed` lane uses independent stock operations selected by the
reference model. The nine spectral profiles reuse the archived recipes.
Their provenance distinguishes component checks from published
implementations of a complete algorithm. Only the named outputs and
tested options are covered, including column signs canonicalized for
the latent spectral encoding and unordered randomization supports.

SDK operator and
pipeline clocks are attached to each matched scope in nanoseconds.
The CLI and SDK counters in `reference-problems.json.gz` are per output
comparison. A secondary disagreement remains visible even when the
primary passes. Only an exact, witnessed attribution changes the
classification of an out-of-budget primary.

To inspect the local candidate in the documentation build, set
`N4M_ANCHORED_CAMPAIGN` to the absolute path of the exported
`anchored-campaign.json.gz`. Keep its timing companion in the same
directory. The method panels show same-language SDK results when the
campaign provides those receipts. The historical default stays separate.
