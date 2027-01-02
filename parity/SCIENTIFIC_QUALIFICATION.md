# Scientific qualification

Start with the method's [catalog profile](../catalog/methods). It names the
operation, reference, data, outputs, metric and test. The [reference model](reference_model.json)
assigns primary and secondary implementations. The [discrepancy register](discrepancy_register.json)
records differences in settings, algorithms and observed results.

## What is compared

The CLI records a portable C++ result and the results of direct calls to the
bindings, other builds and independent implementations. Compare like outputs
on the same rows. For example, a fitted transformation uses the calibration
rows for fitting and a separate query for evaluation. A prediction comparison
keeps response columns and class codes in order. A selection comparison keeps
the fold assignment and column order. For stochastic operations, use the
profile's recorded draws or its stated distributional check.

A binding comparison tests transport and execution. An independent reference
tests a numerical claim within its declared domain. An equation or a controlled
example can test an original method. A stored output tests replay. Preserve
each comparison, its settings and its measured error when they disagree.
See the [protocol](../docs/benchmarks/protocol.md) and [reference mappings](REFERENCES.md).

## Environments

The [test jobs](../.github/workflows/ci.yml) build the native drivers and use
Python 3.12 with the [NumPy 2 lock](environments/python-tests.lock).
The [shared setup](../.github/actions/scientific-references/action.yml) provides
R 4.3.3, Octave 10.3.0 with statistics, Free Pascal, fANOVA, OnPLS and the
selector sources. [registry-r-v1.R](environments/registry-r-v1.R) installs
mdatools 0.15 and caret 6. The published diagnostic profiles use mdatools
0.16 and caret 7 in a separate library.

[install-family-references.sh](environments/install-family-references.sh)
creates the Python 3.11 environments for the published profiles, imgaug and
diPLSlib. [install-test-references.sh](environments/install-test-references.sh)
keeps the registry, pycaltransfer and the earlier ikpls API separate. The
test job installs UMAP in its own Python 3.12 environment. Author sources
stay outside the checkout. See [testing](../docs/dev/testing.md) for the
strict folder commands.

## CLI campaign

Use the [campaign runbook](../benchmarks/campaign/README.md) to prepare the
local archive, language hosts and catalog evidence. Choose a new output
directory under the workspace's `.campaign-v2` directory. Run from the
Methods checkout. The smoke run covers SNV, PCR and IPW.

```bash
python benchmarks/campaign/campaign.py --help
benchmarks/campaign/run_cli.sh --smoke --jobs 4 --out "$smoke"
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog" --list
benchmarks/campaign/run_cli.sh --full --owner-revision "$owner" --out "$cli" \
    --samples 5 --jobs 4 --catalog-evidence "$catalog"
```

[The planner](../benchmarks/campaign/campaign.py) schedules builds and
measurements. [The drivers](../benchmarks/campaign/lanes.py) collect direct
and archived inputs. [Extended profiles](../benchmarks/campaign/extended.py)
cover labelled data and additional references. [Supplementary cases](../benchmarks/campaign/supplement.py)
reuse the reference functions on additional fixtures. [Assembly](../benchmarks/campaign/measure.py)
joins the cases and records gaps. Keep the commands, logs, receipts, output
archive and coverage together.

### Live spectral preprocessing

Use `python -m benchmarks.cross_binding.run_tests` for the published profiles.
The [nightly workflow](../.github/workflows/nightly-parity.yml) also runs
`benchmarks.cross_binding.family_evidence` with `--live-spectral-python`
pointing to the [spectral environment](environments/spectral-live-python.lock).
It records the comparisons, including refusals. The [spectral reference notes](REFERENCES.md#live-spectral-preprocessing)
give the shapes, axis conventions and known conditioning limits.

### SDK pipeline qualification

Install the five host packages and their reference runtimes as described in
[the campaign instructions](../benchmarks/campaign/README.md#measure-through-the-sdks).
Use the same owner revision and catalog measurements as the CLI. Keep
the SDK environment separate from the Methods test environments.

```bash
mkdir -p "$sdk"
printf '%s\n' "$owner" > "$sdk/owner"
python benchmarks/campaign/cohort.py "$catalog" "$owner" "$sdk/catalog.json.gz"
benchmarks/campaign/run_sdk.sh "$cli" "$sdk" --all
python benchmarks/campaign/project_sdk.py "$sdk" "$owner" --cli "$cli"
python benchmarks/campaign/publish.py "$cli" "$sdk" "$destination"
```

The [SDK runner](../benchmarks/campaign/sdk_runner.py) and [host controllers](../benchmarks/campaign/host_controllers.py)
exercise public pipelines. Check the actual callable, calibration and query
identities, parameters, inputs and outputs for each execution mode.
Keep standalone measurements separate from SDK timings.

#### Operations of one Method id

The card `selection.interval` groups two operations. The recipe and
[operation definitions](../benchmarks/cross_binding/method_operations.py)
determine which comparison applies.

| Operation | C ABI | Recipe and protocol | Independent comparison |
| --- | --- | --- | --- |
| `interval_generator` | `n4m_feature_selection_interval_generator_*` | `n4m.roles.IntervalGenerator`, `python-sdk-feature-output-v1` | `numpy.concatenate` on the ordered interval slices |
| `interval_select` | `n4m_feature_selection_interval_select` | `selection.interval_select`, `python-sdk-supervised-selection-v1` | `mdatools::ipls` and `pls::simpls.fit` on supervised cases with matching folds |

The generator needs no response. The selector scores intervals against the
response. A proven operation can justify `missing_not_applicable` for a
comparator that supports only the other operation.

### Import and review

```bash
scripts/refresh_docs.sh "$destination"
```

The [importer](../docs/_extras/import_campaign.py) checks the source digests.
It stages the measured results and their declarations together. The refresh
builds the method pages and the Sphinx site, then checks the published cells.
Review both execution modes and the reference problems before publication.
