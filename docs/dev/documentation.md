# Developer documentation

The [method catalog](https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/README.md)
connects stable IDs, ABI operations, generic roles and evidence declarations.
Edit the scientific articles in `docs/_extras/method_articles/<family>.yaml`.
The site combines these records with the parameter and preset declarations
in `catalog/methods`, the generated Markdown, `parity/reference_model.json`
and `parity/discrepancy_register.json`. The rendering entry points are
`method_page_layout.py` and `chemometrics_site.py` under `docs/_extras`.
The `scientific_*.py` overlays and `method_truth_sources.json` still supply
the generated source and bibliography.

Regenerate the method pages from the repository root:

```bash
make docs-refresh
python -m pytest docs/_extras/test_methods_doc_lint.py docs/_extras/test_method_navigation.py docs/_extras/test_method_scientific_coverage.py -q
make docs-html
```

The site build uses Node.js and npm to stage its UI package. A local built
package can be supplied with `N4M_UI_PACKAGE_DIR`.

Update an affected scientific overlay alongside the catalog entry. Use the
header and binding sources for current signatures. The checks exercise page
coverage, scientific records, public entry points, generated links and
reproducibility. The [global bibliography](../bibliography.md) links to the
current scientific reference index and retains the historical citation record.

See the [contribution workflow](workflow.md), [testing guide](testing.md)
and [release process](release_process.md).

### Campaign pages

The normal Sphinx build uses the campaign results under `docs/benchmarks/mf1`.
Verify them with `(cd docs/benchmarks/mf1 && sha256sum -c SHA256SUMS)`. The
build refuses them when `parity/reference_model.json` or
`parity/discrepancy_register.json` changed after the campaign.

Set `CAMPAIGN_OUTPUT` to the results directory of the new campaign. This
command imports the measurements, regenerates the pages and checks the site
in `docs/_build/html`.

```bash
scripts/refresh_docs.sh "$CAMPAIGN_OUTPUT"
```

The numbers in the protocol pages come from these files.
For a historical preview set `N4M_ANCHORED_CAMPAIGN` to an absolute campaign
path and keep its companion files beside it. Preview and release evidence
have their own revision checks.

`comparison_site.py` selects the evidence. `anchored_campaign.py` builds
the cards and run tables. `sdk_campaign.py` checks the five host catalogues and the problem summary
against the campaign digest. Large-data timings are supplied separately. The [validation protocol](../benchmarks/protocol.md)
defines how to read each comparison. The [campaign guide](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/campaign/README.md)
covers the pinned environments for collecting new measurements.

After a build, run the browser tests with Playwright and Chromium installed.

```bash
N4M_COMPARISON_SITE="$PWD/docs/_build/html" python -m pytest -q -rs \
  benchmarks/cross_binding/tests/test_fixture_labels_browser.py \
  benchmarks/cross_binding/tests/test_dashboard_display.py
```
