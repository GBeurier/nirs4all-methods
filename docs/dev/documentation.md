# Developer documentation

The [method catalog](https://github.com/GBeurier/nirs4all-methods/blob/main/catalog/README.md)
connects stable IDs, ABI operations, generic roles and evidence declarations.
The scientific overlays under `docs/_extras/scientific_*.py` provide
method principles, use cases, limits and implementation provenance.
Reference notes for the benchmark registry are kept in
`docs/_extras/method_truth_sources.json`.

Regenerate the method pages from the repository root:

```bash
python docs/_extras/build_methods.py --strict --no-bench
python docs/_extras/generate_scientific_reference_index.py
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

### Parity test protocols on method pages

Sphinx builds **Parity test protocols** from the same qualification records used by the
catalog. Each method page groups its executed cases by procedure. Expand a case to
inspect its configuration, comparison basis, acceptance criteria and outcome.
A method without a matching record displays its evidence gap. Release
comparison pages display qualification evidence for the exact source
revision. Review the local build against the qualified evidence before
approving publication.

When adding a parity test, include its stable catalog ID, operation, checked output,
reference or mathematical expectation, parameters, comparison rule and observed
outcome in the appropriate evidence producer. The family producer also records test
names and fixture cases. These records populate the page automatically.

### Comparison basis

Each scenario displays differences to its named comparison basis. A usable
independent reference takes precedence over a native measurement. When a
recorded reference is incomparable, a directly qualified alternate can take
its role. The original implementation remains in the third-party list.
The Methods native build supplies the basis in scenarios with no usable
reference and a native measurement. A registry run through Python is
identified as a binding, including its recorded build profile.

The optional third-party matrix compares raw outputs from the same registry
scenario. Its row is the left operand, and its column is the right operand.
These diagnostics show comparisons with recorded operands. The method
qualification record supplies the scientific verdict.
