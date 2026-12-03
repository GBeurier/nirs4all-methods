# Method catalog

Edit `catalog/methods/<method_id>.yaml` directly. Each file validates against
[`method.json`](schema/method.json) and its filename matches the stable ID.
Declare symbols in the method file or, for shared infrastructure, in
[`abi_infra.yaml`](abi_infra.yaml). Methods using a generic estimator or
procedure specify their parameters, defaults, ranges and input requirements
in the `estimator` block.

## Verify and generate

```bash
python catalog/scripts/validate.py --strict-abi --check-references
python catalog/scripts/selftest.py
python catalog/scripts/generate_estimator_manifest.py --check
python catalog/scripts/check_public_declarations.py --check
python catalog/scripts/render_api.py --write
python catalog/scripts/render_profile_crosswalk.py --output build/method-profiles.json
```

`render_api.py` projects raw API metadata to `build/catalog/rendered_api/`.
Use `generate_estimator_manifest.py --write` after changing an estimator or
procedure declaration. Use `check_public_declarations.py --write` after an
intentional public header change and review the resulting function type diff
alongside the per-platform export snapshots. Follow the
[ABI policy](../docs/abi/stability_policy.md) for compatibility changes.

## Declare evidence

Use an operation and profile ID with its witness in `parity.profiles`.
[SNV](methods/preprocessing.scatter.snv.yaml) names a historical regression
fixture and its native replay. [Block RMS](methods/preprocessing.scaling.block_rms.yaml)
names a train/held-out analytic witness. For a live independent reference,
record the library, language, symbol and pinned version or revision. Document
any adaptation and the license or permitted fixture provenance. Include
scenario and seed, compared output, and a justified metric and tolerance.
See the [contribution guide](../CONTRIBUTING.md#adding-a-method).

The crosswalk resolves stable method IDs, declared C operations, generic role
parameters, aliases, build flags and reference declarations. Each of the
spectral conversion cases carries the exact recorded references, test entry
point and frozen inputs. The crosswalk also links registered native fixture
cases, registry comparison commands and owner test sources. Those links
identify what can be run and what still needs scientific review. An actual
execution produces a separate observed result.

A method added after the fixed 1.5.2 baseline needs a qualifying
`parity.profiles` entry with its test source and callable. For reproducible
references, record a live comparison with the portable C++ entry point.
Related comparisons and stored outputs supplement the independent reference
or analytic witness. Add the relevant Python binding and native CTest cases
to the normal suites. Use `--require-profiles` to enforce the
full-catalog declaration target, including the 1.5.2 methods.

The `catalog-execution-v1.json` artifact from the qualification workflow
joins this declaration crosswalk to same-revision execution receipts. It
reports the observed cases and the release gate's separately validated
method-level result. Review `by_declaration_kind` to distinguish an
unexecuted profile from a declaration still needing scientific review.

## Scientific validation routes

The execution report lists every method and applies a status to the tested
configurations. A method can have a reproducible reference and still fail its
comparison. Methods without a reviewed route are marked pending. Comparisons
of bindings and native build variants are measurements under a method, with a
separate status from the choice of reference.

For a method developed from its theory without a matching independent
implementation, use `parity.qualification.category: original`, explain the
origin, and declare a check of the underlying mathematical result. For a method
whose reference cannot be replayed due to a demonstrated technical barrier,
identify the reference, version, barrier and statistical or independently
testable profile in `parity.qualification`. An unavailable dependency or a
different algorithm still requires review.
