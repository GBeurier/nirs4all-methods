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
[SNV](methods/preprocessing.scatter.snv.yaml) names a frozen reference and its
native replay. [Block RMS](methods/preprocessing.scaling.block_rms.yaml)
names a train/held-out analytic witness. For a live independent reference,
record the library, language, symbol and pinned version or revision. Document
any adaptation and the license or permitted fixture provenance. Include
scenario and seed, compared output, and a justified metric and tolerance.
See the [contribution guide](../CONTRIBUTING.md#adding-a-method).

The crosswalk resolves stable method IDs, declared C operations, generic role
parameters, aliases, build flags and reference declarations. Each of the
spectral conversion fixture cases carries its exact pinned references, test
entry point and frozen inputs. The historical donor and registry designations
identify places to look for evidence. They do not measure donor independence,
reference availability or numerical agreement. Missing profile declarations
are reported separately. Use `--require-profiles` to test the full-catalog
declaration target. Running an evidence profile and recording its observed
outcome remain separate steps.
