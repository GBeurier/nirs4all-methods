# Coding agent instructions for nirs4all-methods

Use this guide to take a contribution from a fresh clone to a pull request.

## Locate the change

1. Check the branch, remotes and worktree status. Preserve existing edits and
   work on a focused topic branch. Use `main` when no other base was requested.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [architecture](docs/ARCHITECTURE.md).
   Reproduce the behavior through the closest public operation. The
   [method catalog](catalog/README.md) connects stable IDs to owner source,
   declared C functions, generic roles and evidence profiles.
3. Put kernels and portable fitted state in Methods. Use the existing
   [estimator and procedure roles](cpp/include/n4m/estimator.h) where applicable.
   Keep the C ABI, bindings and packaging subsets over the same owner.
   Preserve array axes, strides, training scope, result ownership and refusal
   semantics. The DAG owns fold scheduling and selection. IO owns dataset
   materialization and declared partitions.

## Implement and verify

- For a new operation, add one `catalog/methods/<method_id>.yaml` file with the
  declared role or standalone C surface. Update the implementation and relevant
  host entry points. Use [SNV](catalog/methods/preprocessing.scatter.snv.yaml)
  for a live independent reference and [Block RMS](catalog/methods/preprocessing.scaling.block_rms.yaml)
  for an original with a closed-form witness.
- For a concrete Python witness, fit `n4m.roles.SNV()` on
  `np.array([[1., 2., 3.]])`. Transforming that row returns
  `[[-sqrt(1.5), 0., sqrt(1.5)]]`. Transforming a two-feature row with the
  fitted estimator raises `n4m.N4MError` with `status_name == "SHAPE_MISMATCH"`.
- Record the operation and parameterization, exact reference and license,
  data/fixture lineage, fit and evaluation scope, output shape and meaning,
  metric/tolerance and executable test. Add qualifying coverage in a collected
  Python binding test or a registered CTest case. CI requires its pass receipt. Add a refusal for an invalid input.
  For an original, specify a known result or invariant and name an incorrect
  result that it would detect. Link the original specification or owner source
  from the scientific entry so the reference index can resolve its provenance.
  See the [parity guide](parity/README.md) and
  [ABI ownership and compatibility policy](docs/abi/stability_policy.md).

From the repository root, with Python 3.11+ and the toolchain from the
[build guide](docs/dev/build.md):

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/requirements.txt numpy scipy scikit-learn pytest
export PYTHONPATH="$PWD/bindings/python/src"
cmake --preset dev-release
CMAKE_BUILD_PARALLEL_LEVEL=4 cmake --build --preset dev-release
ctest --preset dev-release --output-on-failure
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
  python -m pytest bindings/python/tests/test_estimator_roles.py -k 'block_rms or snv' -q

python catalog/scripts/validate.py --strict-abi --check-references
python catalog/scripts/generate_estimator_manifest.py --check
python catalog/scripts/check_public_declarations.py --check
python catalog/scripts/render_profile_crosswalk.py --output /tmp/n4m-method-profiles.json
python docs/_extras/build_methods.py --strict --no-bench
python docs/_extras/generate_scientific_reference_index.py
python docs/_extras/generate_scientific_reference_index.py --check
make docs-html
```

When editing a role declaration, regenerate the native estimator manifest
with `python catalog/scripts/generate_estimator_manifest.py --write` before
building. After the build, regenerate the role bindings and coverage from
the same CLI manifest:

```bash
for generator in python_roles r_roles js_roles role_coverage; do
    python "scripts/generate_${generator}.py" --cli build/dev-release/cpp/cli/n4m_cli
done
```
 For an intentional C ABI change use the
[release gates](docs/dev/release_process.md#pre-release-gates-release-blockers).
Use the platform's native library filename if it differs from `libn4m.so`.
Check affected runtime and package profiles using the [testing guide](docs/dev/testing.md).

## Prepare and open the PR

1. Review the complete diff and stage only the intended change. Include the
   method declaration, focused tests and generated outputs. Record exact
   commands, configurations, results and any skipped or refused profiles.
2. Prepare a focused English Conventional Commit. Link the issue or describe
   the intended operation, expected output and reproduced failure.
3. When authorized to open the PR, confirm the remote, base and head. Use the
   template for the change. Include the evidence, compatibility impact and
   license/provenance of new inputs or fixtures. See the
   [contribution workflow](docs/dev/workflow.md).
