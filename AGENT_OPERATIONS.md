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

Set one reference per C++ method for both CLI tests and n4a pipelines.
Choose the most credible independent implementation of the same method and
record its language, callable and package version. Use the same identity and
version in both modes. Keep alternative implementations as third parties.
For an original or theory-based method with no independent implementation,
use portable n4m C++ as the reference and keep equation tests as scientific
controls. Compare C++, bindings, compute variants and third parties against
the selected reference on matched inputs. Report the card's C++ delta only
when that comparison actually ran in the selected mode.

- For a new operation, add one `catalog/methods/<method_id>.yaml` file with the
  declared role or standalone C surface. Update the implementation and relevant
  host entry points. See the [live spectral runner](parity/SCIENTIFIC_QUALIFICATION.md#live-spectral-preprocessing)
  for direct C++ and independent-reference measurements, and
  [Block RMS](catalog/methods/preprocessing.scaling.block_rms.yaml) for an
  original with a closed-form witness.
- To exercise the Python binding, fit `n4m.roles.BlockRms()` on
  `np.array([[3., 4.], [0., 0.]])`. Transforming the unseen row
  `[[3000., 4000.]]` divides both values by the training scalar
  `sqrt(25 / 2)`. Transforming `[[1., 2., 3.]]` with that fitted estimator
  raises `n4m.N4MError` with `status_name == "SHAPE_MISMATCH"`.
- Record the operation and parameterization, exact reference and license,
  data/fixture lineage, fit and evaluation scope, output shape and meaning,
  metric/tolerance and executable test. Use one reference callable, package
  and version in both CLI and nirs4all runs. Record direct C++ versus that
  reference for the card's delta. Compare bindings, builds and third-party
  implementations with the same reference on the same inputs. Add focused
  binding conformance, a registered CTest case where appropriate, and
  an expected refusal for invalid input.
  For an original or theory-based method without an independent implementation,
  use portable n4m C++ as the reference. Keep scientific controls separately.
  Specify a known result or invariant and name an incorrect
  result that it would detect. Link the original specification or owner source
  from the scientific entry so the reference index can resolve its provenance.
  See the [parity guide](parity/README.md) and
  [ABI ownership and compatibility policy](docs/abi/stability_policy.md).
- For a runnable SDK operation, add a scenario to the appropriate qualification
  driver. Seal both runs through Core, then replay each archive with its own
  execution profile. Compare ordered sample identities and typed outputs.
  Record supported SDK hosts separately from native bindings. Use
  [SDK pipeline qualification](parity/SCIENTIFIC_QUALIFICATION.md#sdk-pipeline-qualification)
  for the executable commands and public evidence scope.

From the repository root, use Python 3.11 or newer and the native toolchain
in the [build guide](docs/dev/build.md). For the Linux native and Python profile:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/requirements.txt scipy scikit-learn pytest pyyaml ruff
export PYTHONPATH="$PWD/bindings/python/src"
cmake --preset dev-release
CMAKE_BUILD_PARALLEL_LEVEL=4 cmake --build --preset dev-release
ctest --preset dev-release --output-on-failure
N4M_LIB_PATH="$PWD/build/dev-release/cpp/src/libn4m.so" \
  python -m pytest bindings/python/tests/test_estimator_roles.py -k block_rms -q
```

For catalog and scientific documentation changes, run the focused checks
below. The HTML build uses Node.js 22 and npm to stage the shared renderer.
See [developer documentation](docs/dev/documentation.md) for regeneration
and the [release process](docs/dev/release_process.md) for candidate evidence.

```bash
python catalog/scripts/validate.py --strict-abi --check-references
python catalog/scripts/generate_estimator_manifest.py --check
python catalog/scripts/check_public_declarations.py --check
python -m ruff check docs/_extras/scientific_*.py --select F601
python -m pytest -q docs/_extras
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

Review the complete diff and run `git diff --check`. Make a focused
English Conventional Commit. Keep local plans and review notes under
`docs/_private/`. Record the checks you ran, their results and any
skipped profiles.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md) or an applicable
[change-specific template](.github/PULL_REQUEST_TEMPLATE/). Describe the
operation, profile, expected and observed behavior, evidence tolerance,
fixture license and provenance, and any ABI or fitted-state impact.

When asked to open a PR, verify the authenticated account and writable remote.
Push the topic branch to the authorized remote or fork. Set the base branch,
head branch and completed template explicitly.

```sh
gh pr create --repo GBeurier/nirs4all-methods --base "$base" --head "$head" --body-file "$body_file"
```

For a fork, use `owner:branch` as the head. Return the PR URL and verification
results. See the [contribution workflow](docs/dev/workflow.md).
