# Development workflow

1. Open or find an issue describing the behavior and a small reproducible example.
   For a new method, agree on the operation, evidence source and acceptance
   conditions in the issue.
2. Use a focused topic branch. Implement the operation in the owner and
   verify the public entry points using the [testing guide](testing.md).
3. Open a PR linked to the issue using the relevant template. Include exact
   checks, numerical tolerances and skipped routes. Review the contract and
   evidence with the maintainer, then merge after the relevant checks pass.

See [Coding agent instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/AGENT_OPERATIONS.md)
for a fresh-clone example, and the [release process](release_process.md) for
the pre-tag checks.

## Building locally

```bash
cmake --preset dev-debug
cmake --build --preset dev-debug --parallel
ctest --preset dev-debug --output-on-failure
./build/dev-debug/cpp/cli/n4m_cli --selfcheck
```

## Regenerating the parity fixtures

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate   # Python 3.10 to 3.12
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .               # keep the lock's versions
generate-fixtures --check                          # a clean clone passes as-is
generate-fixtures --regenerate                     # only after changing a fixture producer
generate-fixtures --check                          # then confirm, and review the diff
```

Both install steps are needed and `--no-deps` must stay: without it pip
upgrades NumPy, SciPy and scikit-learn, and `--check` fails on unchanged
fixtures. Generate fixtures in the documented reference environment. Include
the immutable fixture provenance and compare the affected public operations
against the generated outputs. The AOM and POP fixtures are frozen and are
not regenerated without the historical oracle; the
[parity methodology](../parity/methodology.md#fixture-replay) lists which
fixtures `--check` replays and the limits.
