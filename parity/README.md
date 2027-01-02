# Parity checks

[Scientific qualification](SCIENTIFIC_QUALIFICATION.md) describes the live comparisons.
[References](REFERENCES.md) gives the routines and the parameter mappings.
[Testing](../docs/dev/testing.md) lists the required environments and local release checks.

The [reference model](reference_model.json) identifies the external implementations.
The [discrepancy register](discrepancy_register.json) records known differences.
The [catalog](../catalog/methods) names the test for each profile.
Use the [campaign](../benchmarks/campaign/README.md) to measure new results.

Fixtures in [fixtures](fixtures) store common inputs, outputs and provenance.
A replay checks the specified operation against those stored values.
The [tolerances](tolerances.md) apply to the stated profiles.
The C++ tests and the bindings may consume the same fixtures.

## Regenerating the fixtures

```bash
cd parity/python_generator
python3.11 -m venv .venv && . .venv/bin/activate   # Python 3.10 or 3.11
python -m pip install -r requirements-lock.txt -e .
generate-fixtures --check       # asserts bit-identity with checked-in fixtures
generate-fixtures --regenerate  # rewrites the JSONs from scratch
```

A clean clone passes without an `AOM_v0` checkout. The AOM and POP fixtures are
frozen, so `--check` returns them unchanged. See the
[parity methodology](../docs/parity/methodology.md#fixture-replay).
