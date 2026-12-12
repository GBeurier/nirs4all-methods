# Reading the results

## Scientific agreement

The method's numerical agreement is evaluated for the stated operation and test settings. For a method with a reproducible independent reference, read the difference against that reference and the recorded tolerance. For an original method, the method page documents the mathematical or experimental expectation. A technical limitation in replay is described with the available checks.

The catalog card shows the same reference and direct C++ delta in both modes. The comparison table gives each implementation's measured difference from that reference for the selected mode. For an original or theory-based method without an independent implementation, n4m C++ is the reference and the card has no external delta. Use the scope selector to isolate a test or dataset. Open **Full details** to inspect the recorded runs, including conformance checks and tests with other comparators.

The validation matrix CSV reports the native verdict in `status` and the
audited pipeline coverage in `sdk_coverage_complete`. A passing pipeline
result can still have open binding, secondary reference or backend checks.
`both_modes_covered` requires complete pipeline coverage and native validation,
including documented partial validation. The SDK coverage fields are blank
when the build has no SDK matrix.

## Prediction score and discrepancy

A held-out prediction score measures the agreement of one implementation with observed targets. A parity difference measures the agreement between two output arrays. Two implementations may obtain similar RMSE while making different predictions on particular samples. The n4a playground exposes both per-sample outputs and residual differences where the archive contains observed targets.

## Execution time

Timing is measured under a recorded local hardware and workload setup. Inspect that setup in the comparison table before reading a ratio or comparing elapsed times. A faster implementation still needs to pass the same scientific checks for the operation being compared.

See the [qualification methodology](methodology.md) for the experimental design, acceptance rules and reproduction tools.
