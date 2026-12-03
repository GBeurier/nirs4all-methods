# Reading the results

## Scientific agreement

The method's numerical agreement is evaluated for the stated operation and test settings. For a method with a reproducible independent reference, read the difference against that reference and the recorded tolerance. For an original method, the method page documents the mathematical or experimental expectation. A technical limitation in replay is described with the available checks.

The compact comparison table shows the measured observations for each implementation. Use the scope selector to isolate a protocol or dataset. Open **Full details** to inspect the individual runs and the actual pairs used for comparison. Binding and build variant checks describe agreement with the portable native implementation. Other libraries use the recorded reference where a valid comparison is available.

## Prediction score and discrepancy

A held-out prediction score measures the agreement of one implementation with observed targets. A parity difference measures the agreement between two output arrays. Two implementations may obtain similar RMSE while making different predictions on particular samples. The n4a playground exposes both per-sample outputs and residual differences where the archive contains observed targets.

## Execution time

Timing is measured under a recorded local hardware and workload setup. Inspect that setup in the comparison table before reading a ratio or comparing elapsed times. A faster implementation still needs to pass the same scientific checks for the operation being compared.

See the [qualification methodology](methodology.md) for the experimental design, acceptance rules and reproduction tools.
