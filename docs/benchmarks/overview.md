# Reading the results

## Scientific agreement

The method's numerical agreement is evaluated for the stated operation and test settings. For a method with a reproducible independent reference, read the difference against that reference and the recorded tolerance. For an original method, the method page documents the mathematical or experimental expectation. A technical limitation in replay is described with the available checks.

Read Δ separately for the native library and for comparisons in the
reference's language. Each value summarizes the available passing references
in that mode. The **?** button explains flagged comparisons. Check the
reported output and unit before comparing differences across datasets.

The <a href="../validation.html">matrix</a> separates references, languages
and builds. A language column combines direct and pipeline results where
available. Rust includes linked and dynamically loaded runs. The least
favourable measured result determines the mark. An unmeasured route supplies
no evidence of agreement.

## Prediction score and discrepancy

A held-out prediction score measures the agreement of one implementation with observed targets. A parity difference measures the agreement between two output arrays. Two implementations may obtain similar RMSE while making different predictions on particular samples.

## Execution time

The numerical study excludes timing from its agreement tests. The developer
details of a method page can give the [speed of n4m on large data](protocol.md#speed-on-large-data)
relative to a published package. A factor of three means that the package took
about three times as much processor time. These figures are indicative.

Compare only measurements with matching inputs, work and timing boundaries.
A pipeline can include data conversion, cross-validation and saving results.
A single native call usually excludes those costs.

See the [validation protocol](protocol.md) for the experimental design, acceptance rules and reproduction tools.
