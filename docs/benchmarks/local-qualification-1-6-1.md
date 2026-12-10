# Methods 1.6.1 reference campaign

The <a href="../index.html">method catalog</a> shows the n4m signature, selected independent callable, mean delta and speed ratio for CLI and n4a. Open a method's details for the fixture-level deltas, elapsed times, outputs, and SDK recipe receipts. The <a href="../validation.html">validation matrix</a> groups the measured results by binding and build. Hover over a cell to see the fixtures and measurements behind its status.

## Execution

The reference build uses Methods `7f492895cea1d22ecf8340f562be9077df45247a` (ABI 2.28.0), DAG-ML 0.8.3, IO 0.6.0 and local SDK candidates. The fixture inventory records spectra, targets, sample and feature order, coordinates, parameters and split membership. CLI and n4a consume the same materialized fixture. Each CLI operation runs through the language binding or package's public API in a command process. Each n4a operation starts from a recipe file in the corresponding public nirs4all SDK. The n4a result retains the SDK entry point and recipe digest.

Portable C++ is compared with the selected external reference in each mode. Bindings, builds and third-party alternatives are compared with portable C++ in that same mode. Comparisons with a stock package that implements a different operation include the definition and measured difference. For example, raw Astropy Dex applies a different rule than transmittance with an explicit floor. An original method without an independent implementation has an explanation on its card and no external-reference delta.

The timing boundary is shown for each pair. A prediction timer can include calibration and held-out prediction, while its SDK timer can also include calibration folds and archive production. Results use Linux under WSL2 on an Intel Core i9-12900K. A build label identifies the loaded library. A provider dispatch claim requires its own observed call.

## Documented numerical limitations

The BEADS uniform fixture shows the authored solver's rounding sensitivity, with a maximum absolute delta of approximately `9.64e-4`. The Gaussian and Laplace fixtures satisfy the declared threshold. AirPLS stops at a different iteration on the documented tall fixture, with a maximum absolute delta of approximately `9.34e-2`. The warning rules identify the fixtures, callables and measured bounds.

The [qualification methodology](methodology.md) defines the thresholds, timing ratios, evidence requirements and reproduction commands.
