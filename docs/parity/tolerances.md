(parity-tolerances)=
# Parity tolerances

## Stored examples

Use the comparator in the test that reads each fixture. For example, a
relative Euclidean error on a weak [PCA score vector](preflight_pca_weak_scores.md)
is a single ratio of norms. A small ratio can coexist with a large relative
error on an entry near zero. The [historical fixture table](https://github.com/GBeurier/nirs4all-methods/blob/main/parity/tolerances.md)
records individual profiles, including the `bench-AOM_v0-*` examples.

## Registry comparisons

The older `benchmarks/parity_timing/_comparator.py` function
`reference_parity` tests relative RMSE against the method's tolerance
when the reference RMS exceeds `1e-9`. Otherwise it requires absolute
RMSE at most `1e-9`. This rule applies to calls to that function.

## Campaign comparisons

For ordinary finite continuous values the initial check requires
`|value − reference| ≤ atol + rtol × |reference|` at each coordinate.

| Precision | Absolute tolerance in output units | Relative tolerance |
| --- | ---: | ---: |
| Binary64 | 1e-12 | 1e-10 |
| Both fields declared binary32 | 5e-7 | 1e-6 |

The maximum ratio of error to allowance must be at most one. For example,
at a reference value of 2 the binary64 allowance is `2.01e-10`.
Relative RMS error summarizes the array and does not determine this result.
Integers and discrete decisions require exact agreement. Matching native
and binding storage types can require identical bits for the same library
when the absolute tolerance is zero.

## Published results

For direct numerical agreement the publication check uses `1e-12` for
both tolerances, giving `3e-12` in the same example. A larger error needs
separate evidence, such as a successful replay of a documented convention
or an independent high-precision calculation. The
[validation protocol](../benchmarks/protocol.md) gives the coverage rules,
conditioning limits, special comparators and treatment of secondary results.
