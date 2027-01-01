# Cluster matching and Gaussian null simulations

The 13 October 2026 assessment for ABI 2.20 selected the assignment algorithm
in `cpp/src/core/optimization/_vendored/` and the native PCG64 generator.
The current declarations are in `n4m/metrics.h`. The caller chooses the
matching threshold, covariance regularization and null model.

## Frozen semantics

- Domains of validity are stated in each header. Real-valued inputs (assignment
  costs, Gaussian mean and covariance) follow the magnitude limits in the header; Gaussian draws factor
  a scaled covariance; Jaccard and ARI take integer labels (`n ≤ 2^53`, `n ≤ 2^23`). `n4m_cluster_robustness_tests` checks
  scaling, translation and constant-column invariance for these kernels, HDBSCAN and
  ARI.
- `n4m_cluster_jaccard_matrix`: negative labels are unassigned and belong to no cluster;
  labels must be below the declared cluster counts. `J_ij = |A_i ∩ B_j| / (|A_i| + |B_j| -
  |A_i ∩ B_j|)`, NaN when both clusters are empty. Callers restrict both labelings to the
  elements they share before the call.
- `n4m_linear_sum_assignment`: the algorithm and tie rules of
  `scipy.optimize.linear_sum_assignment`, evaluated in exact arithmetic. Inside the
  supported domain (nonzero `|cost|` in `[2^-256, 2^256]`, max/min nonzero `|cost|` `≤
  2^32`, `+inf` forbidden pairs excluded) every cost is an integer multiple of `2^E`, `E`
  the last mantissa bit of the smallest nonzero `|cost|`, below `2^87` units; duals,
  reduced and path costs are kept as signed 192-bit integers in those units, with a
  guard above the supported range. The result is an exact optimum.
  The native robustness tests also enumerate small assignments and compare
  their exact costs. Costs are never centred. The work bound is
  `rows·cols·min(rows, cols)` fixed-size operations. Before allocation the
  implementation checks that `16·rows·cols + 128·(rows + cols)` bytes
  fit in 256 MiB. A `1 × 32,000,000` matrix exceeds this limit. A tall
  matrix is solved on its transpose and the pairs are sorted by row; `maximize` negates
  the costs first. After this step `+inf` forbids a pair and NaN or `-inf` is invalid. A missing
  feasible assignment is a numerical failure. Ties: in each augmenting-path search the
  columns are scanned from the last to the first, a strictly smaller reduced cost wins,
  and on equal reduced cost an unassigned column wins. A constant matrix therefore gives
  the identity assignment.
- `n4m_random_permutations`: one `PCG64(seed)` stream; row `b` of the output is the
  `b`-th `rng.permutation(n)` (Fisher–Yates from the last position over NumPy
  `random_interval`).
- `n4m_random_multivariate_normal`: `z` holds `n × d` standard normals from
  `PCG64(seed)` (NumPy `SeedSequence` expansion) in row-major order, `L` is the lower
  Cholesky factor of the lower triangle of `cov`, and `x_ij = sum_k z_ik L_jk + mean_j`.
  The fixture uses NumPy `Generator.multivariate_normal(mean, cov, size=n, method="cholesky")`;
  NumPy's default `method="svd"` can give different draws. A covariance
  that is not numerically positive definite fails instead of being repaired. The storage estimate `8(d² + nd)` bytes must fit in 256 MiB.
  Each of `d³/6` and `nd²` must be at most 2.5 × 10⁹ operations. The
  covariance limits apply even with zero draws.

## Reference tests

`parity/generators/cluster_matching_null_v1.py` (test-only; pins NumPy 2.4.6, SciPy
1.18.1, scikit-learn 1.9.1 and hdbscan 0.8.44) writes
`parity/fixtures/cluster_matching_null_v1.json`. Its SHA-256 at generation is
`ff70ef7e34cdb15d1d018e1adf88cee4a04941e032d7123fd8a1d7d018de32a1`. The cases are:

- twelve assignment matrices: square, wide, tall (transposed path), small-integer ties,
  constant (identity), tall constant maximized, forbidden `+inf` pairs, a maximized
  Jaccard matrix, a single cell, and the NaN, maximized `+inf` and infeasible errors;
- four Jaccard pairs with noise, merged and new clusters, split clusters and an empty
  cluster slot, against scikit-learn `contingency_matrix`;
- four permutation streams, including 50 permutations of 40 units, a seed above 2^63,
  a single unit and zero permutations;
- four NumPy normal draws, including a full 3×3 covariance, seeds above 2^63 and
  `2^64 - 1`, a ridge-regularized diagonal covariance and a univariate case;
- three Gaussian datasets (n = 80, d = 5, `min_cluster_size = min_samples = 5`) drawn by
  NumPy and clustered by the stable-tie scikit-learn reference of `hdbscan_v1.py`. One
  yields three clusters with 59 noise points and two yield none; the stock scikit-learn
  ARI is recorded for information (1, 1 and 0: stock scikit-learn finds clusters in the
  third dataset because of its unspecified MST tie order).

Three large-n adjusted Rand indices (up to 3 million elements, values near 0) are
checked within 1e-14 relative against exact-integer scikit-learn. Five in-domain multi-magnitude HDBSCAN cases (see `docs/dev/hdbscan.md`) use scikit-learn
`HDBSCAN(metric="precomputed")` on exact `math.dist` distances.

`n4m_cluster_matching_null_tests` checks the assignments, Jaccard values and permutations
exactly, the draws within 1e-12 relative, the HDBSCAN partitions of the Methods draws up to label
permutation, column-major cost storage, the lower-triangle-only covariance read, the
argument errors, and an overlapping 65536 × 65536 covariance view with zero
draws, which is refused before any allocation (natively and in WASM). The JS/WASM test replays the same fixture through
`linearSumAssignment`, `clusterJaccardMatrix`, `randomPermutations`,
`randomMultivariateNormal` and `clusterHdbscan`.
