# HDBSCAN for Preflight

The implementation introduced with ABI 2.19 uses the clustering code in
`cpp/src/core/clustering/_vendored/`. The 13 October 2026 assessment selected
scikit-learn 1.9.1 for the hierarchy and cluster selection, and hdbscan
0.8.44 for outlier scores and persistence. The current public interfaces are
`n4m_cluster_hdbscan` and `n4m_preflight_adjusted_rand_index` in `n4m/metrics.h`.

## Frozen semantics

- Metric: Euclidean, with `alpha = 1`. Not supported: `cluster_selection_epsilon`,
  `max_cluster_size` and other metrics. `min_cluster_size >= 2` and `1 <= min_samples <= n`.
- Core distance: the distance to the `min_samples`-th nearest row, **counting the row
  itself**. The scikit-learn reference counts the row itself. To compare with a
  convention that excludes the row, subtract one from `min_samples` when
  that leaves a positive count.
  The distance calculation takes O(n²p) time for n rows and p variables.
- MST: Prim's algorithm on the implicit mutual-reachability graph, exactly as in
  `mst_from_data_matrix`. It starts at row 0, and on equal weights the first index wins.
- Tie rule: the MST edges are sorted with a **stable** sort, so equal weights keep Prim
  insertion order. The test generator uses this same stable ordering for the reference.
- Condensed tree: lambda = 1/distance (+inf at distance 0). Stability is the excess of
  mass, `sum (lambda_p - lambda_birth) * size`. EOM replaces a node by its children only
  when their summed stability is strictly larger. In leaf mode, a tree without splits
  selects nothing.
- Outputs: labels (noise -1), numbered by increasing condensed-node index. Membership is
  scikit-learn `probabilities_`, a relative membership strength and **not a probability**.
  Outlier scores are GLOSH. Persistence is contrib `cluster_persistence_`, which is 1 when
  the maximum lambda is infinite. The condensed cluster tree reports parent, size, label,
  lambda birth/death and stability. The result is deterministic for a given row order;
  callers that need order invariance must fix a canonical row order.

## Numerical domain and invariants (ABI 2.20)

The native implementation restricts the magnitudes and spread of coordinates
to keep squared distances and reciprocal distances in range.

- finite X with every nonzero `|x|` in `[2^-256, 2^256]` and max/min nonzero `|x|`
  `≤ 2^32`; anything else returns `N4M_ERR_UNSUPPORTED` ("input outside the supported
  numerical domain ...") after one O(n·p) scan, before any computation;
- inside the domain the magnitude of every nonzero coordinate difference
  lies in `[2^-308, 2^257]`. Nonzero squared distances are normal doubles.
  For positive distances, densities `λ = 1/d ≤ 2^308` are finite,
  and rescaling X by a power of two within the domain inversely rescales
  the finite positive densities and stabilities.
- The work estimate `rows² × columns` cannot exceed `10¹²`. Estimated
  working memory is limited to 512 MiB. Nonfinite coordinates return
  `N4M_ERR_INVALID_ARGUMENT`. Domain or resource limits return
  `N4M_ERR_UNSUPPORTED`.
- A zero-distance cluster can have infinite density. The implementation
  treats an infinite exit density minus an infinite birth density as zero.

`n4m_hdbscan_tests` checks sentinel-guarded buffers at both domain edges (`2^-256`,
`3 · 2^254`, spread exactly `2^32`) and just outside them (one ulp beyond, and spread
`2^40`), and the review inputs.
`n4m_cluster_robustness_tests` scales an irregular blob set by `2^k`, `k ∈ {−1014, −257,
−256, −200, −100, 100, 200, 252, 253, 1000}`: inside the domain all outputs are exact
power-of-two rescalings, outside it the call is refused without writing. Exact
translations by `2^54` and `2^200` and a constant `2^30` column leave every output
bit-identical; a constant `1e300` column is refused. `parity/fixtures/
cluster_matching_null_v1.json` adds five in-domain multi-magnitude cases (`[0, 1, 3, 10,
11, 14, 2^30]`, blobs at `2^-200` and `2^180`, an outlier at `2^28`, columns at `2^-200`
and `2^-225`) checked against scikit-learn `HDBSCAN(metric="precomputed")` on `math.dist` distances. The JS/WASM test checks the same boundaries and status codes.

## Tie order matters, including in the reference

Mutual-reachability weights tie structurally, even on continuous data, because an edge
weight is often a core distance. The order in which equal edges are merged decides which
cluster a boundary point falls out of, and sometimes whether a cluster exists at all.
Use a fixed row order and test sensitivity to changes in the sample.

## Reference tests

`parity/generators/hdbscan_v1.py` (test-only; pins scikit-learn 1.9.1, hdbscan 0.8.44 and
numpy 2.4.6) writes `parity/fixtures/hdbscan_v1.json`. Its SHA-256 at generation is
`294457336e820754b5047851760ea0d02391c1c552cd9420cc80223179297cd4`. The reference is
scikit-learn with only the stable MST edge sort changed. Contrib `hdbscan` then runs on
the **same** single-linkage tree, and the generator refuses to write the fixture if the
two projects disagree on labels or membership. The eight cases are:

- separated blobs
- varying density (EOM and leaf)
- pure noise (with and without `allow_single_cluster`)
- a continuum
- duplicates/ties
- `min_samples` > `min_cluster_size` with leaf mode and `allow_single_cluster`

Each case records the stock scikit-learn ARI for information.

`n4m_hdbscan_tests` compares partitions up to label permutation, with an identical noise
set and a bijective label map. It also compares membership, GLOSH, persistence and
condensed-tree values within 1e-12 (relative), checks the exact tree structure, and checks
that row-major, column-major and strided views give identical results.
