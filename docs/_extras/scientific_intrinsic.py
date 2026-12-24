"""Native intrinsic diagnostics: explicit protocols and source-backed ownership."""
_REPO = "https://github.com/GBeurier/nirs4all-methods/blob/main/"
_SOURCE = _REPO + "cpp/src/core/estimator/intrinsic_diagnostics.cpp"
_TEST = _REPO + "bindings/python/tests/test_intrinsic_diagnostics.py"
_CONTRACT = _REPO + "docs/intrinsic_diagnostics_contract.v1.json"


def entry(title, paper, principle, uses, limits, implementation):
    return dict(title=title, paper=paper, principle=principle, use_cases=uses,
                limitations=limits, implementation=implementation,
                provenance=_SOURCE + "; " + _TEST + "; " + _CONTRACT)


SCIENTIFIC_CONTENT = {
    "diagnostics_spectral_reference_qc": entry(
        "Declared-reference spectral RMS, SAM and affine residuals",
        "This descriptive protocol fixes the reference, valid coordinates, OLS normalization "
        "and finite-output availability explicitly. The least-squares reference definition is "
        "documented by NumPy: https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html.",
        "Compute RMS difference and arccos of the normalized inner product on common valid "
        "bands. Regress each spectrum against the reference with an intercept, then report "
        "offset, gain and residual RMS with denominator equal to the eligible coordinate count. "
        "Median and type-7 p95 summaries, including absolute offset and gain-minus-one, remain native.",
        "Comparing spectra against a dataset mean or a supplied calibration-only frozen reference "
        "without silently changing the reference when an evaluation batch changes.",
        "Zero norms make SAM unavailable; a constant reference makes affine coefficients "
        "unidentifiable. Pairwise-valid masks differ from column imputation. These distances "
        "do not identify a physical cause or calibrated anomaly probability.",
        "One generic native procedure over finite X plus explicit masks; supplied reference uses "
        "X_target. Bindings only marshal the existing typed parameters and named result arrays. "
        "Independent OLS, RMS/SAM and layout/mask witnesses qualify the calculation."),
    "diagnostics_spectral_events_qc": entry(
        "Declared-axis derivative events and bounded clipping",
        "A versioned descriptive threshold protocol: native first/second differences, "
        "normal-scaled MAD with a sample-standard-deviation fallback. NumPy defines the "
        "independent difference oracle: https://numpy.org/doc/stable/reference/generated/numpy.diff.html.",
        "An event exceeds threshold times row-local robust scale about the derivative median. "
        "Physical slopes divide by signed axis spacing and second derivatives account for "
        "irregular spacing; index differences are a separate mode. Native pooled counts divide "
        "only by eligible pairs/triples. Sensor clipping compares valid values to declared bounds.",
        "Detecting narrow local irregularities and declared sensor-limit occupancy while "
        "preserving valid-band denominators and distinguishing observed-extrema occupancy.",
        "A derivative event is not proof of detector splice or cosmic-ray causation. Fewer than "
        "three eligible differences cannot establish the row scale. Missing bands are not bridged. "
        "Unknown sensor bounds make clipping unavailable; observed extrema alone do not prove clipping.",
        "Native generic procedure, signed monotonic physical axis and explicit typed masks. "
        "Synthetic offset/gain, injected jumps/spikes, irregular/reversed axes and bounded-sensor "
        "witnesses are independently checked before cross-binding transport parity."),
    "diagnostics_spectral_population_events_qc": entry(
        "Population-relative derivative events per band position",
        "A versioned descriptive threshold protocol: at each band position, the normal-scaled "
        "median absolute deviation (Rousseeuw and Croux, 1993, Alternatives to the Median "
        "Absolute Deviation, https://doi.org/10.1080/01621459.1993.10476408) of the "
        "derivatives across spectra. NumPy defines the independent difference oracle: "
        "https://numpy.org/doc/stable/reference/generated/numpy.diff.html.",
        "Use the same first and second derivatives as the row-local event protocol, including "
        "signed physical slopes and the irregular-spacing second derivative. For each pair "
        "(j,j+1) or triple (j,j+1,j+2), take the rows where all bands are valid; with at least "
        "min_spectra rows, center is their median and scale is 1.4826 times their MAD. "
        "The scale floor is the median scale over evaluated positions of the same derivative "
        "order; an event is abs(d-center) > threshold*max(scale,floor). Events are attributed "
        "to band j+1. Row fractions divide by the row's evaluated positions.",
        "Flagging narrow spikes and steps that are atypical relative to the other spectra at "
        "the same band position, so that absorption features shared by the population are not "
        "reported as events, and locating events along the axis with per-band counts.",
        "Atypicality is relative to the supplied population: a mixture of instruments, "
        "products or acquisition settings widens the per-position scale and hides events, "
        "while a feature present in only a few spectra can be flagged. An event is not proof "
        "of cosmic rays, detector splices or any physical cause. Positions with fewer than "
        "min_spectra eligible spectra are not evaluated. At zero effective scale, an exact "
        "match to the median is typical and a departure larger than the rounding error of "
        "the derivative is an event. Missing bands are not bridged.",
        "One mask-aware native generic procedure sharing the declared-axis derivative helper "
        "of the row-local protocol, which is unchanged. Independent NumPy oracles validate "
        "masks, irregular physical axes, per-band attribution and pooled denominators; smooth "
        "multi-band synthetic spectra and injected spike/step witnesses check the intended contrast "
        "with row-local scaling."),
    "diagnostics_spectral_noise_proxy": entry(
        "Second-difference MAD high-frequency descriptive proxy",
        "A declared noise proxy under an approximately smooth signal, using normal-scaled MAD. "
        "SciPy documents the median absolute deviation definition used by the independent oracle: "
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html.",
        "For each row, median absolute deviation of index-space second differences is multiplied "
        "by 1.4826/sqrt(6). The sqrt(6) removes variance inflation for independent equal-variance "
        "white noise under differencing twice. Native summaries expose mean absolute amplitude, "
        "amplitude/noise and 20log10 of that positive finite ratio. Bandwise ratios divide "
        "each interior feature's absolute valid mean by its across-row second-difference MAD "
        "scale; native outputs retain their finite minimum, median and first minimum index.",
        "Describing high-frequency variation on an explicitly declared index-grid protocol "
        "and comparing that same protocol on identical populations and masks.",
        "Smooth signal structure, correlated/heteroscedastic noise and nonuniform physical "
        "sampling can invalidate an instrumental interpretation. This is not instrument SNR "
        "and is distinct from the existing SG residual/noise-gain estimator. Zero estimated "
        "noise does not create an infinite or arbitrarily large finite ratio.",
        "One mask-aware native procedure with per-row sparse availability and native global "
        "median/noise ratio and bandwise summaries. Independent NumPy reductions validate "
        "normalization, dB, masks and bandwise aggregation; "
        "no MAD or percentile is recomputed by a binding."),
    "diagnostics_local_density": entry(
        "Native Local Outlier Factor in the k-distance neighborhood",
        "Breunig, Kriegel, Ng and Sander (2000), *LOF: identifying density-based local "
        "outliers*, ACM SIGMOD Record 29(2), 93–104, https://doi.org/10.1145/335191.335388.\n\n"
        "Reference implementations: R `dbscan::lof` 1.3.0, Hahsler, Piekenbrock and Doran "
        "(2019), *dbscan: Fast Density-Based Clustering with R*, Journal of Statistical "
        "Software 91(1), 1–30, https://doi.org/10.18637/jss.v091.i01; scikit-learn 1.9.1 "
        "`sklearn.neighbors.LocalOutlierFactor`, Pedregosa et al. (2011), *Scikit-learn: "
        "Machine Learning in Python*, Journal of Machine Learning Research 12, 2825–2830, "
        "https://jmlr.org/papers/v12/pedregosa11a.html.",
        "Let $N_k(p)$ be the reference rows of $p$ at or within its $k$-distance in Euclidean "
        "distance (every tie included), $d_k(o)$ the distance of $o$ to its $k$-th nearest reference "
        "row, $\\mathrm{reach}_k(p,o)=\\max(d_k(o),d(p,o))$ and "
        "$\\mathrm{lrd}_k(p)=1/\\mathrm{mean}_{o\\in N_k(p)}\\mathrm{reach}_k(p,o)$. The score "
        "is $\\mathrm{LOF}_k(p)=\\mathrm{mean}_{o\\in N_k(p)}\\mathrm{lrd}_k(o)/\\mathrm{lrd}_k(p)$, "
        "the mean neighbor reachability density divided by the row density. Training mode scores "
        "the rows against their own neighborhoods and excludes the row itself; novelty mode "
        "fits the reference on `X_target` and scores the query rows against it. The effective "
        "$k$ is `n_neighbors` capped by the reference rows minus one, and fewer than two "
        "reference rows give no score.",
        "Comparing local density under an explicit representation, population and Euclidean "
        "distance protocol; exposing genuine LOF separately from kNN distance-ratio proxies.",
        "The default k_distance neighbourhood includes every neighbor at the k-distance, in training "
        "and novelty mode, and maps the undefined ratio of two infinite densities to 1, as "
        "`dbscan::lof` does. The sklearn preset reproduces scikit-learn: exactly k neighbors with "
        "distance ties broken by row index and 1e-10 added to the mean reachability distance. "
        "Complete data are required; distance over differing masked coordinate subsets is not inferred. "
        "LOF is neither a calibrated anomaly probability nor a physical cause label.\n\n"
        "The primary R `dbscan::lof` 1.3.0 comparison uses Euclidean distances (`minPts` "
        "equal to `n_neighbors` + 1) and the default neighbourhood. Five training cases pass with "
        "maximum absolute error 6.66e-16, including a 9 x 9 tied lattice and 25 "
        "latent-reflectance spectra on 220 channels. R `dbscan::lof` "
        "exposes training scores only; novelty scores have no published k-distance "
        "implementation and are checked against the paper's equations. The secondary "
        "scikit-learn 1.9.1 `LocalOutlierFactor` comparisons use negated scores with "
        "`preset='sklearn'` in training and novelty mode; the largest absolute error was "
        "8.88e-16. On the lattice the default neighbourhood differs from scikit-learn by up to 0.04358. "
        "Reproduce with `python -m "
        "benchmarks.cross_binding.model_references.run --library "
        "build/dev-release/cpp/src/libn4m.so --out <dir> --only diagnostics.local_density`.",
        "The generic procedure `diagnostics.local_density` (since ABI 2.20.0, no dedicated C "
        "symbol; Python `n4m.roles.LocalDensity`, R `n4m_local_density`) takes `mode` "
        "(`training` default, `novelty`), `neighbourhood` (`k_distance` default, `exactly_k`), `density_offset` (default zero), "
        "`n_neighbors` (default 20, at least 1), and an optional "
        "`valid_mask` whose entries must all be valid (incomplete data are refused). It reuses "
        "cpp/src/core/filters/_vendored/lof.c (`n4m_lof_fit_with_ties`, `n4m_lof_fit`, "
        "`n4m_lof_training_scores`, `n4m_lof_score`, brute-force neighbors) on finite "
        "Euclidean reference rows. Stock `dbscan::lof` qualifies the default neighbourhood in "
        "training mode; scikit-learn qualifies the sklearn preset in both modes."),
    "diagnostics_pca_reference_qc": entry(
        "Exact calibration-reference PCA without full covariance moments",
        "Principal-component projection under sample-covariance normalization (ddof1), with "
        "a declared numerical resolution. The independent full-SVD oracle is documented at "
        "https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html.",
        "Fit means and retained loading vectors on X_target only using the existing native "
        "exact Gram/Jacobi solver. Project calibration and query rows through that same fitted "
        "state. Retained eigenvalues use calibration score sums of squares divided by n_train-1. "
        "Q is squared resolved-subspace residual; T2 sums score squares divided by resolved eigenvalues.",
        "Train-only spectral-domain diagnostics on ordinary wide NIRS matrices, with means, "
        "loadings, eigenvalues and frozen query projection available independently of exact full moments.",
        "No implicit scaling, imputation, confidence limit or causal calibration is provided. "
        "Unresolved components do not contribute to Q/T2; zero resolved rank makes T2 unavailable. "
        "Exact full-spectrum moments remain explicitly not requested, never replaced by truncated "
        "moments. Whole-computation and peak-buffer budgets may refuse a request before allocation.",
        "The new generic procedure reuses FlexiblePCA state and native exact Gram/Jacobi kernels. "
        "Its fast randomized estimator default and serialized state remain unchanged. Independent "
        "SVD plus four real 390–541 by2151 matrices validate retained geometry and frozen state."),
}
