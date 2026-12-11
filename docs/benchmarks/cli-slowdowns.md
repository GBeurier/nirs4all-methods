# CLI slowdown and parity audit

The timing figures below record an earlier campaign screen. The <a href="../validation.html#timing-review">current timing review</a> shows the replayed measurements and timing exclusions for each category.

## Earlier direct measurements

The CLI card uses warm portable C++ and performance reference clocks. Preparation, result retrieval and output encoding are outside both clocks. Run details also retain the elapsed times of standalone binding checks and qualification references with materially different work.

The campaign has 1,145 measured CLI pairs across 225 of the 236 methods with independent references. There is one missing Local Density pair for identical inputs. The following methods have no matched CLI timing yet.

| Methods | Timing coverage gap |
| --- | --- |
| Model-agnostic SHAP, Tree SHAP, Preflight Qualification, fANOVA, Gaussian Mixed Effects | The dedicated diagnostic driver still needs an isolated C++ operator clock. fANOVA and Mixed Effects also require the analysis-enabled build. |
| OnPLS and SO-PLS | The multiblock replay needs clocks at the matched fit and held-out prediction boundaries. |
| HDBSCAN | The pinned reference's SciPy version was unavailable in the timing environment. |
| Gaussian-process PLS | The replayed reference output did not reproduce the recorded digest. |
| Exact Factor Association and Signal Type Detector | The comparison uses stored expected values or a precomputed statistical control. It provides numerical evidence without a measured independent operator. |

Variance Components now uses the single change of sign in the balanced REML profile to locate the same bisection bracket without scanning the grid. The three matched CLI fixtures went from 0.65× to 2.18× in geometric mean. The native times fell from 132–375 µs to 42–105 µs. A 720-case check against the previous library reproduced the public fit values, statuses and diagnostic counters bit for bit. The updated n4a operator ratio is 0.75×, with a pipeline ratio near 1.03×. The SDK calls still include the binding and result adaptation.

The CLI aggregate can hide an individual slowdown. These methods have at least one matched pair where the reference is faster.

| Method | CLI mean | Slowest pair | Fixture profile |
| --- | ---: | ---: | --- |
| PCR | 13.7× | 0.151× | Three heavy-tailed tall refits. |
| Wavelet PCA | 1.89× | 0.378× | Tall db4/symmetric and Haar/periodization transforms. |
| Wavelet SVD | 2.88× | 0.471× | Tall db4/symmetric transform. |
| Continuum regression | 1.65× | 0.496× | Four wide Student-t refits with one or two components. |
| Flexible PCA | 2.87× | 0.897× | Tall case with a 0.85 explained-variance target. |
| Robust SNV | 10.7× | 0.933× | Tall normal case with centering and scaling disabled. |

The catalog has 1,110 performance pairs across 215 methods. Twelve fixtures favor the reference across six methods, and nine are below 0.8×. An independent 25-sample rerun of PCR recovered all three slow cases, at 0.151–0.162×. The method mean gives equal weight to each matched fixture on this suite.

### Timing screen

The screen replayed a method's full paired CLI coverage if it had a fixture at or above 100× or below 0.8×, an aggregate CLI ratio at or above 20× with an n4a operator ratio below 1×, or a gap of at least 20× between the CLI and n4a operator ratios. It also replayed the full group of stateless spectral reference adapters after correcting their timing boundary. Including the targeted PCA Monitor and Kennard–Stone replays, this refreshed 779 CLI pairs and 79 n4a operator pairs. Fresh receipts reproduce both recorded output digests.

- **Stateless reference adapters.** The CLI now clocks the numerical function without its scikit-learn `FunctionTransformer` dispatch or no-op fit. All 241 affected pairs were replayed. Crop dropped from 133× to 3.55×, differentiation from 69× to 8.59×, and area normalization from 124× to 28.5×.
- **Reference-specific preparation.** Pandas Series construction and conversion to a list are outside Specdal's `jump_correct` clock. Adjusted Rand clocks the scikit-learn call on already relabeled inputs. PCA Monitor clocks its numerical oracle before encoding the outputs. The oracle uses exact `Fraction` arithmetic for centering and computes monitoring statistics with NumPy SVD.
- **Forced collection.** The 18 Kennard–Stone fixtures time `prospectr::kenStone` with its explicit garbage collection measured separately. The collection took about 21–26 ms in CLI and 38–55 ms in the n4a replay. The CLI mean drops from about 9,156× to 75.7× and the n4a operator mean from 277× to 2.56×. Pipeline timings include the actual collection.
- **SDK binding cost.** For the two Cluster Jaccard fixtures the standalone native call took 0.079–0.109 µs. The n4a binding call took 107–118 µs on those fixtures. The Python reference took 34–40 µs in both settings. The 396× CLI and 0.303× n4a operator results follow from those measured call boundaries.

### Four-digit CLI ratios

The previous results included 36 fixture ratios of at least 1,000× across 14 methods. Each reference path was reviewed. Thirteen pairs were rerun with the execution changes below. The reference and n4m outputs reproduced the recorded digests on every replay.

| Method | Previous CLI mean | Current CLI mean | Reference operation timed |
| --- | ---: | ---: | --- |
| Correlation test | 12,830× | 149× | NumPy centers and normalizes both vectors once, then computes the 31 or 73 seeded draws as a batch of dot products. SciPy supplies the average ranks for Spearman. |
| Correlation filter | 2,010× | 168× | One axis-wise SciPy call evaluates all nonconstant feature columns. |
| DTW | 12,558× | 154× | The NumPy timing reference computes the alignment by dynamic programming. Exhaustive path enumeration still qualifies the optimum. |
| Slope/Bias | 3,234× | 5.82× | The NumPy timing reference solves all per-feature least-squares problems together. The scikit-learn per-feature implementation still supplies numerical parity. |

The other ten methods display **Reference call timings** in CLI. Their 35 pairs retain both absolute durations. COW enumerates layouts exhaustively. PERMANOVA repeatedly solves least-squares problems during permutation. Adjusted Rand and the two regression metric bundles measure public scikit-learn call overhead on small inputs or repeated validation across several calls. Both PDS routes fit separate scikit-learn models per spectral window. The PLS GLM reference uses R formula and model objects in every fold. Axis conversion uses Astropy's quantity machinery, and Specdal performs pandas operations on each spectrum. Run details state the applicable scope for each pair.

The two correlation references were also replayed in n4a, where the permutation test uses SciPy's axis-wise `pearsonr` in one call. The n4a operator means are 5.17× for the test and 1.98× for the filter.

## Earlier binding-based screening below 0.8×

The cutoff here describes the initial screening values. All 21 selected means used the Python binding on the n4m side. The campaign measured a standalone callable in those cases. The callable can include context creation, parameter conversion, and reading the output fields from a native result handle.

The audit replayed the sealed operands on the campaign's portable CPU build and checked both output digests on every trial. It used the medians of 31 alternating warm calls after three warm-ups on the i9-12900K host, with one BLAS and OpenMP thread. The C ABI probes time calls through ctypes, including argument conversion. These times locate the work and give an upper bound on the time inside the C calls. They are diagnostic measurements outside the published CLI ratios.

The stock R alternatives for BH, Holm, group means, and balanced variance components reproduced all ten archived outputs. Their medians over eleven batches of 250 calls were 31–32 µs, 31–32 µs, 69–92 µs, and 212–509 µs respectively. The corresponding Python reference was faster on each matched fixture in this audit. The performance finding uses that reference.

| Method | CLI ratio | Diagnosis |
| --- | ---: | --- |
| PRESS by leave-one-out refitting | 0.044× | **Binding.** The 2 × 1 cases have no estimable latent component. The direct C++ call, including reading and releasing its result, took 0.66–0.69 µs using a reused context. The analytic Python reference took 3.7–3.9 µs. The Python n4m callable took about 107–108 µs. These fixtures qualify the singleton case. |
| Linear sum assignment | 0.163× | **Binding.** The C assignment call took 4.7–6.8 µs including ctypes on the 2 × 3 and 3 × 2 fixtures. SciPy took 8.5–10.7 µs. The Python n4m callable spent additional time creating a context and adapting the inputs and indices. |
| Holm adjustment | 0.398× | **Binding.** The C adjustment call took 2.9–3.3 µs for six or seven p-values. The vectorized reference took 16–17 µs. The binding creates a context and validates and converts the vectors. |
| PCA reference QC | 0.410× | **Correctable result handling.** The procedure took 34–39 µs against 99–108 µs for the reference. Enumerating its result metadata added about 62 µs before typed retrieval and Python marshalling. |
| Spectral noise proxy | 0.425× | **Correctable result handling.** The procedure took 60–87 µs against 132–152 µs for the reference. Metadata enumeration alone added 71–72 µs. |
| Spectral events QC | 0.425× | **Correctable result handling.** The procedure took 134–141 µs against 227–238 µs for the reference. Metadata enumeration added 122–123 µs for the many reported fields. |
| Moments | 0.441× | **Binding.** The raw and subset moments calls took 21–23 µs against 71–76 µs for NumPy. Context creation and copying the moment matrices into Python dominate the rest of the n4m call. |
| Normalize loss | 0.447× | **Binding.** The C call took 7–9 µs, including its domain checks. The NumPy reference took 11–27 µs. Three of the four cases exercise refusals, where exception construction adds to the Python time. |
| Cluster Jaccard matrix | 0.458× | **Binding.** The C operation took 2.7–3.2 µs versus 24–26 µs for the set-based reference. Creating a context, normalizing labels and handling result arrays account for the difference. |
| Benjamini–Hochberg adjustment | 0.461× | **Binding.** The C adjustment took 2.3–2.7 µs. The NumPy reference took about 15 µs. These small vectors make context setup and marshalling visible. |
| Variance components | 0.469× | **Correctable C++ compute.** The REML fit and interval calls together took 160–437 µs. The balanced closed-form reference took 179–189 µs. The portable solver scans and refines a profile grid that also supports unequal group sizes. A balanced-design path can use the one-way solution, with the same boundary, masking, scaling, and interval checks. |
| One-SE component selection | 0.495× | **Binding.** The procedure took 5.5–7.0 µs against 49–57 µs for the reference. Registry lookup, context creation, and extraction dominate the small fold-summary operation. |
| Spectral reference QC | 0.542× | **Correctable result handling.** The procedure took about 49 µs against 257–261 µs for the reference. Repeated metadata enumeration added 103–105 µs, followed by typed retrieval and copying. |
| Linear SHAP | 0.566× | **Binding.** The C affine attribution call took 5–7 µs against 44–86 µs for the reference. Context creation, input adaptation, and result construction dominate this small grouped or ungrouped call. |
| PLS diagnostics | 0.602× | **Binding.** The diagnostic procedure took 24–30 µs against 84–86 µs for the rank-one geometry reference. The full binding call constructs the procedure and materializes its typed outputs. |
| Signal type detector | 0.603× | **Invalid speed ratio.** The reference route reads the independently declared expected type and confidence. Eight paired CLI speed receipts were removed. Numerical comparisons and observed pipeline elapsed times remain available. |
| Source-to-target local centering | 0.621× | **Binding.** The C estimator fit and transform took 8–10 µs together. Most of the direct typed route was constructor, context, and array handling for 4- and 9-band cases. |
| Ragged summary | 0.625× | **Binding.** The C procedure took 11–12 µs, compared with about 99–107 µs for the NumPy reference. Registry lookup and adapting offsets and result fields dominate the n4m callable. |
| AOM chain scores | 0.668× | **Correctable result handling.** The procedure took 80–100 µs against 352–420 µs for the reference. Enumeration added about 161–162 µs, followed by typed retrieval and other binding work. |
| Mixup | 0.693× | **Binding.** The generic native procedure took about 7 µs on the recorded joint fixture. The timed Python paths also materialize the spectra, mixed targets and parent metadata. |
| Group means | 0.735× | **Binding.** The C grouping call took 4.8–5.8 µs against 43–45 µs for NumPy. Its end-to-end binding time includes context and NumPy array handling. |

The result-handling costs have a common cause. The Python binding walks each field through `n4m_method_result_entry`. Each call rebuilds and sorts the complete field list. Preparing that list once per immutable result is a shared optimization candidate. The profile does not show a C++ limitation for these operations. The two-observation PRESS benchmark does not establish how the general leave-one-out refit scales.

## Passing comparisons with large raw differences

An absolute difference is expressed in the output's units. The acceptance score divides each difference by its budget at that coordinate, then takes the maximum. A raw difference of `0.0009765625` for the group-means fixture at scale `1e12` gives a worst score of about `0.00000446`. The float64 ridge-grid differences have the same scale explanation. Savitzky–Golay and several baseline or spectral transforms record binary32 outputs. A difference of `2.384185791015625e-7` can occur at that precision within the declared budget.

The audit checked both `1e-8` and `10e-8` (`1e-7`). There are 77 passing rows above the first cutoff and 50 above the second. Of the 50, 18 use the binary32 budget, six are the large-scale binary64 examples, and 26 use the mixed-effects protocol. The highest score in those rows is about 0.384.

The current canonical screen also checked every portable-to-reference comparison with the replayed verdicts applied. It found 52 passing rows with an absolute delta above `1e-7` or a score at least `0.5`. The largest passing budget score is 0.862 on the sigmoid Kernel PLS held-out predictions. The separate calibration-fold comparison remains a warning for the documented reference rounding. No passing canonical comparison had a relative output difference of 0.1% or more.

The Gaussian mixed-effects protocol compares independent optimizations in the same model coordinates. The largest variance difference was `0.000689233470347772` on nested REML. Its statsmodels value is about `0.8834055`, so the field's budget is about `0.001797` and its score is about `0.384`. The validator now recomputes all 40 canonical mixed-effects scores from the recorded arrays and exposes each field's absolute and relative tolerances. The old display showed an absolute floor and a stored verdict. All 40 still pass.

The icoshift card previously included a deliberate opposite tie-break comparison in its mean. The four like-for-like CLI fixtures and four n4a fixtures agree exactly, so the parity delta is **0** in both modes. The exploratory difference of about `1.86` remains in the details under **Outside parity scope**. The rule applies to every card's parity delta.

PCA Monitor retains all three components on the 36 × 3 fixture. The held-out Q residual is theoretically zero. Its largest observed absolute difference was `3.91e-31`, and both routes returned the same monitoring counts. Dividing by the reference Q at that scale gave a 66.4% fixture difference and inflated the former card mean to 22.1%. The card uses the two fixtures with a meaningful Q scale, and the details retain the absolute error on the full-rank fixture.
