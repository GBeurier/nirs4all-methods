// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Thin, caller-buffer wrappers for the public Methods Preflight diagnostics.
import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import { Context } from "./context.js";
import { N4mError, Status, type Matrix } from "./types.js";

export interface PreflightPcaResult {
    scores: Matrix;
    loadings: Matrix;
    /** Variances; 0 for an unresolved component. */
    eigenvalues: Float64Array;
    /** [trace(C), trace(C*C)] over the full centered covariance spectrum. */
    fullMoments: readonly [number, number];
    /** Conservative absolute accuracy threshold of the eigenvalues (16 max(n,p) eps lambda_max). */
    resolution: number;
    /** 1 when the component's variance is not above `resolution` (not rank). */
    unresolved: Uint8Array;
}

export interface PreflightRepeatabilityResult {
    pooledSd: Float64Array;
    icc: Float64Array;
    nCompleteGroups: number[];
    /** 0=computed, 1=insufficient, 2=unbalanced, 3=zero total variance. */
    bandStatus: Int32Array;
}

export interface PreflightNeighborResult {
    indices: number[];
    distances: Float64Array;
    rows: number;
    k: number;
}

export interface PreflightLocalContrastResult {
    contrast: number;
    fractionRowsWithNeighbors: number;
    observedSameClassFraction: number;
    expectedSameClassFraction: number;
}

export interface HdbscanOptions {
    minClusterSize: number;
    /** Neighbors defining the core distance, the row itself included (scikit-learn). */
    minSamples: number;
    selection?: "eom" | "leaf";
    allowSingleCluster?: boolean;
}

export interface HdbscanTreeNode {
    /** Parent node index, -1 for the root (node 0). */
    parent: number;
    size: number;
    /** Selected cluster label or -1. */
    label: number;
    lambdaBirth: number;
    lambdaDeath: number;
    stability: number;
}

export interface HdbscanResult {
    /** -1 = noise; clusters 0..nClusters-1. */
    labels: number[];
    /** scikit-learn probabilities_: a membership strength, not a probability. */
    membership: Float64Array;
    /** GLOSH outlier scores in [0, 1]. */
    outlierScores: Float64Array;
    nClusters: number;
    /** scikit-learn-contrib/hdbscan cluster_persistence_, one value per label. */
    persistence: Float64Array;
    tree: HdbscanTreeNode[];
}

export interface PreflightFactorAssociationResult {
    /** eta^2 (continuous) or Cramer's V (categorical); NaN when undefined. */
    effectSize: number;
    /** One-way ANOVA F or Pearson chi-square; NaN when undefined. */
    statistic: number;
    df1: number;
    df2: number;
    nLevels: number;
    nTargetValues: number;
    /** log10 upper bound on distinct permutation outcomes. */
    log10DistinctPermutations: number;
    /** Monte Carlo (1+b)/(1+B); NaN without permutations. */
    pValue: number;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
}

export interface StatsCorrelationTestResult {
    /** Pearson r or Spearman rho; NaN when x or y is constant. */
    coefficient: number;
    nDistinctX: number;
    nDistinctY: number;
    /** log10 upper bound on distinct permutation outcomes. */
    log10DistinctPermutations: number;
    /** Two-sided Monte Carlo (1+b)/(1+B); NaN without permutations. */
    pValue: number;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
}

export interface StatsExactPermutationResult {
    /** Number N of distinct arrangements enumerated. */
    nArrangements: number;
    /** Exact p-value #{T >= T_obs}/N; NaN when the statistic is undefined. */
    pValue: number;
    /** Smallest attainable exact p-value #{T >= T_max}/N. */
    minimumPValue: number;
    maximumStatistic: number;
}

export interface PermanovaResult {
    /** Sums of squares are ss* x 2^ssExponent; 0 when they are normal doubles. */
    ssExponent: number;
    ssTotal: number;
    /** Between-strata SS (0 without strata). */
    ssStrata: number;
    /** SS of the term given the strata (additive strata + term model). */
    ssTerm: number;
    ssResidual: number;
    r2: number;
    partialR2: number;
    pseudoF: number;
    /** Identifiable term df: levels - connected components; 0 when aliased. */
    dfTerm: number;
    dfResidual: number;
    nLevels: number;
    nStrata: number;
    /** log10 of the distinct within-strata level assignments. */
    log10DistinctPermutations: number;
    /** Monte Carlo (1+b)/(1+B); NaN without an executed test. */
    pValue: number;
    /** Error estimate of the residual SS divided by it (+Infinity when the
     * residual SS is 0; NaN when the pseudo-F has no df). */
    residualResolution: number;
    /** True when the residual SS is not resolved above rounding
     * (residualResolution >= 1): the pseudo-F is published but unresolved. */
    fNumericallyUnresolved: boolean;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
}

export interface FreedmanLaneResult {
    /** Sums of squares are ss* x 2^ssExponent; 0 when they are normal doubles. */
    ssExponent: number;
    ssTotal: number;
    /** Model SS of the reduced design (intercept + condition main effects). */
    ssReduced: number;
    /** SS(full) - SS(reduced). */
    ssTerm: number;
    ssResidual: number;
    r2: number;
    partialR2: number;
    pseudoF: number;
    /** rank(full) - rank(reduced); 0 when aliased with the conditions. */
    dfTerm: number;
    dfResidual: number;
    rankReduced: number;
    log10DistinctPermutations: number;
    pValue: number;
    /** Error estimate of the residual SS divided by it (+Infinity when the
     * residual SS is 0; NaN when the pseudo-F has no df). */
    residualResolution: number;
    /** True when the residual SS is not resolved above rounding
     * (residualResolution >= 1): the pseudo-F is published but unresolved. */
    fNumericallyUnresolved: boolean;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
}

export interface PermdispResult {
    /** Distances are distances x 2^distanceExponent; 0 when normal doubles. */
    distanceExponent: number;
    /** Euclidean distance of each row to its group centroid. */
    distances: Float64Array;
    /** Mean distance per group, in ascending group-code order. */
    groupMeanDistances: Float64Array;
    f: number;
    df1: number;
    df2: number;
    nGroups: number;
    log10DistinctPermutations: number;
    pValue: number;
    /** Error estimate of the within SS of the distances divided by it. */
    residualResolution: number;
    /** True when F is published but not resolved above rounding. */
    fNumericallyUnresolved: boolean;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
}

function validatePermutation(nPermutations: number, seed: number | bigint): bigint {
    if (!Number.isInteger(nPermutations) || nPermutations < 0 || nPermutations > 1_000_000) {
        throw new RangeError("permutation count must be an integer in [0, 1000000]");
    }
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    return seed64;
}

export interface VarianceComponentsRemlResult {
    /** REML s2_between per feature (NaN when undefined). */
    sigma2Between: Float64Array;
    sigma2Within: Float64Array;
    /** ICC(1) = s2b / (s2b + s2w). */
    icc: Float64Array;
    /** Restricted log-likelihood, statsmodels MixedLM convention. */
    logLikelihood: Float64Array;
    nGroups: number[];
    nObservations: number[];
    /** Local maxima of the restricted likelihood compared. */
    remlCandidates: number[];
    bisectionIterations: number[];
    /** 0 interior, 1 insufficient, 2 s2b=0 boundary, 3 zero total variance,
     * 4 s2w=0 boundary, 5 not converged. */
    status: Int32Array;
}

export interface VarianceComponentsIntervalsResult {
    /** Exact chi-square interval of the within-group SD, [lower, upper] per feature. */
    sdChiSquare: Float64Array;
    /** Exact F interval of the balanced ANOVA ICC(1,1); NaN when unbalanced. */
    iccExactF: Float64Array;
    /** Cluster-bootstrap percentile interval of the pooled within-group SD. */
    sdBootstrap: Float64Array;
    /** Cluster-bootstrap percentile interval of the REML ICC(1). */
    iccBootstrap: Float64Array;
    nValidReplicates: number[];
}

function validateMatrix(X: Matrix): void {
    if (!Number.isSafeInteger(X.rows) || !Number.isSafeInteger(X.cols) ||
        X.rows < 1 || X.cols < 1 || X.data.length !== X.rows * X.cols) {
        throw new RangeError("invalid diagnostic matrix dimensions");
    }
}

/** Integer in [lo, hi] and representable as a C int32_t (Emscripten passes
 * "number" arguments as 32-bit integers and would wrap larger values). */
function isInt32In(value: number, lo: number, hi: number): boolean {
    return Number.isInteger(value) && value >= -0x80000000 && value <= 0x7fffffff &&
        value >= lo && value <= hi;
}

/** Validated Savitzky-Golay domain of the native noise proxy. */
const NOISE_PROXY_MAX_WINDOW = 1001;
const NOISE_PROXY_MAX_POLYORDER = 10;

function validateGroupIds(values: readonly (number | bigint)[]): void {
    for (const value of values) {
        if (typeof value === "number" && !Number.isSafeInteger(value)) {
            throw new RangeError("group IDs supplied as numbers must be safe integers");
        }
        const id = BigInt(value);
        if (id < -(1n << 63n) || id >= (1n << 63n)) {
            throw new RangeError("group ID is outside signed int64 range");
        }
    }
}

class NativeScope {
    readonly ctx = Context.create();
    private readonly releases: Array<() => void> = [];

    alloc(bytes: number): number {
        if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0x7fffffff) {
            throw new RangeError("diagnostic buffer exceeds WASM allocation limit");
        }
        const m = getModule();
        const ptr = m._malloc(Math.max(1, bytes));
        if (ptr === 0) throw new N4mError(Status.ERR_OUT_OF_MEMORY, "WASM allocation failed");
        this.releases.push(() => m._free(ptr));
        return ptr;
    }

    matrix(data: Float64Array, rows: number, cols: number): ReturnType<typeof makeMatrixView> {
        const v = makeMatrixView(data, rows, cols);
        this.releases.push(v.free);
        return v;
    }

    i64(values: readonly (number | bigint)[]): number {
        const ptr = this.alloc(values.length * 8);
        const dv = new DataView(getModule().HEAPU8.buffer);
        for (let i = 0; i < values.length; i++) {
            dv.setBigInt64(ptr + i * 8, BigInt(values[i]!), true);
        }
        return ptr;
    }

    close(): void {
        for (let i = this.releases.length - 1; i >= 0; --i) this.releases[i]!();
        this.ctx.destroy();
    }
}

function copyF64(ptr: number, n: number): Float64Array {
    return new Float64Array(getModule().HEAPF64.slice(ptr / 8, ptr / 8 + n));
}

/** Centered PCA (exact Gram eigendecomposition in Methods). Output matrices are row-major. */
export function preflightPca(X: Matrix, k: number): PreflightPcaResult {
    validateMatrix(X);
    if (!isInt32In(k, 1, Math.min(X.rows, X.cols))) {
        throw new RangeError("invalid PCA component count");
    }
    const m = getModule();
    const scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const scores = scope.matrix(new Float64Array(X.rows * k), X.rows, k);
        const loadings = scope.matrix(new Float64Array(k * X.cols), k, X.cols);
        const eigen = scope.alloc(k * 8), moments = scope.alloc(16);
        const resolution = scope.alloc(8), unresolved = scope.alloc(k);
        const st = m.ccall("n4m_preflight_pca_compute_resolved", "number",
            ["number", "number", "number", "number", "number", "number", "number", "number",
             "number"],
            [ctx.handle, x.viewPtr, k, scores.viewPtr, loadings.viewPtr, eigen, moments,
             resolution, unresolved]) as number;
        checkStatus(st, ctx.handle);
        return {
            scores: {data: copyF64(scores.dataPtr, X.rows * k), rows: X.rows, cols: k},
            loadings: {data: copyF64(loadings.dataPtr, k * X.cols), rows: k, cols: X.cols},
            eigenvalues: copyF64(eigen, k),
            fullMoments: [m.HEAPF64[moments / 8]!, m.HEAPF64[moments / 8 + 1]!],
            resolution: m.HEAPF64[resolution / 8]!,
            unresolved: m.HEAPU8.slice(unresolved, unresolved + k),
        };
    } finally {
        scope.close();
    }
}

/** Per-feature pooled repeatability and balanced ICC(1,1). */
export function preflightRepeatability(X: Matrix,
    groupIds: readonly (number | bigint)[], validMask?: Uint8Array): PreflightRepeatabilityResult {
    validateMatrix(X);
    if (groupIds.length !== X.rows || (validMask && validMask.length !== X.data.length)) {
        throw new RangeError("repeatability group or mask length mismatch");
    }
    validateGroupIds(groupIds);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const groups = scope.i64(groupIds);
        const mask = validMask ? scope.alloc(validMask.length) : 0;
        const sd = scope.alloc(X.cols * 8), icc = scope.alloc(X.cols * 8);
        const counts = scope.alloc(X.cols * 8), status = scope.alloc(X.cols * 4);
        if (validMask) m.HEAPU8.set(validMask, mask);
        const st = m.ccall("n4m_preflight_repeatability_compute", "number",
            Array(8).fill("number"),
            [ctx.handle, x.viewPtr, groups, mask, sd, icc, counts, status]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            pooledSd: copyF64(sd, X.cols), icc: copyF64(icc, X.cols),
            nCompleteGroups: Array.from({length: X.cols}, (_, j) =>
                Number(dv.getBigInt64(counts + j * 8, true))),
            bandStatus: new Int32Array(m.HEAP32.slice(status / 4, status / 4 + X.cols)),
        };
    } finally {
        scope.close();
    }
}

/** Finite-value summary: count, min, max, mean, sample SD, Q1, median, Q3. */
export function preflightSummary(values: Float64Array, validMask?: Uint8Array): Float64Array {
    if (validMask && validMask.length !== values.length) throw new RangeError("summary mask length mismatch");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const input = scope.alloc(values.length * 8);
        const mask = validMask ? scope.alloc(validMask.length) : 0;
        const out = scope.alloc(64);
        m.HEAPF64.set(values, input / 8);
        if (validMask) m.HEAPU8.set(validMask, mask);
        const st = m.ccall("n4m_preflight_summary_compute", "number",
            ["number", "number", "number", "i64", "number"],
            [ctx.handle, input, mask, BigInt(values.length), out]) as number;
        checkStatus(st, ctx.handle);
        return copyF64(out, 8);
    } finally {
        scope.close();
    }
}

/** Euclidean reference neighbors, optionally excluding equal group IDs. */
export function preflightNearestNeighbors(query: Matrix, reference: Matrix, k: number,
    queryGroups?: readonly (number | bigint)[],
    referenceGroups?: readonly (number | bigint)[]): PreflightNeighborResult {
    validateMatrix(query); validateMatrix(reference);
    if (query.cols !== reference.cols || !isInt32In(k, 1, 0x7fffffff) ||
        (queryGroups === undefined) !== (referenceGroups === undefined) ||
        (queryGroups && queryGroups.length !== query.rows) ||
        (referenceGroups && referenceGroups.length !== reference.rows)) {
        throw new RangeError("invalid neighbor shapes, groups or k");
    }
    if (queryGroups) validateGroupIds(queryGroups);
    if (referenceGroups) validateGroupIds(referenceGroups);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const q = scope.matrix(query.data, query.rows, query.cols);
        const r = scope.matrix(reference.data, reference.rows, reference.cols);
        const qg = queryGroups ? scope.i64(queryGroups) : 0;
        const rg = referenceGroups ? scope.i64(referenceGroups) : 0;
        const len = query.rows * k;
        const idx = scope.alloc(len * 8), dist = scope.alloc(len * 8);
        const st = m.ccall("n4m_preflight_nearest_neighbors", "number",
            Array(8).fill("number"),
            [ctx.handle, q.viewPtr, r.viewPtr, qg, rg, k, idx, dist]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            indices: Array.from({length: len}, (_, j) => Number(dv.getBigInt64(idx + j * 8, true))),
            distances: copyF64(dist, len), rows: query.rows, k,
        };
    } finally {
        scope.close();
    }
}

/** Local Y coherence using an existing row-major n x k neighbor-index table. */
export function preflightLocalContrast(targets: Float64Array,
    neighborIndices: readonly (number | bigint)[], k: number,
    categorical: boolean, groupIds?: readonly (number | bigint)[]): PreflightLocalContrastResult {
    if (!isInt32In(k, 1, 0x7fffffff) || targets.length < 1 ||
        neighborIndices.length !== targets.length * k ||
        (groupIds && groupIds.length !== targets.length)) {
        throw new RangeError("invalid local contrast dimensions or groups");
    }
    validateGroupIds(neighborIndices);
    if (groupIds) validateGroupIds(groupIds);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const y = scope.alloc(targets.length * 8);
        const neighbors = scope.i64(neighborIndices);
        const groups = groupIds ? scope.i64(groupIds) : 0;
        const out = scope.alloc(32);
        m.HEAPF64.set(targets, y / 8);
        const st = m.ccall("n4m_preflight_local_contrast", "number",
            ["number", "number", "number", "number", "i64", "number", "number", "number"],
            [ctx.handle, y, neighbors, groups, BigInt(targets.length), k,
                categorical ? 1 : 0, out]) as number;
        checkStatus(st, ctx.handle);
        const result = copyF64(out, 4);
        return {
            contrast: result[0]!, fractionRowsWithNeighbors: result[1]!,
            observedSameClassFraction: result[2]!, expectedSameClassFraction: result[3]!,
        };
    } finally {
        scope.close();
    }
}

/** Euclidean HDBSCAN* (scikit-learn 1.9.1 semantics, stable MST tie order). */
export function clusterHdbscan(X: Matrix, options: HdbscanOptions): HdbscanResult {
    validateMatrix(X);
    const {minClusterSize, minSamples} = options;
    if (X.rows < 2 || !Number.isSafeInteger(minClusterSize) || minClusterSize < 2 ||
        !Number.isSafeInteger(minSamples) || minSamples < 1 || minSamples > X.rows) {
        throw new RangeError("invalid HDBSCAN dimensions or parameters");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const perRow = () => scope.alloc(X.rows * 8);
        const labels = perRow(), membership = perRow(), outlier = perRow();
        const persistence = perRow(), parent = perRow(), size = perRow(), label = perRow();
        const birth = perRow(), death = perRow(), stability = perRow();
        const nClusters = scope.alloc(8), nNodes = scope.alloc(8);
        const st = m.ccall("n4m_cluster_hdbscan", "number",
            ["number", "number", "i64", "i64", "number", "number", ...Array(12).fill("number")],
            [ctx.handle, x.viewPtr, BigInt(minClusterSize), BigInt(minSamples),
                options.selection === "leaf" ? 1 : 0, options.allowSingleCluster ? 1 : 0,
                labels, membership, outlier, nClusters, persistence, nNodes, parent, size, label,
                birth, death, stability]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        const i64 = (ptr: number, n: number) =>
            Array.from({length: n}, (_, j) => Number(dv.getBigInt64(ptr + j * 8, true)));
        const k = Number(dv.getBigInt64(nNodes, true));
        const clusters = Number(dv.getBigInt64(nClusters, true));
        const parents = i64(parent, k), sizes = i64(size, k), treeLabels = i64(label, k);
        const births = copyF64(birth, k), deaths = copyF64(death, k);
        const stabilities = copyF64(stability, k);
        return {
            labels: i64(labels, X.rows),
            membership: copyF64(membership, X.rows),
            outlierScores: copyF64(outlier, X.rows),
            nClusters: clusters,
            persistence: copyF64(persistence, clusters),
            tree: Array.from({length: k}, (_, j) => ({
                parent: parents[j]!, size: sizes[j]!, label: treeLabels[j]!,
                lambdaBirth: births[j]!, lambdaDeath: deaths[j]!, stability: stabilities[j]!,
            })),
        };
    } finally {
        scope.close();
    }
}

/** Adjusted Rand index; NaN for n<2 or identical trivial partitions. Noise is an ordinary label. */
export function preflightAdjustedRandIndex(a: readonly (number | bigint)[],
    b: readonly (number | bigint)[]): number {
    if (a.length !== b.length) throw new RangeError("ARI label length mismatch");
    validateGroupIds(a); validateGroupIds(b);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const pa = scope.i64(a), pb = scope.i64(b), out = scope.alloc(8);
        const st = m.ccall("n4m_preflight_adjusted_rand_index", "number",
            ["number", "number", "number", "i64", "number"],
            [ctx.handle, pa, pb, BigInt(a.length), out]) as number;
        checkStatus(st, ctx.handle);
        return m.HEAPF64[out / 8]!;
    } finally {
        scope.close();
    }
}

export interface PreflightNoiseProxyResult {
    /** sqrt(mean residual^2)/gain per feature; NaN at edges or without rows. */
    bandNoise: Float64Array;
    bandCounts: number[];
    /** Root mean square over every evaluable residual cell, divided by gain. */
    pooled: number;
    /** Residual gain sqrt(sum((delta - weights)^2)) for unit white noise. */
    gain: number;
}

export interface PreflightPairsResult {
    /** Row-major listed pairs: [query, reference] for each listed pair. */
    pairs: number[];
    distances: Float64Array;
    queryFlags: Uint8Array;
    referenceFlags: Uint8Array;
    totalPairs: number;
    candidatePairs: number;
}

export interface PreflightSnvResult {
    /** Row-major SNV rows (population SD), or group means when groups are given. */
    matrix: Matrix;
    /** Per output row, a first-order bound on the absolute rounding error of each entry. */
    errorBounds: Float64Array;
}

/**
 * SNV with rounding bounds (ABI 2.20 n4m_preflight_snv_compute). With
 * `groupIds` (dense codes 0..nGroups-1, every group non-empty), each output
 * row is the equal-weight mean of the SNV rows of one group.
 */
export function preflightSnv(X: Matrix, groupIds?: readonly (number | bigint)[],
    nGroups?: number): PreflightSnvResult {
    validateMatrix(X);
    const groups = groupIds ? nGroups : X.rows;
    if (X.cols < 2 || groups === undefined || !isInt32In(groups, 1, X.rows) ||
        (groupIds && groupIds.length !== X.rows) || (!groupIds && nGroups !== undefined &&
            nGroups !== X.rows)) {
        throw new RangeError("invalid SNV shape or groups");
    }
    if (groupIds) validateGroupIds(groupIds);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const out = scope.matrix(new Float64Array(groups * X.cols), groups, X.cols);
        const gid = groupIds ? scope.i64(groupIds) : 0;
        const bounds = scope.alloc(groups * 8);
        const st = m.ccall("n4m_preflight_snv_compute", "number",
            ["number", "number", "number", "i64", "number", "number"],
            [ctx.handle, x.viewPtr, gid, BigInt(groups), out.viewPtr, bounds]) as number;
        checkStatus(st, ctx.handle);
        return {
            matrix: {data: copyF64(out.dataPtr, groups * X.cols), rows: groups, cols: X.cols},
            errorBounds: copyF64(bounds, groups),
        };
    } finally {
        scope.close();
    }
}

/** Savitzky-Golay smoothing-residual noise proxy; interior features only. */
export function preflightNoiseProxy(X: Matrix, windowLength: number, polyorder: number,
    validMask?: Uint8Array): PreflightNoiseProxyResult {
    validateMatrix(X);
    if (!isInt32In(windowLength, 3, Math.min(NOISE_PROXY_MAX_WINDOW, X.cols)) ||
        windowLength % 2 === 0 ||
        !isInt32In(polyorder, 0, Math.min(NOISE_PROXY_MAX_POLYORDER, windowLength - 2)) ||
        (validMask && validMask.length !== X.data.length)) {
        throw new RangeError(
            "noise proxy needs an odd window in [3, min(1001, cols)], " +
            "polyorder in [0, min(10, window - 2)] and a matching mask");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const mask = validMask ? scope.alloc(validMask.length) : 0;
        const band = scope.alloc(X.cols * 8), counts = scope.alloc(X.cols * 8);
        const out = scope.alloc(16);
        if (validMask) m.HEAPU8.set(validMask, mask);
        const st = m.ccall("n4m_preflight_noise_proxy_compute", "number",
            Array(8).fill("number"),
            [ctx.handle, x.viewPtr, mask, windowLength, polyorder, band, counts, out]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            bandNoise: copyF64(band, X.cols),
            bandCounts: Array.from({length: X.cols}, (_, j) =>
                Number(dv.getBigInt64(counts + j * 8, true))),
            pooled: m.HEAPF64[out / 8]!, gain: m.HEAPF64[out / 8 + 1]!,
        };
    } finally {
        scope.close();
    }
}

/**
 * Row pairs with root-mean-square feature difference <= tolerance. Without a
 * reference, query rows are compared with each other (i < h).
 */
export function preflightPairsWithinTolerance(query: Matrix, tolerance: number,
    maxPairs: number, reference?: Matrix,
    queryGroups?: readonly (number | bigint)[],
    referenceGroups?: readonly (number | bigint)[]): PreflightPairsResult {
    validateMatrix(query);
    if (reference) validateMatrix(reference);
    if (!Number.isSafeInteger(maxPairs) || maxPairs < 0 ||
        (reference && reference.cols !== query.cols) ||
        (queryGroups && queryGroups.length !== query.rows) ||
        (reference && (queryGroups === undefined) !== (referenceGroups === undefined)) ||
        (referenceGroups && (!reference || referenceGroups.length !== reference.rows))) {
        throw new RangeError("invalid pair shapes, groups or listing budget");
    }
    if (queryGroups) validateGroupIds(queryGroups);
    if (referenceGroups) validateGroupIds(referenceGroups);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const q = scope.matrix(query.data, query.rows, query.cols);
        const r = reference ? scope.matrix(reference.data, reference.rows, reference.cols) : undefined;
        const qg = queryGroups ? scope.i64(queryGroups) : 0;
        const rg = referenceGroups ? scope.i64(referenceGroups) : 0;
        const idx = maxPairs ? scope.alloc(maxPairs * 16) : 0;
        const dist = maxPairs ? scope.alloc(maxPairs * 8) : 0;
        const qf = scope.alloc(query.rows);
        const rf = reference ? scope.alloc(reference.rows) : 0;
        const counts = scope.alloc(16);
        const st = m.ccall("n4m_preflight_pairs_within_tolerance", "number",
            ["number", "number", "number", "number", "number", "number", "i64",
                "number", "number", "number", "number", "number"],
            [ctx.handle, q.viewPtr, r ? r.viewPtr : 0, qg, rg, tolerance, BigInt(maxPairs),
                idx, dist, qf, rf, counts]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        const total = Number(dv.getBigInt64(counts, true));
        const listed = Math.min(total, maxPairs);
        return {
            pairs: Array.from({length: listed * 2}, (_, j) => Number(dv.getBigInt64(idx + j * 8, true))),
            distances: copyF64(dist, listed),
            queryFlags: new Uint8Array(m.HEAPU8.slice(qf, qf + query.rows)),
            referenceFlags: reference ? new Uint8Array(m.HEAPU8.slice(rf, rf + reference.rows))
                : new Uint8Array(0),
            totalPairs: total,
            candidatePairs: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

/** Factor-target association over exchangeable units with seeded permutations.
 * The seed is an unsigned 64-bit integer, 0 by default; pass a bigint above 2^53. */
export function preflightFactorAssociation(factorCodes: readonly (number | bigint)[],
    targets: Float64Array, categorical: boolean, nPermutations: number,
    seed: number | bigint = 0): PreflightFactorAssociationResult {
    if (factorCodes.length !== targets.length || targets.length < 2 ||
        !isInt32In(nPermutations, 0, 1_000_000)) {
        throw new RangeError("invalid association dimensions or permutation count");
    }
    validateGroupIds(factorCodes);
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const codes = scope.i64(factorCodes);
        const y = scope.alloc(targets.length * 8);
        const out = scope.alloc(64), counts = scope.alloc(16);
        m.HEAPF64.set(targets, y / 8);
        const st = m.ccall("n4m_preflight_factor_association", "number",
            ["number", "number", "number", "i64", "number", "number", "i64", "number", "number"],
            [ctx.handle, codes, y, BigInt(targets.length), categorical ? 1 : 0,
                nPermutations, seed64, out, counts]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 8);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            effectSize: r[0]!, statistic: r[1]!, df1: r[2]!, df2: r[3]!,
            nLevels: r[4]!, nTargetValues: r[5]!, log10DistinctPermutations: r[6]!,
            pValue: r[7]!,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

/** Holm step-down adjusted p-values for one hypothesis family. */
export function preflightHolmAdjust(pValues: Float64Array): Float64Array {
    if (pValues.length < 1) throw new RangeError("Holm family must not be empty");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const input = scope.alloc(pValues.length * 8), out = scope.alloc(pValues.length * 8);
        m.HEAPF64.set(pValues, input / 8);
        const st = m.ccall("n4m_preflight_holm_adjust", "number",
            ["number", "number", "i64", "number"],
            [ctx.handle, input, BigInt(pValues.length), out]) as number;
        checkStatus(st, ctx.handle);
        return copyF64(out, pValues.length);
    } finally {
        scope.close();
    }
}

/** Pearson or Spearman correlation over exchangeable units with a seeded
 * two-sided permutation test of y. The seed is an unsigned 64-bit integer,
 * 0 by default; pass a bigint above 2^53. */
export function statsCorrelationTest(x: Float64Array, y: Float64Array,
    method: "pearson" | "spearman", nPermutations: number,
    seed: number | bigint = 0): StatsCorrelationTestResult {
    if (x.length !== y.length || x.length < 2 || (method !== "pearson" && method !== "spearman") ||
        !Number.isInteger(nPermutations) || nPermutations < 0 || nPermutations > 1_000_000) {
        throw new RangeError("invalid correlation dimensions, method or permutation count");
    }
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const xs = scope.alloc(x.length * 8), ys = scope.alloc(y.length * 8);
        const out = scope.alloc(40), counts = scope.alloc(16);
        m.HEAPF64.set(x, xs / 8);
        m.HEAPF64.set(y, ys / 8);
        const st = m.ccall("n4m_stats_correlation_test", "number",
            ["number", "number", "number", "i64", "number", "number", "i64", "number", "number"],
            [ctx.handle, xs, ys, BigInt(x.length), method === "spearman" ? 1 : 0,
                nPermutations, seed64, out, counts]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 5);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            coefficient: r[0]!, nDistinctX: r[1]!, nDistinctY: r[2]!,
            log10DistinctPermutations: r[3]!, pValue: r[4]!,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

/** Benjamini-Hochberg step-up adjusted p-values for one hypothesis family. */
export function statsBhAdjust(pValues: Float64Array): Float64Array {
    if (pValues.length < 1) throw new RangeError("Benjamini-Hochberg family must not be empty");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const input = scope.alloc(pValues.length * 8), out = scope.alloc(pValues.length * 8);
        m.HEAPF64.set(pValues, input / 8);
        const st = m.ccall("n4m_stats_bh_adjust", "number",
            ["number", "number", "i64", "number"],
            [ctx.handle, input, BigInt(pValues.length), out]) as number;
        checkStatus(st, ctx.handle);
        return copyF64(out, pValues.length);
    } finally {
        scope.close();
    }
}

function exactResult(out: number): StatsExactPermutationResult {
    const r = copyF64(out, 4);
    return { nArrangements: r[0]!, pValue: r[1]!, minimumPValue: r[2]!, maximumStatistic: r[3]! };
}

/** Exact permutation distribution of the factor-target association statistic
 * (eta^2 or Cramer's V^2) by enumerating distinct arrangements. */
export function statsFactorAssociationExact(factorCodes: readonly (number | bigint)[],
    targets: Float64Array, categorical: boolean,
    maxArrangements: number): StatsExactPermutationResult {
    if (factorCodes.length !== targets.length || targets.length < 2 ||
        !Number.isSafeInteger(maxArrangements) || maxArrangements < 1 || maxArrangements > 10_000_000) {
        throw new RangeError("invalid exact association dimensions or arrangement budget");
    }
    validateGroupIds(factorCodes);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const codes = scope.i64(factorCodes);
        const y = scope.alloc(targets.length * 8), out = scope.alloc(32);
        m.HEAPF64.set(targets, y / 8);
        const st = m.ccall("n4m_stats_factor_association_exact", "number",
            ["number", "number", "number", "i64", "number", "i64", "number"],
            [ctx.handle, codes, y, BigInt(targets.length), categorical ? 1 : 0,
                BigInt(maxArrangements), out]) as number;
        checkStatus(st, ctx.handle);
        return exactResult(out);
    } finally {
        scope.close();
    }
}

/** Exact permutation distribution of |r| (Pearson or Spearman). */
export function statsCorrelationExact(x: Float64Array, y: Float64Array,
    method: "pearson" | "spearman", maxArrangements: number): StatsExactPermutationResult {
    if (x.length !== y.length || x.length < 2 || (method !== "pearson" && method !== "spearman") ||
        !Number.isSafeInteger(maxArrangements) || maxArrangements < 1 || maxArrangements > 10_000_000) {
        throw new RangeError("invalid exact correlation dimensions, method or arrangement budget");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const xs = scope.alloc(x.length * 8), ys = scope.alloc(y.length * 8), out = scope.alloc(32);
        m.HEAPF64.set(x, xs / 8);
        m.HEAPF64.set(y, ys / 8);
        const st = m.ccall("n4m_stats_correlation_exact", "number",
            ["number", "number", "number", "i64", "number", "i64", "number"],
            [ctx.handle, xs, ys, BigInt(x.length), method === "spearman" ? 1 : 0,
                BigInt(maxArrangements), out]) as number;
        checkStatus(st, ctx.handle);
        return exactResult(out);
    } finally {
        scope.close();
    }
}

/** PERMANOVA of one categorical term on Euclidean distances between rows,
 * optionally given strata (permutations stay inside each stratum).
 * The default seed is 0. */
export function statsPermanova(X: Matrix, termCodes: readonly (number | bigint)[],
    strataCodes: readonly (number | bigint)[] | undefined, nPermutations: number,
    seed: number | bigint = 0): PermanovaResult {
    validateMatrix(X);
    if (X.rows < 2 || termCodes.length !== X.rows ||
        (strataCodes !== undefined && strataCodes.length !== X.rows)) {
        throw new RangeError("invalid PERMANOVA dimensions");
    }
    validateGroupIds(termCodes);
    if (strataCodes) validateGroupIds(strataCodes);
    const seed64 = validatePermutation(nPermutations, seed);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const term = scope.i64(termCodes);
        const strata = strataCodes ? scope.i64(strataCodes) : 0;
        const out = scope.alloc(15 * 8), counts = scope.alloc(16), exponent = scope.alloc(4);
        const st = m.ccall("n4m_stats_permanova", "number",
            ["number", "number", "number", "number", "number", "i64", "number", "number", "number"],
            [ctx.handle, x.viewPtr, term, strata, nPermutations, seed64, out, counts,
                exponent]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 15);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            ssExponent: dv.getInt32(exponent, true),
            ssTotal: r[0]!, ssStrata: r[1]!, ssTerm: r[2]!, ssResidual: r[3]!,
            r2: r[4]!, partialR2: r[5]!, pseudoF: r[6]!, dfTerm: r[7]!, dfResidual: r[8]!,
            nLevels: r[9]!, nStrata: r[10]!, log10DistinctPermutations: r[11]!, pValue: r[12]!,
            residualResolution: r[13]!, fNumericallyUnresolved: r[14] === 1,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

/** PERMDISP (betadisper type "centroid"): distances to group centroids, their
 * one-way ANOVA F and a residual-permutation test. Not an exchangeability check.
 * The default seed is 0. */
export function statsPermdisp(X: Matrix, groupCodes: readonly (number | bigint)[],
    nPermutations: number, seed: number | bigint = 0): PermdispResult {
    validateMatrix(X);
    if (X.rows < 2 || groupCodes.length !== X.rows) {
        throw new RangeError("invalid PERMDISP dimensions");
    }
    validateGroupIds(groupCodes);
    const seed64 = validatePermutation(nPermutations, seed);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const groups = scope.i64(groupCodes);
        const distances = scope.alloc(X.rows * 8), means = scope.alloc(X.rows * 8);
        const out = scope.alloc(8 * 8), counts = scope.alloc(16), exponent = scope.alloc(4);
        const st = m.ccall("n4m_stats_permdisp", "number",
            ["number", "number", "number", "number", "i64", "number", "number", "number", "number",
                "number"],
            [ctx.handle, x.viewPtr, groups, nPermutations, seed64, distances, means, out,
                counts, exponent]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 8);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            distanceExponent: dv.getInt32(exponent, true),
            distances: copyF64(distances, X.rows),
            groupMeanDistances: copyF64(means, r[3]!),
            f: r[0]!, df1: r[1]!, df2: r[2]!, nGroups: r[3]!, log10DistinctPermutations: r[4]!,
            pValue: r[5]!, residualResolution: r[6]!, fNumericallyUnresolved: r[7] === 1,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

/** Partial PERMANOVA of a term given the additive main effects of condition
 * factors (one code array per factor), tested by Freedman-Lane permutation of
 * the reduced-model residuals. The default seed is 0. */
export function statsPermanovaFreedmanLane(X: Matrix, termCodes: readonly (number | bigint)[],
    conditionCodes: readonly (readonly (number | bigint)[])[], nPermutations: number,
    seed: number | bigint = 0): FreedmanLaneResult {
    validateMatrix(X);
    if (X.rows < 2 || termCodes.length !== X.rows || conditionCodes.length > 64 ||
        conditionCodes.some((c) => c.length !== X.rows)) {
        throw new RangeError("invalid Freedman-Lane PERMANOVA dimensions");
    }
    validateGroupIds(termCodes);
    conditionCodes.forEach(validateGroupIds);
    const seed64 = validatePermutation(nPermutations, seed);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const term = scope.i64(termCodes);
        const rowMajor: (number | bigint)[] = [];
        for (let i = 0; i < X.rows; i++) for (const c of conditionCodes) rowMajor.push(c[i]!);
        const conditions = conditionCodes.length ? scope.i64(rowMajor) : 0;
        const out = scope.alloc(14 * 8), counts = scope.alloc(16), exponent = scope.alloc(4);
        const st = m.ccall("n4m_stats_permanova_freedman_lane", "number",
            ["number", "number", "number", "number", "number", "number", "i64", "number", "number",
                "number"],
            [ctx.handle, x.viewPtr, term, conditions, conditionCodes.length, nPermutations, seed64,
                out, counts, exponent]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 14);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            ssExponent: dv.getInt32(exponent, true),
            ssTotal: r[0]!, ssReduced: r[1]!, ssTerm: r[2]!, ssResidual: r[3]!, r2: r[4]!,
            partialR2: r[5]!, pseudoF: r[6]!, dfTerm: r[7]!, dfResidual: r[8]!, rankReduced: r[9]!,
            log10DistinctPermutations: r[10]!, pValue: r[11]!,
            residualResolution: r[12]!, fNumericallyUnresolved: r[13] === 1,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
        };
    } finally {
        scope.close();
    }
}

export interface StatsEnergyDistanceResult {
    /** Row-major nGroups x nGroups energies E = 2M_ab - M_aa - M_bb (unit of X), symmetric, >= 0. */
    energy: Float64Array;
    /** Row-major absolute rounding bounds of the energies. */
    energyBounds: Float64Array;
    /** Row-major mean pairwise distances M (V-statistic, self-pairs included). */
    meanDistances: Float64Array;
    /** sum_{a<b} n_a n_b / (n_a + n_b) energy[a][b] and its rounding bound. */
    statistic: number;
    statisticBound: number;
    /** log10(n! / prod n_a!), distinct label assignments. */
    log10DistinctPermutations: number;
    /** Monte Carlo (1+b)/(1+B) under T_perm >= T - sqrt(eps)|T|; NaN without permutations. */
    pValue: number;
    /** (1+b')/(1+B) counting every numerically undecidable draw as a tie. */
    pValueConservative: number;
    nAtLeastObserved: number;
    nPermutationsExecuted: number;
    /** Draws within 2 bound(T) of the tie threshold. */
    nUndecidable: number;
}

/** Energy distance between groups of rows with a K-sample permutation test.
 * groupCodes are integers in [0, nGroups); the seed is an unsigned 64-bit
 * integer, 0 by default (pass a bigint above 2^53). The native size limits are checked
 * before any WASM allocation and raise N4mError(ERR_UNSUPPORTED); inputs
 * outside the supported numerical domain raise the same status. */
export function statsEnergyDistance(X: Matrix, groupCodes: readonly number[], nGroups: number,
    nPermutations: number, seed: number | bigint = 0): StatsEnergyDistanceResult {
    validateMatrix(X);
    if (groupCodes.length !== X.rows || !Number.isSafeInteger(nGroups) || nGroups < 2 ||
        nGroups > X.rows || groupCodes.some((c) => !Number.isInteger(c) || c < 0 || c >= nGroups)) {
        throw new RangeError("invalid energy distance groups");
    }
    const seed64 = validatePermutation(nPermutations, seed);
    const pairs = X.rows * (X.rows - 1) / 2;
    if (pairs > 20_000_000 || X.rows * X.cols > 50_000_000 || nGroups * nGroups > 10_000_000 ||
        pairs * (X.cols + nPermutations + 1) > 2.5e9) {
        throw new N4mError(Status.ERR_UNSUPPORTED,
            "energy distance exceeds its pair, cell, group or operation budget");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const codes = scope.i64(groupCodes);
        const g2 = nGroups * nGroups;
        const energy = scope.alloc(g2 * 8), bounds = scope.alloc(g2 * 8), mean = scope.alloc(g2 * 8);
        const out = scope.alloc(40), counts = scope.alloc(24);
        const st = m.ccall("n4m_stats_energy_distance", "number",
            ["number", "number", "number", "number", "number", "i64", "number", "number", "number",
                "number", "number"],
            [ctx.handle, x.viewPtr, codes, nGroups, nPermutations, seed64, energy, bounds, mean, out,
                counts]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, 5);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            energy: copyF64(energy, g2), energyBounds: copyF64(bounds, g2),
            meanDistances: copyF64(mean, g2),
            statistic: r[0]!, statisticBound: r[1]!, log10DistinctPermutations: r[2]!, pValue: r[3]!,
            pValueConservative: r[4]!,
            nAtLeastObserved: Number(dv.getBigInt64(counts, true)),
            nPermutationsExecuted: Number(dv.getBigInt64(counts + 8, true)),
            nUndecidable: Number(dv.getBigInt64(counts + 16, true)),
        };
    } finally {
        scope.close();
    }
}

export interface StatsPcaMonitorResult {
    /** First effectiveComponents eigenvalues (ddof 1), then NaN. */
    eigenvalues: Float64Array;
    /** Smallest numerical rank of the fold and full fits, capped at maxComponents. */
    effectiveComponents: number;
    /** Out-of-fold reference statistics (row i in fold i mod nFolds). */
    referenceT2: Float64Array;
    referenceQ: Float64Array;
    /** Monitored rows in the fit on every reference row. */
    monitoredT2: Float64Array;
    monitoredQ: Float64Array;
    /** Monitored rows above the T^2 limit, the Q limit, either, by more than the tolerance. */
    nBeyondT2: number;
    nBeyondQ: number;
    nBeyondEither: number;
    /** Rows within the tolerance of a limit (numerically undetermined). */
    nNearT2: number;
    nNearQ: number;
    nNearEither: number;
    /** Empirical (1 - alpha) type-7 quantiles of the out-of-fold values. */
    t2Limit: number;
    qLimit: number;
    /** Conservative relative tolerance tau = 16 m eps cond (an estimate). */
    tolerance: number;
    condition: number;
    /** Q tolerance scale S (Q tolerance = tau S). */
    qToleranceScale: number;
    /** Eigenvalue resolution 16 m eps lambda_1. */
    eigenvalueResolution: number;
    referenceTotalVariance: number;
    monitoredTotalVariance: number;
    centroidDistance: number;
    centroidSubspaceDistance: number;
    centroidResidualDistance: number;
    centroidT2: number;
    retainedFraction: number;
}

/** PCA monitoring of rows against a reference PCA with out-of-fold limits.
 * The native size limits are checked before any WASM allocation. */
export function statsPcaMonitor(reference: Matrix, monitored: Matrix, maxComponents: number,
    nFolds: number, alpha: number): StatsPcaMonitorResult {
    validateMatrix(reference);
    validateMatrix(monitored);
    if (monitored.cols !== reference.cols || !Number.isSafeInteger(maxComponents) ||
        maxComponents < 1 || !Number.isSafeInteger(nFolds) || nFolds < 2 ||
        nFolds > reference.rows || !(alpha > 0 && alpha < 1)) {
        throw new RangeError("invalid PCA monitor dimensions");
    }
    const nr = reference.rows, nm = monitored.rows, p = reference.cols;
    const small = Math.min(nr, p);
    if ((nr + nm) * p > 50_000_000 ||
        (nFolds + 1) * small * small * Math.max(nr, p) + 4 * (nr + nm) * maxComponents * p > 1e10) {
        throw new N4mError(Status.ERR_UNSUPPORTED, "PCA monitor exceeds its cell or operation budget");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const r = scope.matrix(reference.data, nr, p);
        const mo = scope.matrix(monitored.data, nm, p);
        const eigen = scope.alloc(maxComponents * 8);
        const rt = scope.alloc(nr * 8), rq = scope.alloc(nr * 8);
        const mt = scope.alloc(nm * 8), mq = scope.alloc(nm * 8);
        const k = scope.alloc(4), counts = scope.alloc(48), out = scope.alloc(13 * 8);
        const st = m.ccall("n4m_stats_pca_monitor", "number",
            ["number", "number", "number", "number", "number", "number", "number", "number",
                "number", "number", "number", "number", "number", "number"],
            [ctx.handle, r.viewPtr, mo.viewPtr, maxComponents, nFolds, alpha, eigen, rt, rq, mt,
                mq, k, counts, out]) as number;
        checkStatus(st, ctx.handle);
        const o = copyF64(out, 13);
        const dv = new DataView(m.HEAPU8.buffer);
        const count = (i: number) => Number(dv.getBigInt64(counts + 8 * i, true));
        return {
            eigenvalues: copyF64(eigen, maxComponents),
            effectiveComponents: dv.getInt32(k, true),
            referenceT2: copyF64(rt, nr), referenceQ: copyF64(rq, nr),
            monitoredT2: copyF64(mt, nm), monitoredQ: copyF64(mq, nm),
            nBeyondT2: count(0), nBeyondQ: count(1), nBeyondEither: count(2),
            nNearT2: count(3), nNearQ: count(4), nNearEither: count(5),
            t2Limit: o[0]!, qLimit: o[1]!, tolerance: o[9]!, condition: o[10]!,
            qToleranceScale: o[11]!, eigenvalueResolution: o[12]!, referenceTotalVariance: o[2]!,
            monitoredTotalVariance: o[3]!, centroidDistance: o[4]!,
            centroidSubspaceDistance: o[5]!, centroidResidualDistance: o[6]!, centroidT2: o[7]!,
            retainedFraction: o[8]!,
        };
    } finally {
        scope.close();
    }
}

function pairs(r: Float64Array, cols: number, offset: number): Float64Array {
    const out = new Float64Array(2 * cols);
    for (let j = 0; j < cols; ++j) {
        out[2 * j] = r[8 * j + offset]!;
        out[2 * j + 1] = r[8 * j + offset + 1]!;
    }
    return out;
}

/** One-way random-effects variance components by REML, per feature. */
export function statsVarianceComponentsReml(X: Matrix,
    groupIds: readonly (number | bigint)[], validMask?: Uint8Array): VarianceComponentsRemlResult {
    validateMatrix(X);
    if (groupIds.length !== X.rows || (validMask && validMask.length !== X.data.length)) {
        throw new RangeError("variance-components group or mask length mismatch");
    }
    validateGroupIds(groupIds);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const groups = scope.i64(groupIds);
        const mask = validMask ? scope.alloc(validMask.length) : 0;
        const out = scope.alloc(X.cols * 64), status = scope.alloc(X.cols * 4);
        if (validMask) m.HEAPU8.set(validMask, mask);
        const st = m.ccall("n4m_stats_variance_components_reml", "number",
            Array(6).fill("number"), [ctx.handle, x.viewPtr, groups, mask, out, status]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, X.cols * 8);
        const field = (k: number) => Float64Array.from({length: X.cols}, (_, j) => r[8 * j + k]!);
        const count = (k: number) => Array.from({length: X.cols}, (_, j) => r[8 * j + k]!);
        return {
            sigma2Between: field(0), sigma2Within: field(1), icc: field(2), logLikelihood: field(3),
            nGroups: count(4), nObservations: count(5), remlCandidates: count(6),
            bisectionIterations: count(7),
            status: new Int32Array(m.HEAP32.slice(status / 4, status / 4 + X.cols)),
        };
    } finally {
        scope.close();
    }
}

/** Exact and cluster-bootstrap confidence intervals of the same model.
 * clusterIds (optional) names the resampling unit; the seed is a uint64, 0 by default. */
export function statsVarianceComponentsIntervals(X: Matrix,
    groupIds: readonly (number | bigint)[], options: {
        confidence: number; nBootstrap: number; seed?: number | bigint;
        clusterIds?: readonly (number | bigint)[]; validMask?: Uint8Array;
    }): VarianceComponentsIntervalsResult {
    validateMatrix(X);
    const { confidence, nBootstrap, seed = 0, clusterIds, validMask } = options;
    if (groupIds.length !== X.rows || (clusterIds && clusterIds.length !== X.rows) ||
        (validMask && validMask.length !== X.data.length)) {
        throw new RangeError("variance-components group, cluster or mask length mismatch");
    }
    if (!(confidence > 0 && confidence < 1) || !Number.isInteger(nBootstrap) ||
        nBootstrap < 0 || nBootstrap > 100_000) {
        throw new RangeError("invalid confidence or bootstrap count");
    }
    validateGroupIds(groupIds);
    if (clusterIds) validateGroupIds(clusterIds);
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const groups = scope.i64(groupIds);
        const clusters = clusterIds ? scope.i64(clusterIds) : 0;
        const mask = validMask ? scope.alloc(validMask.length) : 0;
        const out = scope.alloc(X.cols * 64), valid = scope.alloc(X.cols * 8);
        if (validMask) m.HEAPU8.set(validMask, mask);
        const st = m.ccall("n4m_stats_variance_components_intervals", "number",
            ["number", "number", "number", "number", "number", "number", "number", "i64",
                "number", "number"],
            [ctx.handle, x.viewPtr, groups, clusters, mask, confidence, nBootstrap, seed64,
                out, valid]) as number;
        checkStatus(st, ctx.handle);
        const r = copyF64(out, X.cols * 8);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            sdChiSquare: pairs(r, X.cols, 0), iccExactF: pairs(r, X.cols, 2),
            sdBootstrap: pairs(r, X.cols, 4), iccBootstrap: pairs(r, X.cols, 6),
            nValidReplicates: Array.from({length: X.cols}, (_, j) =>
                Number(dv.getBigInt64(valid + j * 8, true))),
        };
    } finally {
        scope.close();
    }
}

export interface GroupMeansResult {
    /** One row per group code, in code order. */
    means: Matrix;
    counts: number[];
}

/** Equal-weight per-group column means (double-double sums): codes in
 * [0, nGroups), every group nonempty, values in the declared numerical domain
 * (nonzero |x| in [2^-256, 2^256]; a summary, so no spread limit), else N4mError. */
export function statsGroupMeans(X: Matrix, groupCodes: readonly number[],
    nGroups: number): GroupMeansResult {
    validateMatrix(X);
    if (groupCodes.length !== X.rows || !Number.isSafeInteger(nGroups) || nGroups < 1 ||
        nGroups > X.rows || groupCodes.some((c) => !Number.isSafeInteger(c))) {
        throw new RangeError("invalid group-means dimensions");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const x = scope.matrix(X.data, X.rows, X.cols);
        const codes = scope.i64(groupCodes);
        const means = scope.alloc(nGroups * X.cols * 8), counts = scope.alloc(nGroups * 8);
        const st = m.ccall("n4m_stats_group_means", "number",
            ["number", "number", "number", "i64", "number", "number"],
            [ctx.handle, x.viewPtr, codes, BigInt(nGroups), means, counts]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        return {
            means: { data: copyF64(means, nGroups * X.cols), rows: nGroups, cols: X.cols },
            counts: Array.from({ length: nGroups }, (_, i) => Number(dv.getBigInt64(counts + i * 8, true))),
        };
    } finally {
        scope.close();
    }
}

export interface RegressionScoresResult {
    rmse: number;
    mae: number;
    /** R^2 = r2 * 2^r2Exponent; NaN (undefined) when y is constant. */
    r2: number;
    /** 0 whenever R^2 is a double; otherwise R^2 = -SSE/SST is scaled. */
    r2Exponent: number;
}

/** RMSE, MAE and R² through n4m_stats_regression_scores (explicit residuals,
 * double-double sums). Inputs outside the declared numerical domain
 * (nonzero |x| in [2^-256, 2^256], spread <= 2^32) throw N4mError
 * ERR_UNSUPPORTED. */
export function statsRegressionScores(yTrue: Float64Array, yPred: Float64Array): RegressionScoresResult {
    if (yTrue.length < 1 || yTrue.length !== yPred.length) {
        throw new RangeError("regression scores need paired nonempty vectors");
    }
    const m = getModule(), scope = new NativeScope();
    try {
        const t = scope.alloc(yTrue.length * 8), p = scope.alloc(yPred.length * 8);
        m.HEAPF64.set(yTrue, t / 8);
        m.HEAPF64.set(yPred, p / 8);
        const out = scope.alloc(4 * 8);
        const st = m.ccall("n4m_stats_regression_scores", "number",
            ["number", "number", "number", "i64", "number"],
            [scope.ctx.handle, t, p, BigInt(yTrue.length), out]) as number;
        checkStatus(st, scope.ctx.handle);
        const r = copyF64(out, 4);
        return { rmse: r[0]!, mae: r[1]!, r2: r[2]!, r2Exponent: r[3]! };
    } finally {
        scope.close();
    }
}

export interface ClusterJaccardResult {
    /** Row-major nClustersA x nClustersB Jaccard indices; NaN when both clusters are empty. */
    jaccard: Matrix;
    /** Row-major |A_i ∩ B_j| counts. */
    intersections: number[];
    sizesA: number[];
    sizesB: number[];
}

export interface LinearSumAssignmentResult {
    /** min(rows, cols) pairs in increasing row order. */
    rowInd: number[];
    colInd: number[];
}

/** Cluster overlap between two partitions; negative labels are unassigned. */
export function clusterJaccardMatrix(labelsA: readonly (number | bigint)[],
    labelsB: readonly (number | bigint)[], nClustersA: number,
    nClustersB: number): ClusterJaccardResult {
    if (labelsA.length !== labelsB.length || !Number.isSafeInteger(nClustersA) || nClustersA < 0 ||
        !Number.isSafeInteger(nClustersB) || nClustersB < 0) {
        throw new RangeError("invalid Jaccard labels or cluster counts");
    }
    validateGroupIds(labelsA); validateGroupIds(labelsB);
    const cells = nClustersA * nClustersB;
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const pa = scope.i64(labelsA), pb = scope.i64(labelsB);
        const jac = scope.alloc(cells * 8), inter = scope.alloc(cells * 8);
        const sa = scope.alloc(nClustersA * 8), sb = scope.alloc(nClustersB * 8);
        const st = m.ccall("n4m_cluster_jaccard_matrix", "number",
            ["number", "number", "number", "i64", "i64", "i64", "number", "number", "number", "number"],
            [ctx.handle, pa, pb, BigInt(labelsA.length), BigInt(nClustersA), BigInt(nClustersB),
                jac, inter, sa, sb]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        const i64 = (ptr: number, n: number) =>
            Array.from({length: n}, (_, j) => Number(dv.getBigInt64(ptr + j * 8, true)));
        return {
            jaccard: {data: copyF64(jac, cells), rows: nClustersA, cols: nClustersB},
            intersections: i64(inter, cells), sizesA: i64(sa, nClustersA), sizesB: i64(sb, nClustersB),
        };
    } finally {
        scope.close();
    }
}

/** scipy.optimize.linear_sum_assignment (SciPy 1.18.1 tie order); +Infinity forbids a pair. */
export function linearSumAssignment(cost: Matrix, maximize = false): LinearSumAssignmentResult {
    validateMatrix(cost);
    const k = Math.min(cost.rows, cost.cols);
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const c = scope.matrix(cost.data, cost.rows, cost.cols);
        const rows = scope.alloc(k * 8), cols = scope.alloc(k * 8), count = scope.alloc(8);
        const st = m.ccall("n4m_linear_sum_assignment", "number",
            ["number", "number", "number", "number", "number", "number"],
            [ctx.handle, c.viewPtr, maximize ? 1 : 0, rows, cols, count]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        const i64 = (ptr: number) =>
            Array.from({length: k}, (_, j) => Number(dv.getBigInt64(ptr + j * 8, true)));
        return {rowInd: i64(rows), colInd: i64(cols)};
    } finally {
        scope.close();
    }
}

/** numpy.random.default_rng(seed).multivariate_normal(mean, cov, size=n, method="cholesky").
 * The seed is an unsigned 64-bit integer, 0 by default; pass a bigint above 2^53.
 * Returns a row-major n x d matrix. */
export function randomMultivariateNormal(mean: Float64Array, cov: Matrix, n: number,
    seed: number | bigint = 0): Matrix {
    validateMatrix(cov);
    if (cov.rows !== cov.cols || mean.length !== cov.rows || !Number.isSafeInteger(n) || n < 0) {
        throw new RangeError("invalid multivariate normal dimensions");
    }
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    const d = cov.rows;
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const c = scope.matrix(cov.data, d, d);
        const mu = scope.alloc(d * 8), out = scope.alloc(n * d * 8);
        m.HEAPF64.set(mean, mu / 8);
        const st = m.ccall("n4m_random_multivariate_normal", "number",
            ["number", "i64", "number", "number", "i64", "number"],
            [ctx.handle, seed64, mu, c.viewPtr, BigInt(n), out]) as number;
        checkStatus(st, ctx.handle);
        return {data: copyF64(out, n * d), rows: n, cols: d};
    } finally {
        scope.close();
    }
}

/** Successive numpy.random.default_rng(seed).permutation(n) draws from one generator.
 * The seed is an unsigned 64-bit integer; pass a bigint above 2^53. */
export function randomPermutations(seed: number | bigint, n: number, nPermutations: number): number[][] {
    if (!Number.isSafeInteger(n) || n < 0 || !Number.isSafeInteger(nPermutations) || nPermutations < 0) {
        throw new RangeError("invalid permutation dimensions");
    }
    if (typeof seed === "number" && !Number.isSafeInteger(seed)) {
        throw new RangeError("seeds supplied as numbers must be safe integers");
    }
    const seed64 = BigInt(seed);
    if (seed64 < 0n || seed64 >= (1n << 64n)) throw new RangeError("seed is outside uint64 range");
    const m = getModule(), scope = new NativeScope();
    try {
        const ctx = scope.ctx;
        const out = scope.alloc(n * nPermutations * 8);
        const st = m.ccall("n4m_random_permutations", "number",
            ["number", "i64", "i64", "i64", "number"],
            [ctx.handle, seed64, BigInt(n), BigInt(nPermutations), out]) as number;
        checkStatus(st, ctx.handle);
        const dv = new DataView(m.HEAPU8.buffer);
        return Array.from({length: nPermutations}, (_, b) =>
            Array.from({length: n}, (_, j) => Number(dv.getBigInt64(out + (b * n + j) * 8, true))));
    } finally {
        scope.close();
    }
}
