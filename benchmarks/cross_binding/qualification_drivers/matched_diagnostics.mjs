// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Matched diagnostic host route through the public n4m npm / WASM API.
//
//   node matched_diagnostics.mjs DIST/index.js CASES.json
//
// Reads the host case file written by run_matched_diagnostic_hosts.py, calls
// the exported functions and prints each result as binary64 bit patterns.
// Labels are passed as BigInt values decoded from their two's-complement bits.
// The script contains no numerical code.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [distIndex, casesPath] = process.argv.slice(2);
const api = await import(pathToFileURL(distIndex).href);
await api.loadModule();
const spec = JSON.parse(readFileSync(casesPath, "utf8"));

const view = new DataView(new ArrayBuffer(8));
const hexDouble = (text) => { view.setBigUint64(0, BigInt(`0x${text}`)); return view.getFloat64(0); };
const doubleHex = (value) => {
    view.setFloat64(0, Number(value));
    return view.getBigUint64(0).toString(16).padStart(16, "0");
};
const doubles = (list) => Float64Array.from(list, hexDouble);
const labels = (list) => list.map((text) => BigInt.asIntN(64, BigInt(`0x${text}`)));
const matrix = (x) => ({ data: doubles(x.data), rows: x.rows, cols: x.cols });

function runCase(c) {
    switch (c.method) {
    case "diagnostics.adjusted_rand_index":
        return [1, 1, [api.preflightAdjustedRandIndex(labels(c.labels_a), labels(c.labels_b))]];
    case "diagnostics.bh_adjust":
    case "diagnostics.holm_adjust": {
        const adjust = c.method === "diagnostics.bh_adjust" ? api.statsBhAdjust : api.preflightHolmAdjust;
        // The p-values are the single column of X.
        const adjusted = Array.from(adjust(doubles(c.x.data)));
        return [adjusted.length, 1, adjusted];
    }
    case "diagnostics.cluster_jaccard_matrix": {
        const r = api.clusterJaccardMatrix(labels(c.labels_a), labels(c.labels_b), c.clusters_a, c.clusters_b);
        const values = [
            ...Array.from(r.jaccard.data, (v) => (Number.isNaN(v) ? -1 : v)),
            ...Array.from(r.intersections, Number), ...Array.from(r.sizesA, Number),
            ...Array.from(r.sizesB, Number),
        ];
        return [1, values.length, values];
    }
    case "diagnostics.group_means": {
        const x = matrix(c.x);
        const codes = labels(c.codes).map(Number);
        const { means, counts } = api.statsGroupMeans(x, codes, c.n_groups);
        const values = [];
        for (let g = 0; g < c.n_groups; ++g) {
            values.push(...means.data.slice(g * means.cols, (g + 1) * means.cols), Number(counts[g]));
        }
        return [c.n_groups, means.cols + 1, values];
    }
    case "diagnostics.linear_sum_assignment": {
        const { rowInd, colInd } = api.linearSumAssignment(matrix(c.x), c.maximize);
        return [rowInd.length, 2, Array.from(rowInd, (row, i) => [Number(row), Number(colInd[i])]).flat()];
    }
    case "diagnostics.regression_scores": {
        const r = api.statsRegressionScores(doubles(c.x.data), doubles(c.target));
        return [1, 4, [r.rmse, r.mae, r.r2, r.r2Exponent]];
    }
    case "diagnostics.factor_association_exact": {
        const r = api.statsFactorAssociationExact(labels(c.groups), doubles(c.target), c.categorical,
            c.max_arrangements);
        return [1, 4, [r.nArrangements, r.pValue, r.minimumPValue, r.maximumStatistic]];
    }
    case "diagnostics.correlation_test": {
        const r = api.statsCorrelationTest(doubles(c.x.data), doubles(c.target), c.correlation,
            c.permutations, BigInt(`0x${c.seed_hex}`));
        return [1, 7, [r.coefficient, r.nDistinctX, r.nDistinctY, r.log10DistinctPermutations, r.pValue,
            r.nAtLeastObserved, r.nPermutationsExecuted]];
    }
    case "diagnostics.energy_distance": {
        const r = api.statsEnergyDistance(matrix(c.x), labels(c.codes).map(Number), c.n_groups,
            c.permutations, BigInt(`0x${c.seed_hex}`));
        const values = [...r.energy, ...r.meanDistances, r.statistic, r.log10DistinctPermutations, r.pValue,
            r.nAtLeastObserved, r.nPermutationsExecuted];
        return [1, values.length, values];
    }
    case "diagnostics.permdisp": {
        const r = api.statsPermdisp(matrix(c.x), labels(c.codes), c.permutations, BigInt(`0x${c.seed_hex}`));
        // Distances are reported as value times 2^distanceExponent.
        const scale = 2 ** r.distanceExponent;
        const values = [...Array.from(r.distances, (v) => v * scale),
            ...Array.from(r.groupMeanDistances, (v) => v * scale), r.f, r.df1, r.df2, r.nGroups,
            r.log10DistinctPermutations, r.pValue, r.nAtLeastObserved, r.nPermutationsExecuted];
        return [1, values.length, values];
    }
    case "diagnostics.permanova": {
        const seed = BigInt(`0x${c.seed_hex}`);
        const strata = labels(c.strata);
        const freedmanLane = c.scheme === "freedman_lane";  // one code array per condition factor
        const r = freedmanLane
            ? api.statsPermanovaFreedmanLane(matrix(c.x), labels(c.codes), [strata], c.permutations, seed)
            : api.statsPermanova(matrix(c.x), labels(c.codes), c.scheme === "stratified" ? strata : undefined,
                c.permutations, seed);
        // Sums of squares are reported as value times 2^ssExponent.
        const scale = 2 ** r.ssExponent;
        const values = [...[r.ssTotal, freedmanLane ? r.ssReduced : r.ssStrata, r.ssTerm, r.ssResidual]
            .map((v) => v * scale), r.pseudoF, r.dfTerm, r.dfResidual,
            ...(freedmanLane ? [r.rankReduced] : [r.nLevels, r.nStrata]),
            r.log10DistinctPermutations, r.pValue, r.nAtLeastObserved, r.nPermutationsExecuted];
        return [1, values.length, values];
    }
    case "diagnostics.pca_monitor": {
        const r = api.statsPcaMonitor(matrix(c.x), matrix(c.monitored), c.max_components, c.n_folds,
            hexDouble(c.alpha[0]));
        const values = [...r.eigenvalues, ...r.referenceT2, ...r.referenceQ, ...r.monitoredT2, ...r.monitoredQ,
            r.t2Limit, r.qLimit, r.referenceTotalVariance, r.monitoredTotalVariance, r.centroidDistance,
            r.nBeyondT2, r.nBeyondQ, r.nBeyondEither, r.nNearT2, r.nNearQ, r.nNearEither, r.effectiveComponents];
        return [1, values.length, values];
    }
    case "diagnostics.variance_components": {
        const x = matrix(c.x), groups = labels(c.groups);
        const fit = api.statsVarianceComponentsReml(x, groups);
        const intervals = api.statsVarianceComponentsIntervals(x, groups, { confidence: 0.95, nBootstrap: 0, seed: 0n });
        // Per feature: between, within, ICC, exact within-SD lower and upper bounds.
        const values = [];
        for (let j = 0; j < x.cols; ++j) {
            values.push(fit.sigma2Between[j], fit.sigma2Within[j], fit.icc[j],
                intervals.sdChiSquare[2 * j], intervals.sdChiSquare[2 * j + 1]);
        }
        return [x.cols, 5, values];
    }
    case "diagnostics.explain.linear_shap": {
        const groups = labels(c.feature_group).map(Number);
        const r = api.linearShap({
            X: matrix(c.x), coefficients: matrix(c.coefficients), intercept: doubles(c.intercept),
            reference: doubles(c.reference),
            grouping: groups.length ? { featureGroup: Int32Array.from(groups), nGroups: c.n_groups } : undefined,
        });
        // Attributions are [row][group][output]; expected and predictions are row-major.
        const values = [...r.attributions, ...r.expected, ...r.predictions];
        return [1, values.length, values];
    }
    case "model_selection.normalize_loss": {
        const ratios = Array.from(api.normalizeLoss(doubles(c.values), doubles(c.baselines)));
        return [ratios.length, 1, ratios];
    }
    default:
        throw new Error(`No matched host profile for ${c.method}`);
    }
}

for (const c of spec.cases) {
    try {
        const [rows, cols, values] = runCase(c);
        if (rows * cols !== values.length) throw new Error("inconsistent output shape");
        console.log(`N4M_MATCHED\t${c.id}\t${rows}\t${cols}\t${values.map(doubleHex).join(",")}`);
    } catch (error) {
        console.log(`N4M_REFUSED\t${c.id}\t${String(error.message).replace(/[\t\n]/g, " ")}`);
    }
}
const wasm = api.getModule();
const revision = wasm.UTF8ToString(wasm.ccall("n4m_get_git_revision", "number", [], []));
console.log(`N4M_MATCHED_RUNTIME\tjs_wasm\t${distIndex}\t${revision}\t${api.version()}\t${process.version}`);
