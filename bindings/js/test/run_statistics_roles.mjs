// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Statistics, clustering and assignment procedure roles through the real WASM transport: each
// role gives, bit for bit, the outputs of the dedicated function of the same kernel, and
// refuses unused or missing inputs and kernel-domain violations.
import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();

const grid = (rows, cols, salt = 0) => {
    const data = new Float64Array(rows * cols);
    for (let r = 0; r < rows; ++r) {
        for (let c = 0; c < cols; ++c) {
            const a = r + salt, b = c + 3 * salt;
            data[r * cols + c] = 0.5 + ((a * 7919 + b * 104729 + 13 + a * b * 31) % 1000) / 1000;
        }
    }
    return {data, rows, cols};
};
const column = (rows, salt) => grid(rows, 1, salt);
const bits = (values) => Array.from(new Uint8Array(Float64Array.from(values).buffer));
const same = (actual, expected, what) => assert.deepEqual(bits(actual), bits(expected), `${what}: bits differ`);
const matrixOf = (output) => Array.from(output.data);
const refuses = (run, pattern) => assert.throws(run, (error) => pattern === undefined || pattern.test(error.message), String(pattern));

// Adjustments.
const p = Float64Array.from([0.01, 0.04, 0.03, 0.2, 0, 1, 0.5, 0.04]);
const family = {data: p, rows: 8, cols: 1};
same(matrixOf(new n4m.BhAdjust().run(family).adjusted), n4m.statsBhAdjust(p), "bh_adjust");
same(matrixOf(new n4m.HolmAdjust().run(family).adjusted), n4m.preflightHolmAdjust(p), "holm_adjust");
for (const bad of [1.5, -0.1, NaN, 1e-310]) {
    const q = Float64Array.from(p);
    q[2] = bad;
    refuses(() => new n4m.BhAdjust().run({data: q, rows: 8, cols: 1}));
}
refuses(() => new n4m.BhAdjust().run(family, p), /not used/);
refuses(() => new n4m.HolmAdjust().run(grid(8, 2)));

// Regression scores and the correlation test.
const actual = column(17, 2), forecast = column(17, 5);
const scores = new n4m.RegressionScores().run(forecast, actual.data);
const dedicated = n4m.statsRegressionScores(actual.data, forecast.data);
same([scores.rmse, scores.mae, scores.r2_significand, scores.r2_exponent],
    [dedicated.rmse, dedicated.mae, dedicated.r2, dedicated.r2Exponent], "regression_scores");
refuses(() => new n4m.RegressionScores().run(forecast), /y/);
for (const scale of [1e-200, 3.2e-162, 1e200, 16 * Number.MIN_VALUE]) {
    const expected = Float64Array.of(0, scale);
    const predicted = {data: Float64Array.of(0, 0), rows: 2, cols: 1};
    const scaled = new n4m.RegressionScores().run(predicted, expected);
    assert.equal(scaled.r2_significand, -1);
    assert.equal(scaled.r2_exponent, 0);
    assert.equal(scaled.mae, scale / 2);
    assert.equal(new n4m.RegressionMetrics().run(predicted, expected).r2, -1);
}

// Signed association with tied ranks and a nonzero mean residual.
const truth = Float64Array.of(1, 2, 2, 4, 6);
const prediction = {data: Float64Array.of(8, 5, 5, 2, 1), rows: 5, cols: 1};
const baseMetrics = new n4m.RegressionMetrics().run(prediction, truth);
const extendedMetrics = new n4m.RegressionMetrics({conventions: "extended"}).run(prediction, truth);
const descriptive = new n4m.RegressionMetrics({conventions: "descriptive"});
const described = descriptive.run(prediction, truth);
// SSE = 96, target SS = 16, centred residual SS = 88.8, and prediction SS = 30.8.
const references = {
    mse: 96 / 5,
    max_error: 7,
    median_ae: 3,
    mape: (7 + 1.5 + 1.5 + 0.5 + 5 / 6) / 5,
    explained_variance: 1 - 88.8 / 16,
    consistency: 1 - Math.sqrt(96 / 16),
    nmse: 96 / 16,
    nmae: 4 / 5,
    nrmse_range: Math.sqrt(96 / 5) / 5,
    pearson_r: -21 / Math.sqrt(16 * 30.8),
    spearman_r: -1,
};
assert.deepEqual(Object.keys(described).filter((key) => !(key in extendedMetrics)).sort(),
    Object.keys(references).sort());
for (const [name, expected] of Object.entries(references)) {
    assert.ok(Math.abs(described[name] - expected) <= 1e-12, `${name}: ${described[name]} vs ${expected}`);
}
for (const [name, value] of Object.entries(baseMetrics)) assert.equal(extendedMetrics[name], value, name);
for (const [name, value] of Object.entries(extendedMetrics)) assert.equal(described[name], value, name);

const flat = Float64Array.of(0.1, 0.1, 0.1);
const constant = descriptive.run({data: flat, rows: 3, cols: 1}, flat);
assert.equal(constant.explained_variance, 1);
assert.equal(constant.consistency, 0);
for (const name of ["nmse", "nmae", "nrmse_range"]) assert.equal(constant[name], Infinity);
for (const name of ["pearson_r", "spearman_r"]) assert.ok(Number.isNaN(constant[name]), name);
refuses(() => descriptive.run(grid(5, 2), truth), /one prediction column/);
refuses(() => new n4m.RegressionMetrics({conventions: "unknown"}).run(prediction, truth), /conventions/);

const x = column(14, 1), z = column(14, 9);
const test = new n4m.CorrelationTest({method: "spearman", n_permutations: 199, seed: 11}).run(x, z.data);
const correlation = n4m.statsCorrelationTest(x.data, z.data, "spearman", 199, 11);
same([test.coefficient, test.p_value, test.exceedances, test.permutations_executed],
    [correlation.coefficient, correlation.pValue, correlation.nAtLeastObserved,
        correlation.nPermutationsExecuted], "correlation_test");
assert.equal(test.permutations_executed, 199);
refuses(() => new n4m.CorrelationTest({method: "kendall"}).run(x, z.data));

// Exact association and partitions.
const factor = [-2147483647, -2147483647, -2147483647, 5, 5, 5, 2147483647, 2147483647, 2147483647];
const target = Float64Array.from([1, 2.5, 0.5, 3, 2, 4, 1.5, 3.5, 0.25]);
const exact = new n4m.FactorAssociationExact().run(grid(9, 2), target, {labels: factor});
const exactDedicated = n4m.statsFactorAssociationExact(factor, target, false, 1_000_000);
same([exact.arrangements, exact.p_value], [exactDedicated.nArrangements, exactDedicated.pValue], "factor_association_exact");
refuses(() => new n4m.FactorAssociationExact({max_arrangements: 100}).run(grid(9, 2), target, {labels: factor}), /arrangements/);

const a = [0, 0, 1, 1, 2, 2, -1, 0, 1], b = [0, 1, 1, 1, 0, -1, 0, 0, 1];
same([new n4m.AdjustedRandIndex().run(grid(9, 1), undefined, {labels: a, groups: b}).ari],
    [n4m.preflightAdjustedRandIndex(a, b)], "adjusted_rand_index");
refuses(() => new n4m.AdjustedRandIndex().run(grid(9, 1), undefined, {labels: a}), /groups/);
const overlap = new n4m.ClusterJaccardMatrix({n_clusters_a: 3, n_clusters_b: 2})
    .run(grid(9, 1), undefined, {labels: a, groups: b});
const overlapDedicated = n4m.clusterJaccardMatrix(a, b, 3, 2);
same(matrixOf(overlap.jaccard), overlapDedicated.jaccard.data, "cluster_jaccard_matrix.jaccard");
same(matrixOf(overlap.intersections), overlapDedicated.intersections, "cluster_jaccard_matrix.intersections");
refuses(() => new n4m.ClusterJaccardMatrix({n_clusters_a: 100000, n_clusters_b: 100000})
    .run(grid(9, 1), undefined, {labels: a, groups: b}), /100 million/);

// Assignment and clustering.
const cost = {data: Float64Array.from([4, 1, 3, 2, 0, 5, 3, 2, 2, Infinity, 7, 1]), rows: 4, cols: 3};
const assigned = new n4m.LinearSumAssignment().run(cost);
const assignment = n4m.linearSumAssignment(cost);
assert.deepEqual(assigned.row_ind, assignment.rowInd);
assert.deepEqual(assigned.col_ind, assignment.colInd);
const badCost = {data: Float64Array.from(cost.data), rows: 4, cols: 3};
badCost.data[5] = NaN;
refuses(() => new n4m.LinearSumAssignment().run(badCost));

const points = {data: new Float64Array(80), rows: 40, cols: 2};
for (let i = 0; i < 40; ++i) {
    const jitter = grid(1, 2, i);
    for (let c = 0; c < 2; ++c) points.data[i * 2 + c] = (i >= 20 ? 6 : 0) + 0.4 * (jitter.data[c] - 1);
}
const cluster = new n4m.Hdbscan({min_cluster_size: 6, min_samples: 4, selection_method: "leaf"}).run(points);
const clusterDedicated = n4m.clusterHdbscan(points, {minClusterSize: 6, minSamples: 4, selectionMethod: "leaf"});
assert.deepEqual(cluster.labels, clusterDedicated.labels);
same(matrixOf(cluster.membership), clusterDedicated.membership, "hdbscan.membership");
same(matrixOf(cluster.outlier_scores), clusterDedicated.outlierScores, "hdbscan.outlier_scores");
assert.equal(cluster.n_clusters, 2);
const unset = new n4m.Hdbscan({min_cluster_size: 7}).run(points);
assert.deepEqual(unset.labels, n4m.clusterHdbscan(points, {minClusterSize: 7, minSamples: 7}).labels);
refuses(() => new n4m.Hdbscan({min_samples: 41}).run(points));

// Monitoring and group tests.
const reference = grid(30, 4, 1);
const monitored = grid(10, 4, 8);
for (let i = 0; i < monitored.data.length; ++i) monitored.data[i] += 0.35;
const monitor = new n4m.PCAMonitor({max_components: 2, n_folds: 5, alpha: 0.1})
    .run(reference, undefined, {XTarget: monitored});
const monitorDedicated = n4m.statsPcaMonitor(reference, monitored, 2, 5, 0.1);
same(matrixOf(monitor.eigenvalues), monitorDedicated.eigenvalues, "pca_monitor.eigenvalues");
same(matrixOf(monitor.reference_t2), monitorDedicated.referenceT2, "pca_monitor.reference_t2");
refuses(() => new n4m.PCAMonitor({max_components: 2}).run(reference), /target_domain/);
refuses(() => new n4m.PCAMonitor({max_components: 5}).run(reference, undefined, {XTarget: monitored}));

const n = 24;
const table = grid(n, 3, 2);
for (let i = 0; i < n; ++i) for (let c = 0; c < 3; ++c) table.data[i * 3 + c] += 0.3 * (i % 3);
const term = Array.from({length: n}, (_, i) => [-9, 7, 1000007][i % 3]);
const dense = Array.from({length: n}, (_, i) => i % 3);
const strata = Array.from({length: n}, (_, i) => [-5, 40, 41, 1000][Math.floor(i / 6)]);
const free = new n4m.Permanova({n_permutations: 99, seed: 5}).run(table, undefined, {labels: term});
const freeDedicated = n4m.statsPermanova(table, dense, undefined, 99, 5);
same([free.pseudo_f, free.p_value, free.ss_term], [freeDedicated.pseudoF, freeDedicated.pValue, freeDedicated.ssTerm], "permanova");
const within = new n4m.Permanova({scheme: "stratified", n_permutations: 99, seed: 5})
    .run(table, undefined, {labels: term, groups: strata});
const withinDedicated = n4m.statsPermanova(table, dense, strata.map((s) => [-5, 40, 41, 1000].indexOf(s)), 99, 5);
same([within.pseudo_f, within.p_value], [withinDedicated.pseudoF, withinDedicated.pValue], "permanova stratified");
refuses(() => new n4m.Permanova().run(table, undefined, {labels: term, groups: strata}), /groups/);
refuses(() => new n4m.Permanova({scheme: "stratified"}).run(table, undefined, {labels: term}), /groups/);

const dispersion = new n4m.Permdisp({n_permutations: 99, seed: 3, bias_adjust: false}).run(table, undefined, {groups: term});
const dispersionDedicated = n4m.statsPermdisp(table, dense, 99, 3);
same(matrixOf(dispersion.distances), dispersionDedicated.distances, "permdisp.distances");
same([dispersion.f, dispersion.p_value], [dispersionDedicated.f, dispersionDedicated.pValue], "permdisp");

const groups = Array.from({length: 18}, (_, i) => [100, 7, 5][i % 3]);
const codes = Array.from({length: 18}, (_, i) => [2, 1, 0][i % 3]);
const spread = grid(18, 2, 4);
const energy = new n4m.EnergyDistance({n_permutations: 99, seed: 2}).run(spread, undefined, {groups});
const energyDedicated = n4m.statsEnergyDistance(spread, codes, 3, 99, 2);
same([energy.p_value], [energyDedicated.pValue], "energy_distance");

const ids = [30, 10, 30, 20, 10, 20, 30, 10, 20, 30, 10, 20];
const values = grid(12, 3, 5);
const means = new n4m.GroupMeans().run(values, undefined, {groups: ids});
const meansDedicated = n4m.statsGroupMeans(values, ids.map((id) => id / 10 - 1), 3);
same(matrixOf(means.means), meansDedicated.means.data, "group_means.means");
assert.deepEqual(means.counts, meansDedicated.counts);
assert.deepEqual(means.group_ids, [10, 20, 30]);

const exactGroups = [-(2n ** 63n), 2n ** 63n - 2n, 2n ** 63n - 1n];
const exactIds = BigInt64Array.from(ids, (id) => exactGroups[id / 10 - 1]);
const typedMeans = new n4m.GroupMeans().runTyped(values, undefined, {groups: exactIds});
assert.deepEqual(typedMeans.find(({name}) => name === "group_ids").value, BigInt64Array.from(exactGroups));
same(matrixOf(typedMeans.find(({name}) => name === "means").value), meansDedicated.means.data, "int64 group means");
refuses(() => new n4m.GroupMeans().runTyped(values, undefined, {groups: Array.from(exactIds, Number)}), /safe numeric range/);

const levels = Array.from({length: 12}, (_, i) => [-7, 2, 9, 40][Math.floor(i / 3)]);
const design = grid(12, 3, 7);
for (let i = 0; i < 12; ++i) for (let c = 0; c < 3; ++c) design.data[i * 3 + c] += 0.8 * (Math.floor(i / 3) % 2);
assert.equal(matrixOf(new n4m.PreflightPCA().run(design).scores).length, 24);
assert.equal(matrixOf(new n4m.PreflightRepeatability().run(design, undefined, {groups: levels}).icc).length, 3);
const components = new n4m.VarianceComponents().run(design, undefined, {groups: levels});
const componentsDedicated = n4m.statsVarianceComponentsReml(design, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
assert.deepEqual([components.between.rows, components.between.cols], [3, 1]);
same(matrixOf(components.between), componentsDedicated.sigma2Between, "variance_components.between");
same(matrixOf(components.within), componentsDedicated.sigma2Within, "variance_components.within");
same(matrixOf(components.icc), componentsDedicated.icc, "variance_components.icc");
assert.deepEqual(components.status, Array.from(componentsDedicated.status));
const mask = new Uint8Array(36).fill(1);
mask[7] = 0;
const maskedRole = new n4m.VarianceComponents({valid_mask: Array.from(mask)}).run(design, undefined, {groups: levels});
const maskedDedicated = n4m.statsVarianceComponentsReml(design, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], mask);
same(matrixOf(maskedRole.between), maskedDedicated.sigma2Between, "variance_components.masked");
const withIntervals = new n4m.VarianceComponents({valid_mask: Array.from(mask), within_sd_confidence: 0.95})
    .run(design, undefined, {groups: levels});
const bounds = n4m.statsVarianceComponentsIntervals(design, levels,
    {confidence: 0.95, nBootstrap: 0, seed: 0, validMask: mask}).sdChiSquare;
const boundsByColumn = Array.from(bounds);
assert.deepEqual(matrixOf(withIntervals.within_sd_lower), boundsByColumn.filter((_, i) => i % 2 === 0));
assert.deepEqual(matrixOf(withIntervals.within_sd_upper), boundsByColumn.filter((_, i) => i % 2 === 1));
refuses(() => new n4m.VarianceComponents({valid_mask: new Array(35).fill(1)}).run(design, undefined, {groups: levels}), /valid_mask/);
console.log("N4M_STATISTICS_ROLES_PASS 15 roles");
