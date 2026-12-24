// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Defaults that the JavaScript wrappers have published since 1.10.0. Some differ
// from the defaults of the role classes. Both are valid settings, so a change of
// either is a change of published results. AOM-PLS and POP-PLS are the exception:
// every form has the defaults of the AOM paper.

import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();

const ROWS = 40, COLS = 24;
const matrix = (cols, value) => ({ rows: ROWS, cols,
    data: Float64Array.from({ length: ROWS * cols }, (_, i) => value(Math.floor(i / cols), i % cols)) });
const X = matrix(COLS, (i, j) => (Math.sin(0.7 * (i + 1) * (j + 1)) + Math.cos(0.3 * i + j)) * (j + 1) / 8);
const y = matrix(1, (i) => 10 * X.data[i * COLS + 1] - 5 * X.data[i * COLS + 4] + Math.sin(5 * i));
const same = (actual, expected, label, tolerance = 0) => {
    assert.equal(actual.length, expected.length, label);
    actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) <= tolerance, `${label}: ${v} ${expected[i]}`));
};

// Omitted model parameters.
const PUBLISHED = {
    Ridge: [1], RidgePLS: [1], RobustPLS: [1.345, 20], CPPLS: [0.5], SparseSIMPLS: [0.05], ECR: [0.5],
    ContinuumRegression: [0.5], FusedSparsePLS: [0.05, 0.05], BaggingPLS: [50, 0], BoostingPLS: [50, 0.1],
    RandomSubspacePLS: [50, 10, 0],
};
for (const [token, params] of Object.entries(PUBLISHED)) {
    same(n4m.fitModel(token, X, y, 2).coefficients, n4m.fitModel(token, X, y, 2, params).coefficients, token);
}
// These fits centre and do not scale.
for (const [token, id, params] of [["RidgePLS", "models.regularized.ridge_pls", { ridge_lambda: 1 }],
    ["RobustPLS", "models.regularized.robust_pls", { max_irls_iter: 20 }]]) {
    const role = Object.assign(new (n4m.methodClass(id))(),
        { params: { n_components: 2, scale_x: false, scale_y: false, ...params } });
    same(n4m.predictModel(n4m.fitModel(token, X, y, 2), X).data, role.fit(X, y).predict(X).data, token, 1e-8);
}

// AOM-PLS and POP-PLS: 15 components, five folds and the bank of the paper, as in the roles.
for (const [fit, id] of [[n4m.fitAom, "aom_pop.aom_pls"], [n4m.fitPop, "aom_pop.pop_pls"]]) {
    const model = fit(X, y);
    same(model.coefficients, fit(X, y, 15, 5).coefficients, fit.name);
    const role = new (n4m.methodClass(id))();
    same(n4m.predictModel(model, X).data, role.fit(X, y).predict(X).data, id, 1e-8);
}

// Omitted preprocessing parameters; a surplus one is ignored.
const PREPROCESSING = {
    SavitzkyGolay: [11, 2, 0], Detrend: [1], GaussianFilter: [2], NorrisWilliams: [5, 3, 1, 1],
    AsLS: [1e6, 1e-2, 50, 1e-3], ModPoly: [2, 250, 1e-3], SNIP: [20], RollingBall: [20, 0], LocalSNV: [11, 0, 0],
};
const transform = (token, params) => {
    const op = n4m.ppCreate(token, params);
    try { return n4m.ppTransform(op, X.data, ROWS, COLS); } finally { n4m.ppDestroy(op); }
};
for (const [token, params] of Object.entries(PREPROCESSING)) {
    same(transform(token, []), transform(token, params), token);
}
same(transform("Detrend", [1, 2]), transform("Detrend", [1]), "surplus parameter");

// Three folds and a quarter of the rows for testing.
assert.throws(() => n4m.splitNative("SPXYFold", X, y, { foldIndex: 3 }));
const split = n4m.splitNative("SPXYFold", X, y, { foldIndex: 2 });
assert.deepEqual(split, n4m.splitNative("SPXYFold", X, y, { foldIndex: 2, nSplits: 3 }));
assert.equal(n4m.computeSplitIndices("KennardStone", X, null).testIndices.length, ROWS / 4);

console.log("published wrapper defaults kept");
