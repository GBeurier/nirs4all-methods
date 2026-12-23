// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Portable *_select names fit their catalog selector role (generated
// legacySelectorsGenerated.ts) through the generic estimator roles.

import assert from "node:assert/strict";
import { CARS, EMCUVE, IntervalSelect, loadModule, PSO, Randomization, selectorMethods, selectVariables, UVE }
    from "../dist/index.js";
import { LEGACY_SELECTORS } from "../dist/legacySelectorsGenerated.js";

await loadModule();

const rows = 37, cols = 12;
const data = new Float64Array(rows * cols);
const y = new Float64Array(rows);
for (let r = 1; r <= rows; ++r) {
    for (let b = 1; b <= cols; ++b) {
        data[(r - 1) * cols + b - 1] = Math.sin(r * b / 11) + Math.cos(r / 3 + b / 7) + r * b / 170;
    }
    y[r - 1] = 0.9 + 0.6 * data[(r - 1) * cols + 2] - 0.4 * data[(r - 1) * cols + 8];
}
const X = { data, rows, cols };
const Y = { data: y, rows, cols: 1 };

assert.equal(selectorMethods.length, 25);
for (const name of selectorMethods) {
    assert.ok(LEGACY_SELECTORS[name].methodId.startsWith("selection."), name);
}

// The portable name equals the role fit; an enum takes its integer code.
const legacy = selectVariables("cars_select", X, Y, 3,
    { n_folds: 3, n_runs: 5, seed: 7, pretreatment: 1 });
assert.ok(legacy instanceof BigInt64Array);
const role = new CARS({ n_components: 3, n_folds: 3, n_runs: 5, seed: 7,
    pretreatment: "autoscaling" }).fit(X, Y);
assert.deepEqual(Array.from(legacy, Number), role.selectedIndices());
role.dispose();

// An internal-CV plan becomes the role cv = min(3, rows / 2).
const interval = selectVariables("interval_select", X, Y, 2, { interval_width: 3, step: 1 });
const plan = new IntervalSelect({ n_components: 2, interval_width: 3, interval_step: 1, cv: 3 })
    .fit(X, Y);
assert.deepEqual(Array.from(interval, Number), plan.selectedIndices());
plan.dispose();

// The default seed is 0, as in the role.
for (const [name, Role, seed, params, plan] of [
    ["uve_select", UVE, "noise_seed", {}, { cv: 3 }],
    ["emcuve_select", EMCUVE, "noise_seed", { n_ensembles: 3 }, {}],
    ["pso_select", PSO, "seed", { n_swarm: 8, n_iterations: 5 }, { cv: 3 }],
    ["randomization_select", Randomization, "randomization_seed", { alpha: 0.5 }, {}],
]) {
    const unseeded = selectVariables(name, X, Y, 2, params);
    assert.deepEqual(unseeded, selectVariables(name, X, Y, 2, { ...params, [seed]: 0 }), name);
    const fitted = new Role({ n_components: 2, ...params, ...plan }).fit(X, Y);
    assert.deepEqual(Array.from(unseeded, Number), fitted.selectedIndices(), name);
    fitted.dispose();
}

assert.throws(() => selectVariables("wvc_select", X, Y, 2), /requires explicit top_k/);
assert.throws(() => selectVariables("uve_select", X, Y, 2, { surprise: 1 }), /Unsupported/);
assert.throws(() => selectVariables("t2_select", X, Y, 2, { alpha_thresholds: [] }), /non-empty/);
assert.throws(() => selectVariables("cars_select", X, Y, 2, { pretreatment: 2 }), /integer code/);
assert.throws(() => selectVariables("spa_select", X, Y, 1, { top_k: 2 }), /Unsupported/);
assert.throws(() => selectVariables("nope_select", X, Y), /Unsupported selector/);
assert.equal(selectVariables("wvc_select", X, Y, 2, { top_k: 3, normalize: 0 }).length, 3);
console.log("JS portable selector names OK");
