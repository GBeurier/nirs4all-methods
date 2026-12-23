// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Smoke the compiled public JS API. The raw C splitter mask is kept for
// compatibility, while computeSplitIndices exposes libn4m's ordered indices.

import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";
import {
    computeSplit,
    computeSplitIndices,
    loadModule,
    selectSpa,
} from "../dist/index.js";

await loadModule();

const rows = 10, cols = 3;
const data = new Float64Array(rows * cols);
for (let r = 0; r < rows; ++r) {
    for (let c = 0; c < cols; ++c) {
        data[r * cols + c] = Math.sin((r + 1) * (c + 2) * 0.19) + r * 0.03;
    }
}

const X = { data, rows, cols };
const mask = computeSplit("KennardStone", X, null, { testSize: 0.3 });
const split = computeSplitIndices("KennardStone", X, null, { testSize: 0.3 });

assert.equal(mask.length, rows);
assert.equal(split.trainIndices.length + split.testIndices.length, rows);
assert.deepEqual(
    Array.from(split.testIndices).sort((a, b) => a - b),
    Array.from(mask.entries()).filter(([, v]) => v === 1).map(([i]) => i),
);
assert.deepEqual(
    Array.from(split.trainIndices).sort((a, b) => a - b),
    Array.from(mask.entries()).filter(([, v]) => v === 0).map(([i]) => i),
);

console.log("JS API split indices smoke OK");

const y = Float64Array.from({ length: rows }, (_, row) =>
    2 * data[row * cols] - data[row * cols + 2]);
const selected = selectSpa(X, { data: y, rows, cols: 1 }, 1, 2);
assert.ok(selected instanceof BigInt64Array);
assert.ok(selected.length >= 1 && selected.length <= 2);
assert.equal(new Set(selected).size, selected.length);
assert.ok(Array.from(selected).every((index) => index >= 0n && index < BigInt(cols)));
assert.throws(() => selectSpa(X, { data: y, rows, cols: 1 }, 0), /m_min/);
console.log("JS API SPA int64 selection smoke OK");

// ---- Model.fit reads the settings made on its Config -----------------------
{
    let seed = 7;
    const random = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647 - 0.5; };
    const p = 8;
    const make = (n, q) => {
        const x = new Float64Array(n * p), t = new Float64Array(n * q);
        for (let i = 0; i < n; ++i) {
            for (let j = 0; j < p; ++j) {
                x[i * p + j] = (1 + 3 * j) * random() + 5;
                t[i * q] += x[i * p + j] * ((j * j) % 5 - 1.5);
                if (q === 2) t[i * q + 1] += x[i * p + j] * ((j * 3) % 7 - 2.5);
            }
            for (let k = 0; k < q; ++k) t[i * q + k] += (1 + 9 * k) * random();
        }
        return [{ data: x, rows: n, cols: p }, { data: t, rows: n, cols: q }];
    };
    const configured = (settings) => {
        const cfg = n4m.Config.create();
        for (const [setter, value] of Object.entries(settings)) cfg[setter](value);
        return cfg;
    };
    const distance = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
    const ctx = n4m.Context.create();
    // Predictions of the first new row by @nirs4all/methods 1.10.0, fifth argument absent and 5.
    const published = {
        1: [[13.387016440974362], [15.352462024458346]],
        2: [[2.3503198604184625, 6.599380967352619], [4.403577709024397, 10.580719302292266]],
    };

    for (const q of [1, 2]) {
        const [xTrain, yTrain] = make(40, q), [xNew, yNew] = make(15, q);
        const fit = (cfg, ...rest) =>
            n4m.Model.fit(ctx, cfg, xTrain, yTrain, ...rest).predict(ctx, xNew).data;
        const pls = (k) => n4m.predictPls(n4m.fitPls(xTrain, yTrain, k), xNew).data;
        const role = (params) => {
            const est = new n4m.PLSRegression({ solver: "simpls", ...params });
            est.fit(xTrain, yTrain);
            return est.predict(xNew).data;
        };

        // An untouched config, or none, keeps the published numbers bit for bit.
        for (const cfg of [configured({}), null, undefined]) {
            assert.deepEqual(fit(cfg), pls(3));
            assert.deepEqual(fit(cfg, 5), pls(5));
        }
        assert.ok(distance(fit(configured({})).subarray(0, q), published[q][0]) < 1e-10);
        assert.ok(distance(fit(configured({}), 5).subarray(0, q), published[q][1]) < 1e-10);

        // Components: an explicit 2 equals the native default and still counts.
        for (const k of [2, 6]) assert.deepEqual(fit(configured({ setNComponents: k })), pls(k));
        assert.deepEqual(fit(configured({ setNComponents: 6 }), 4), pls(4));
        const rmse = (d) => Math.sqrt(d.reduce((s, v, i) => s + (v - yNew.data[i]) ** 2, 0) / d.length);
        assert.ok(rmse(fit(configured({ setNComponents: 6 }))) < 0.8 * rmse(pls(3)));

        // Each other setting alone, with the 3 components of an untouched config.
        const effects = [
            ["setCenterX", false, { center_x: false }, true],
            ["setCenterX", true, {}, false],
            ["setCenterY", false, { center_y: false }, true],
            ["setCenterY", true, {}, false],
            ["setSolver", n4m.Solver.NIPALS, { solver: "nipals" }, q === 2],
            ["setSolver", n4m.Solver.SIMPLS, {}, false],
            ["setSolver", n4m.Solver.SVD, { solver: "svd" }, q === 2],
            ["setAlgorithm", n4m.Algorithm.PLS_REGRESSION, {}, false],
            ["setDeflation", n4m.Deflation.REGRESSION, {}, false],
            ["setStoreScores", true, {}, false],
            ["setStoreScores", false, {}, false],
        ];
        for (const [setter, value, params, changes] of effects) {
            const got = fit(configured({ [setter]: value }));
            assert.ok(distance(got, role({ n_components: 3, ...params })) < 1e-9, `${setter}(${value})`);
            assert.equal(distance(got, pls(3)) > 1e-3, changes, `${setter}(${value}) effect`);
            assert.ok(distance(fit(configured({ [setter]: value }), 5),
                role({ n_components: 5, ...params })) < 1e-9, `${setter}(${value}), fifth argument`);
        }
        // Without a context, as before.
        assert.deepEqual(n4m.Model.fit(null, configured({ setCenterX: false }), xTrain, yTrain)
            .predict(null, xNew).data, fit(configured({ setCenterX: false })));

        // PCR is fitted with its solver, and refused with the setter to call without it.
        const pcr = new n4m.PCR({ n_components: 4 });
        pcr.fit(xTrain, yTrain);
        assert.ok(distance(fit(configured({
            setAlgorithm: n4m.Algorithm.PCR, setSolver: n4m.Solver.SVD, setNComponents: 4,
        })), pcr.predict(xNew).data) < 1e-9);
        assert.throws(() => fit(configured({ setAlgorithm: n4m.Algorithm.PCR })),
            (e) => e instanceof n4m.N4mError && e.status === n4m.Status.ERR_UNSUPPORTED
                && /cfg\.setSolver\(Solver\.SVD\)/.test(e.message));
        for (const [algorithm, setter] of [["OPLS", "setDeflation"], ["PLS_CANONICAL", "setDeflation"],
            ["PLS_SVD", "setSolver"]]) {
            assert.throws(() => fit(configured({ setAlgorithm: n4m.Algorithm[algorithm] })),
                (e) => e.message.includes(algorithm) && e.message.includes(`cfg.${setter}(`));
        }

        // One target, against a PLS written here: centring on or off, unit-variance columns.
        if (q === 1) {
            for (const [cx, cy] of [[true, true], [false, true], [true, false], [false, false]]) {
                const expected = plainPls(xTrain, yTrain.data, xNew, 3, cx, cy);
                assert.ok(distance(fit(configured({ setCenterX: cx, setCenterY: cy })), expected) < 1e-9,
                    `plain PLS, centring ${cx} ${cy}`);
            }
        }
    }
    ctx.destroy();
    console.log("JS API Model.fit config OK");
}

/** PLS1 by NIPALS in plain JavaScript; returns the predictions of the new rows. */
function plainPls(X, y, Z, components, centerX, centerY) {
    const { rows: n, cols: p } = X;
    const stats = (get, center) => {
        let mean = 0, ss = 0;
        for (let i = 0; i < n; ++i) mean += get(i) / n;
        if (!center) mean = 0;
        for (let i = 0; i < n; ++i) ss += (get(i) - mean) ** 2;
        return [mean, Math.sqrt(ss / (n - 1))];
    };
    const cols = Array.from({ length: p }, (_, j) => stats((i) => X.data[i * p + j], centerX));
    const [my, sy] = stats((i) => y[i], centerY);
    const E = Array.from({ length: n }, (_, i) => cols.map(([m, s], j) => (X.data[i * p + j] - m) / s));
    const f = Array.from(y, (v) => (v - my) / sy);
    const F = Array.from({ length: Z.rows }, (_, i) => cols.map(([m, s], j) => (Z.data[i * p + j] - m) / s));
    const out = new Array(Z.rows).fill(0);
    for (let a = 0; a < components; ++a) {
        let w = cols.map((_, j) => E.reduce((s, row, i) => s + row[j] * f[i], 0));
        const norm = Math.hypot(...w);
        w = w.map((v) => v / norm);
        const t = E.map((row) => row.reduce((s, v, j) => s + v * w[j], 0));
        const tt = t.reduce((s, v) => s + v * v, 0);
        const load = cols.map((_, j) => E.reduce((s, row, i) => s + row[j] * t[i], 0) / tt);
        const c = f.reduce((s, v, i) => s + v * t[i], 0) / tt;
        E.forEach((row, i) => { for (let j = 0; j < p; ++j) row[j] -= t[i] * load[j]; });
        for (let i = 0; i < n; ++i) f[i] -= c * t[i];
        F.forEach((row, i) => {
            const score = row.reduce((s, v, j) => s + v * w[j], 0);
            out[i] += score * c;
            for (let j = 0; j < p; ++j) row[j] -= score * load[j];
        });
    }
    return out.map((v) => my + sy * v);
}
