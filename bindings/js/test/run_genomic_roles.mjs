// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();
const matrix = (rows) => ({
    data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length,
});
const rows = [[0,0,1], [0,1,NaN], [1,0,1], [1,1,0], [2,1,0],
    [2,2,2], [1,0,1], [0,2,0], [1,1,2], [2,2,2]];
const panel = matrix(rows.map(row => [...row, row[0], 1]));
for (const model of [new n4m.MarkerQC(), new n4m.LDPrune()]) {
    const ld = model instanceof n4m.LDPrune;
    model.fit(panel, undefined, ld ? {featureGroups: [1,1,1,1,1]} : {});
    assert.deepEqual(model.selectedIndices(), ld ? [0,1,2] : [0,1,2,3]);
    const replay = n4m.NativeEstimator.fromN4me(model.toN4me());
    assert.deepEqual(replay.transform(panel), model.transform(panel));
    replay.dispose();
    model.dispose();
}
const query = matrix([[0,2,NaN], [2,0,1]]);
for (const [model, expected] of [
    [new n4m.GBLUP(), [1.1275958495028804, 4.672404150497119]],
    [new n4m.RKHS(), [1.8006643291939177, 3.817084745871445]],
]) {
    model.fit(matrix(rows), Float64Array.from([1,2,5,1,4,6,3,0,2,5]));
    const retained = model instanceof n4m.RKHS;
    if (retained) assert.throws(() => model.toN4me());
    const replay = n4m.NativeEstimator.fromN4me(model.toN4me({allowTrainingRows: retained}));
    const pred = model.predict(query);
    expected.forEach((v, i) => assert.ok(Math.abs(pred.data[i] - v) < 1e-9));
    assert.deepEqual(replay.predict(query), pred);
    replay.dispose();
    model.dispose();
}
