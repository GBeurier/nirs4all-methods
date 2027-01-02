// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();
// Integer inputs and two out-of-sample points shared with the other four hosts.
const data = Float64Array.from({ length: 96 }, (_, k) => {
    const i = Math.floor(k / 4), j = k % 4;
    return ((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37;
});
const query = { rows: 2, cols: 4, data: Float64Array.of(1, 4, 9, 16, 7, 2, 11, 1) };
const fit = new n4m.UMAP().fit({ rows: 24, cols: 4, data });
const replay = n4m.NativeEstimator.fromN4me(fit.toN4me({ allowTrainingRows: true }));
try {
    const projected = fit.transform(query);
    assert.deepEqual([...projected.data], [
        2.7112391355810948, -3.6971358554013514, 2.509964951710539, -3.6994081114833,
    ]);
    assert.deepEqual(replay.transform(query), projected);
} finally {
    fit.dispose();
    replay.dispose();
}
