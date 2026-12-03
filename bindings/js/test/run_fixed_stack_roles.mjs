// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { AOMChainSweep, Ridge, loadModule } from "../dist/index.js";

const fixture = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const matrix = (rows) => ({
    data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length,
});
const columns = (matrices) => matrix(
    Array.from({ length: matrices[0].rows }, (_, row) => matrices.map(({ data }) => data[row])));
const x = matrix(fixture.x_train);
const y = Float64Array.from(fixture.y_train);
const query = matrix(fixture.x_test);
await loadModule();
const baseModels = fixture.base_models.map(({ method_id, params }) => {
    const model = new AOMChainSweep(params);
    assert.equal(model.methodId, method_id);
    return model;
});
const meta = new Ridge(fixture.meta_model.params);
assert.equal(meta.methodId, fixture.meta_model.method_id);
try {
    for (const model of baseModels) model.fit(x, y, { foldIds: fixture.fold_ids });
    const results = baseModels.map((model) => model.fitResult());
    for (const result of results) assert.deepEqual(Array.from(result.fold_ids), fixture.fold_ids);
    const oof = columns(results.map((result) => result.oof_predictions));
    const bases = columns(baseModels.map((model) => model.predict(query)));
    const predictions = meta.fit(oof, y).predict(bases);
    for (const [name, actual] of Object.entries({
        oof_predictions: oof, base_predictions: bases, predictions,
    })) {
        const expected = fixture[name].flat();
        assert.equal(actual.data.length, expected.length, name);
        const delta = actual.data.map((value, i) => Math.abs(value - expected[i]));
        for (let i = 0; i < delta.length; i++) {
            assert.ok(delta[i] <= 2e-8 * (1 + Math.abs(expected[i])), `${name}[${i}]`);
        }
        console.log(`js_wasm ${name} ${Math.max(...delta).toExponential(17)}`);
    }
} finally {
    meta.dispose();
    for (const model of baseModels) model.dispose();
}
