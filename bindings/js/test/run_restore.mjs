// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();
const matrix = (rows, cols, f) => ({
    data: Float64Array.from({ length: rows * cols }, (_, i) =>
        f(Math.floor(i / cols) + 1, i % cols + 1)), rows, cols,
});
const x = matrix(24, 12, (i, j) => Math.sin(i * j * 0.19));
const y = Float64Array.from({ length: 24 }, (_, i) => x.data[12 * i] + x.data[12 * i + 1]);
for (const name of ["pls_da", "opls_da", "pls_lda"]) {
    const params = name === "pls_lda" ? {} : { probability: "bayes" };
    const pipe = n4m.RolePipeline.fromSteps([{ methodId: "models.classification." + name, params }]);
    pipe.fit(x, Array.from(y, (_, i) => i % 3));
    const p = pipe.predictProba(x).data;
    for (let i = 0; i < p.length; i += 3)
        assert.ok(Math.abs(p[i] + p[i+1] + p[i+2] - 1) < 1e-12);
    pipe.dispose();
}
const crop = new n4m.CropTransformer({ start: -4, end: -1 }).fit(x);
assert.deepEqual(crop.transform(x).data, x.data.filter((_, i) => i % 12 >= 8 && i % 12 < 11));
crop.dispose();
const wave = new n4m.Wavelet({ family: "db38" }).fit(x);
assert.ok(wave.transform(x).data.every(Number.isFinite));
wave.dispose();
const split = new n4m.KennardStone({ metric: "mahalanobis", pca_components: 0.75 });
assert.equal(split.split(x).length, 1);
const result = new n4m.ModelComparison({ test: "wilcoxon" }).run(matrix(6, 2, (i, j) => j === 1 ? i : 0));
assert.equal(result.p_value, 1/32);
for (const model of [new n4m.IntervalSelect({ scale_x: true, interval_width: 4 }),
    new n4m.UVE({ preset: "cai_li_shao_2008" }), new n4m.CARS({ n_runs: 4 })]) {
    assert.ok(model.fit(x, y).transform(x).cols > 0);
    model.dispose();
}
const axis = Float64Array.from({ length: 12 }, (_, i) => 1400 + 10 * i);
for (const op of [new n4m.Temperature(), new n4m.DeadBand(), new n4m.BatchEffect()])
    assert.notDeepEqual(op.augment(x, op instanceof n4m.DeadBand ? undefined : axis).data, x.data);
