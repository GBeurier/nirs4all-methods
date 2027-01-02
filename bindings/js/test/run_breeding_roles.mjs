// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as n4m from "../dist/index.js";
await n4m.loadModule();
const matrix = (rows) => ({data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length});
const indices = Array.from({length: 16}, (_, k) => k);
const dose = k => [2 * (k >> 1), 2 * (k % 2)];
for (const hybrid of [true, false]) {
    const name = hybrid ? "hybrid" : "stage";
    const x = matrix(indices.map(k => hybrid ? [...dose(k >> 2), ...dose(k % 4)] : dose(k >> 2)));
    const model = hybrid ? new n4m.HybridGBLUP({variance:[1,2,.5,1]})
        : new n4m.TwoStage({stage_variance:[.6,1], variance:[1]});
    const factors = hybrid ? {mother: indices.map(k => "ABCD"[k >> 2]), father: indices.map(k => "abcd"[k % 4])}
        : {genotype: indices.map(k => String(k >> 2)), trial: indices.map(k => String(k % 4 >> 1)),
            block: indices.map(k => String(k % 2))};
    model.fit(x, Float64Array.from(indices, k => k % 5), {factors});
    const expected = 1.875 - 6/17 + (hybrid ? 4/11 - 10/9 : 0);
    const check = bytes => {
        const loaded = n4m.NativeEstimator.fromN4me(bytes);
        const q = loaded.query("predict", {X:x});
        assert.ok(Math.abs(q.mean.data[0] - expected) < 1e-10);
        model.predict(x).data.forEach((v,i) => assert.ok(Math.abs(q.mean.data[i] - v) < 1e-10));
        loaded.dispose();
    };
    assert.throws(() => model.toN4me());
    check(model.toN4me({allowTrainingRows:true}));
    if (process.env.N4M_BREEDING_STATES)
        check(readFileSync(process.env.N4M_BREEDING_STATES + "/" + name + ".n4me"));
    model.dispose();
}
const rank = new n4m.CandidateRank({cutoff:1}).run(matrix([[1],[2],[2]]), undefined, {factors:{id:[..."acb"]}});
assert.deepEqual(rank.selected, ["b","c"]);
const x = matrix([[1,0,1],[0,1,1]]);
const panels = new n4m.PanelStability().run(x, undefined, {factors:{chromosome:[..."aaa"]}});
assert.equal(panels.mean, 1/3);
const parents = new n4m.InbredParents().run(x, undefined, {factors:{mother:[..."aa"], father:[..."bc"]}});
assert.equal(parents.ambiguous.data[2], 1);
const likely = new n4m.ParentProbabilities().run(x, undefined, {factors:{mother:[..."aa"], father:[..."bc"]}});
assert.ok(Math.abs(likely.probability_0.data[0] - 1076355/1793941) < 1e-12);
const tree = new n4m.Pedigree().run(null, undefined,
    {factors:{id:["y","x"], mother:["x","a"], father:["x","b"]}});
assert.deepEqual(tree.ids, [..."yxab"]);
assert.deepEqual([...tree.relationship.data.slice(0, 4)], [1.5,1,.5,.5]);
const joined = new n4m.SingleStep({align:false}).run(null, undefined,
    {kernels:{A:[tree.ids, tree.relationship], G:[["x"], matrix([[1.2]])]}});
assert.ok(Math.abs(joined.relationship.data[0] - 1.69) < 1e-12);
const sparse = new n4m.Pedigree({relationship:false, inverse:true}).run(null, undefined,
    {factors:{id:["y","x"], mother:["x","a"], father:["x","b"]}});
assert.equal(sparse.relationship, undefined);
const both = new n4m.SingleStep({align:false}).run(null, undefined,
    {precisions:{A:[sparse.ids, sparse.inverse]}, kernels:{G:[["x"], matrix([[1.2]])]}});
// Only the diagonal entry of x changes: 1/1.19 in place of the inverse of 1.
assert.ok(Math.abs(both.inverse.data[8] - sparse.inverse.data[8] - 1/1.19 + 1) < 1e-12);
const animal = new n4m.MixedModel({random:"vm(id,A)", lower:[1,.5], upper:[1,.5]});
animal.fit(null, Float64Array.from([3,1,2,5,4,2]),
    {factors:{id:[..."yxabyx"]}, precisions:{A:[sparse.ids, sparse.inverse]}});
const bred = animal.query("predict", {classify:"id"});
assert.deepEqual(bred.levels, [..."abxy"]);
[2.1,4.1,2.3,3.1].forEach((v,i) => assert.ok(Math.abs(bred.mean.data[i] - v) < 1e-12));
animal.dispose();
const plots = [2, .5, .25];
const field = new n4m.MixedModel({residual:"ar1(column):ar1(row)", lower:plots, upper:plots});
field.fit(null, Float64Array.from([3,1,2,5,4,2]), {factors:{row:[..."124124"], column:[..."111222"]}});
const spread = field.fitResult();
assert.ok(Math.abs(spread.blue.data[0] - 2.7938388625592414) < 1e-12);
assert.deepEqual(spread.variogram_axes, ["column", "row"]);
field.dispose();
if (process.env.N4M_BREEDING_STATES) {
    const bytes = readFileSync(process.env.N4M_BREEDING_STATES + "/slopes.n4me");
    const back = n4m.NativeEstimator.fromN4me(bytes);
    const q = back.query("predict", { classify: "g" });
    assert.ok(Math.abs(q.mean.data[0] - 1.6955042794507595) < 1e-10);
    assert.ok(Math.abs(q.pev.data[0] - 0.186002274278662) < 1e-10);
    back.dispose();
}
