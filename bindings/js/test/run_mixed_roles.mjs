// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadModule, MixedModel, NativeEstimator } from "../dist/index.js";

await loadModule();
function check(model) {
    const out = model.query("predict", { classify: "g" });
    assert.deepEqual(out.levels, ["A", "B", "C", "D"]);
    assert.ok(Math.abs(out.mean.data[0] - 2.07636363636364) < 1e-10);
    const v = model.query("vpredict", { formula: "h2 ~ V1 / (V1 + V2)" });
    assert.ok(Math.abs(v.estimate - 271/283) < 1e-10);
    model.dispose();
}
const fit = new MixedModel({ random: "~ g" });
fit.fit(null, Float64Array.from([1,2,3,4,5,6,8,9,10,12,13,14]),
        { factors: { g: [..."AAABBBCCCDDD"] } });
check(NativeEstimator.fromN4me(fit.toN4me()));
check(fit);
if (process.env.N4M_MIXED_STATE)
    check(NativeEstimator.fromN4me(readFileSync(process.env.N4M_MIXED_STATE)));

const variance = [2, 0.5, 1.3, 1, 0.3, 0.8];
const traits = new MixedModel({ fixed: "cbind(a,b)~trait", random: "us(trait):g",
    residual: "units:us(trait)", lower: variance, upper: variance });
traits.fit(null, undefined, { factors: { g: [..."AAAABBBBCCCCDDDD"] }, covariates: {
    a: [1,2,3,5,4,5,7,6,8,9,10,10,10,11,13,14],
    b: [4,NaN,6,7,5,6,7,6,7,9,10,9,11,12,13,12],
}});
function checkTraits(model) {
    const out = model.query("predict", { classify: "g:trait" });
    assert.ok(Math.abs(out.mean.data[0] - 3.2743191869999486) < 1e-11);
    assert.ok(Math.abs(out.std_error.data[0] - 0.4786443434262155) < 1e-11);
    model.dispose();
}
checkTraits(NativeEstimator.fromN4me(traits.toN4me()));
checkTraits(traits);
if (process.env.N4M_TRAIT_STATE)
    checkTraits(NativeEstimator.fromN4me(readFileSync(process.env.N4M_TRAIT_STATE)));
