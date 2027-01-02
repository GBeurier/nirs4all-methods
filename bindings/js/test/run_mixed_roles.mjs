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
