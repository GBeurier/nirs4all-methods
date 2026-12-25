// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Mixtures, samplers, detector noise, ATR and the normal law of the augmenters: the stored
// references come from SciPy, NumPy and tmm (parity/synthesis_reference.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as n4m from "../dist/index.js";

export function checkSynthesis() {
    const { cases } = JSON.parse(readFileSync(
        new URL("../../../parity/fixtures/synthesis_v1.json", import.meta.url), "utf-8"));
    const matrix = (rows) => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
    for (const [name, c] of Object.entries(cases)) {
        const role = new (n4m.methodClass(c.method_id))(c.params);
        const X = matrix(c.X);
        const check = (actual) => {
            const [atol, rtol] = c.tolerance;
            const expected = c.expected.flat();
            assert.equal(actual.length, expected.length, name);
            expected.forEach((e, i) => assert.ok(
                Math.abs(Number(actual[i]) - e) <= atol + rtol * Math.abs(e), `${name}[${i}]: ${actual[i]} vs ${e}`));
        };
        if (c.output === "transform") {
            try {
                role.fit(X, undefined, c.axis ? { axis: c.axis } : {});
                check(role.transform(X).data);
            } finally {
                role.dispose();
            }
        } else if (c.output === "augment") {
            check(role.augment(X, c.axis).data);
        } else {
            const result = role.run(X)[c.output];
            check(result.data ?? result);
        }
    }
    assert.throws(() => new n4m.DetectorNoise({ adc_bits: 8 }).augment(matrix([[0.1]])), n4m.N4mError);
    console.log(`synthesis: ${Object.keys(cases).length} references of SciPy, NumPy and tmm`);
}
