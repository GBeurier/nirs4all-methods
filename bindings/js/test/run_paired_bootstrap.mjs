// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// The interval of the difference between two models: the stored cases come from
// scipy.stats.bootstrap (parity/paired_bootstrap_reference.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as n4m from "../dist/index.js";

export function checkPairedBootstrap() {
    const { tolerance, cases } = JSON.parse(readFileSync(
        new URL("../../../parity/fixtures/paired_bootstrap_v1.json", import.meta.url), "utf-8"));
    const matrix = (rows) => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
    const near = (actual, expected, name) => assert.ok(Math.abs(actual - expected) <= tolerance, `${name}: ${actual} vs ${expected}`);
    for (const [name, c] of Object.entries(cases)) {
        const y = c.y && matrix(c.y.map((value) => [value]));
        const groups = c.groups && BigInt64Array.from(c.groups, BigInt);
        const result = new n4m.PairedBootstrap(c.params).run(matrix(c.X), y, { groups });
        near(result.difference, c.difference, name);
        near(result.standard_error, c.standard_error, name);
        c.interval.forEach((value, i) => near(result.interval.data[i], value, name));
    }
    assert.throws(() => new n4m.PairedBootstrap().run(matrix([[1, 2, 3], [3, 1, 2]])), /two columns/);
    console.log(`paired bootstrap: ${Object.keys(cases).length} intervals of scipy.stats.bootstrap`);
}
