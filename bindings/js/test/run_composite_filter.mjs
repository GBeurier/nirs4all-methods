// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CompositeFilter, loadModule } from "../dist/index.js";

const fixture = JSON.parse(readFileSync(new URL("../../../parity/fixtures/composite_filter_v1.json", import.meta.url), "utf8"));
const matrix = rows => ({data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length});
const train = matrix(fixture.train);
const probe = matrix(fixture.probe);
const filters = [
    {kind: "leverage", absolute_threshold: fixture.absolute_threshold},
    {kind: "quality", max_zero_ratio: fixture.max_zero_ratio},
];
await loadModule();
let maxError = 0;
for (const [mode, specs, expected] of [
    ["any", filters, fixture.any_keep], ["all", filters, fixture.all_keep],
    ["any", filters.slice(0, 1), fixture.leverage_keep], ["any", filters.slice(1), fixture.quality_keep],
    ["all", [], fixture.probe.map(() => true)],
]) {
    const filter = new CompositeFilter(mode, specs);
    assert.throws(() => filter.apply(probe));
    try {
        filter.fit(train);
        const actual = filter.apply(probe);
        assert.deepEqual(actual.keep, expected);
        const kept = expected.filter(Boolean).length;
        assert.deepEqual([actual.nSamples, actual.nKept, actual.nExcluded], [expected.length, kept, expected.length - kept]);
        const error = Math.abs(actual.exclusionRate - (expected.length - kept) / expected.length);
        assert.ok(error <= 1e-14);
        maxError = Math.max(maxError, error);
    } finally {
        filter.dispose();
    }
    assert.throws(() => filter.apply(probe));
}
console.log(`N4M_DIAGNOSTIC_DELTA filters.composite ${maxError}`);
