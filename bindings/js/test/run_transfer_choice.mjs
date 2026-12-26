// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// The choice of the preprocessing for a second instrument: the stored rankings come from NumPy,
// SciPy and PyWavelets (parity/transfer_choice_reference.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as n4m from "../dist/index.js";

export function checkTransferChoice() {
    const { tolerance, cases } = JSON.parse(readFileSync(
        new URL("../../../parity/fixtures/transfer_choice_v1.json", import.meta.url), "utf-8"));
    const matrix = (rows) => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
    const numbers = (values) => Array.from(values, Number);
    for (const [name, c] of Object.entries(cases)) {
        const result = new n4m.TransferChoice(c.params).run(matrix(c.source), undefined, { XTarget: matrix(c.target) });
        assert.equal(result.scores.rows, c.scores.length, name);
        c.scores.forEach((score, i) => assert.ok(Math.abs(result.scores.data[i] - score) <= tolerance, `${name}[${i}]`));
        const first = c.chain_offsets[1];
        assert.deepEqual(numbers(result.chain_steps).slice(0, first), c.chain_steps.slice(0, first), name);
        assert.deepEqual(numbers(result.left_out), c.left_out, name);
        assert.equal(result.candidates.length, 18, name);
        assert.ok(result.measure_names.includes("evr_source"), name);
    }
    const one = matrix([[1, 2, 3]]);
    assert.throws(() => new n4m.TransferChoice().run(matrix([[1, 2, 3], [3, 1, 2]]), undefined, { XTarget: one }),
        /two rows of each/);
    console.log(`transfer choice: ${Object.keys(cases).length} rankings of NumPy, SciPy and PyWavelets`);
}
