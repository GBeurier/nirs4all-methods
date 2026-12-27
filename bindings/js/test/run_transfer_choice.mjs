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
    const candidates = n4m.transferChoiceDefaultCandidates();
    assert.equal(candidates.length, 18);
    for (const [name, c] of Object.entries(cases)) {
        const result = new n4m.TransferChoice(c.params).run(matrix(c.source), undefined, { XTarget: matrix(c.target) });
        assert.equal(result.scores.rows, c.scores.length, name);
        c.scores.forEach((score, i) => assert.ok(Math.abs(result.scores.data[i] - score) <= tolerance, `${name}[${i}]`));
        const first = c.chain_offsets[1];
        assert.deepEqual(numbers(result.chain_steps).slice(0, first), c.chain_steps.slice(0, first), name);
        assert.deepEqual(numbers(result.left_out), c.left_out, name);
        assert.equal(result.candidates.length, 18, name);
        assert.ok(result.measure_names.includes("evr_source"), name);

        // The session, with the steps applied here, is the same search bit for bit.
        const source = matrix(c.source), target = matrix(c.target);
        const ranking = n4m.transferChoice({
            source, target, candidates: candidates.map((_, i) => [i]),
            options: Object.fromEntries(Object.entries(c.params).map(([key, value]) =>
                [key.replace(/_(.)/g, (_, letter) => letter.toUpperCase()), value])),
            apply: (steps) => steps.reduce((sides, at) => {
                const step = new (n4m.methodClass(candidates[at].method_id))(candidates[at].params);
                step.fit(sides.source);
                const made = { source: step.transform(sides.source), target: step.transform(sides.target) };
                step.dispose();
                return made;
            }, { source, target }),
        });
        assert.deepEqual(ranking.chains.map((chain) => chain.score), Array.from(result.scores.data), name);
        assert.deepEqual(ranking.chains.flatMap((chain) => chain.steps), numbers(result.chain_steps), name);
        assert.deepEqual(ranking.leftOut.map((chain) => chain.steps[0]), c.left_out, name);
        assert.deepEqual(Object.values(ranking.rawMeasures), Array.from(result.raw_measures.data), name);
        assert.deepEqual(Object.keys(ranking.chains[0].measures), result.measure_names, name);
    }
    const one = matrix([[1, 2, 3]]);
    assert.throws(() => new n4m.TransferChoice().run(matrix([[1, 2, 3], [3, 1, 2]]), undefined, { XTarget: one }),
        /two rows of each/);

    // A step of the caller that fails, or that makes the spectra not finite, is left out.
    const x = matrix([[0, 1], [2, 5], [4, 3], [1, 7]]);
    const own = n4m.transferChoice({ source: x, target: x, candidates: [[7], [3], [5]], options: { seed: 2n ** 64n - 1n },
        apply: ([step]) => {
            if (step === 7) throw new Error("no such step");
            const made = { ...x, data: x.data.map((value) => step === 5 ? NaN : value) };
            return { source: made, target: made };
        } });
    assert.deepEqual(own.leftOut.map((chain) => chain.steps), [[7], [5]]);
    assert.equal(own.leftOut[0].reason, "no such step");
    assert.deepEqual(own.chains.map((chain) => chain.steps).sort(), [[], [3]]);
    assert.throws(() => new n4m.TransferChoiceSession(x, x, [[0]], { depth: 0 }), n4m.N4mError);
    assert.throws(() => new n4m.TransferChoiceSession(x, x, [[0]], { rounds: 1 }), /unknown transfer choice option/);
    console.log(`transfer choice: ${Object.keys(cases).length} rankings of NumPy, SciPy and PyWavelets`);
}
