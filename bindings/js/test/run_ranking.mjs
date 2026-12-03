// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import assert from 'node:assert/strict';
import { loadModule, pairedRelativeGain, rank } from '../dist/index.js';
await loadModule();
const scores = { rows: 3, cols: 3, data: Float64Array.of(1,2,NaN, 2,1,NaN, NaN,NaN,4) };
const mask = Uint8Array.of(1,1,0, 1,1,0, 0,0,1);
for (const method of ['average_rank', 'elo', 'bradley_terry', 'trueskill', 'openskill']) {
    const result = rank(scores, mask, { method, higher_is_better: true });
    assert.equal(result.schema_version, 'n4m.ranking/1');
    assert.equal(result.method, method);
    assert.equal(result.coverage.paired_comparisons, 2);
    assert.equal(result.coverage.connected_components, 2);
    assert.deepEqual(result.candidates.map(x => x.observations), [2,2,1]);
    assert.deepEqual(result.candidates.map(x => x.rank), [null,null,null]);
    assert.equal(result.candidates[2].matches, 0);
    assert.equal(result.uncertainty_kind, ['trueskill','openskill'].includes(method) ? 'approximate_posterior_sd' : null);
    assert.equal(JSON.parse(JSON.stringify(result)).candidates.length, 3);
}
const complete = rank({ rows: 3, cols: 2, data: Float64Array.of(1,2, 1,2, 1,2) },
                      Uint8Array.of(1,1,1,1,1,1));
assert.equal(complete.coverage.complete_blocks, 3);
assert.equal(complete.inference.degrees_of_freedom, 1);
assert.ok(complete.inference.friedman_p_value > 0 && complete.inference.friedman_p_value < 1);
assert.deepEqual(complete.candidates.map(x => x.rank), [1,2]);
assert.throws(() => rank(scores, Uint8Array.of(1,2,0,1,1,0,0,0,1)), /presence mask/);
assert.throws(() => rank(scores, mask, { tie_tolerance: -1 }));
// Incomplete but connected design: A=2,B=1 ; B=2,C=1 ; nine rows with only A present.
// Mean ranks A=1.1, B=1.5, C=1.0 are descriptive; the average_rank global rank is withheld.
{
    const rows = 11, data = new Float64Array(rows * 3), present = new Uint8Array(rows * 3);
    data.set([2,1,0, 0,2,1]);
    present.set([1,1,0, 0,1,1]);
    for (let r = 2; r < rows; r++) { data[r * 3] = 2; present[r * 3] = 1; }
    const incomplete = rank({ rows, cols: 3, data }, present, { method: 'average_rank' });
    assert.equal(incomplete.coverage.complete_blocks, 0);
    assert.equal(incomplete.coverage.connected_components, 1);
    assert.deepEqual(incomplete.candidates.map(x => Math.round(x.average_rank * 1e9) / 1e9), [1.1, 1.5, 1]);
    assert.deepEqual(incomplete.candidates.map(x => x.rank), [null, null, null]);
    assert.ok(incomplete.warnings.some(w => w.includes('Incomplete design')));
    const bt = rank({ rows, cols: 3, data }, present, { method: 'bradley_terry' });
    assert.deepEqual(bt.candidates.map(x => x.rank), [3, 2, 1]);
    assert.ok(!bt.warnings.some(w => w.includes('Incomplete design')));
    const full = rank({ rows: 2, cols: 3, data: Float64Array.of(1,2,3, 1,2,3) }, Uint8Array.of(1,1,1,1,1,1),
                      { method: 'average_rank' });
    assert.deepEqual(full.candidates.map(x => x.rank), [1, 2, 3]);
    assert.ok(!full.warnings.some(w => w.includes('Incomplete design')));
}
console.log('JS native ranking: methods, missingness, disconnected graph and validation OK');

// A dominant inverse-variance weight must not cancel the DL denominator.
const baseline = Float64Array.of(2, 2, NaN);
const candidate = Float64Array.of(1, 1, NaN);
const present = Uint8Array.of(1, 1, 0);
const gain = pairedRelativeGain(baseline, candidate, present, Float64Array.of(1e-16, 1, NaN));
assert.deepEqual(
    [gain.n, gain.mean_gain, gain.sample_sd, gain.pooled_gain, gain.tau_squared, gain.q, gain.i_squared],
    [2, .5, 0, .5, 0, 0, 0],
);
assert.ok(Math.abs(gain.standard_error / 1e-8 - 1) < 1e-14);
assert.deepEqual(pairedRelativeGain(baseline, candidate, present), {
    n: 2, mean_gain: .5, sample_sd: 0, pooled_gain: null,
    standard_error: null, tau_squared: null, q: null, i_squared: null,
});
assert.throws(() => pairedRelativeGain(baseline, candidate, Uint8Array.of(1, 1, 1)));
assert.throws(() => pairedRelativeGain(baseline, candidate, Uint8Array.of(1, 2, 0)));
assert.throws(() => pairedRelativeGain(baseline, candidate, Uint8Array.of(1)));
console.log('JS paired relative gain: dominant-weight DL, mask and optional variance OK');
