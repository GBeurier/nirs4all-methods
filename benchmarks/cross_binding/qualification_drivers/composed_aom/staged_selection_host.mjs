// SPDX-License-Identifier: AGPL-3.0-or-later
/** Compare a DAG-ML and Methods WASM campaign to the Python campaign fixture. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";


const [dagPath, methodsPath, fixturePath, corePath, mode] = process.argv.slice(2);
const core = await import(pathToFileURL(resolve(corePath)));

const dag = await import(pathToFileURL(resolve(dagPath)));
if (dag.initSync) dag.initSync({module: readFileSync(resolve(dagPath).replace(/\.js$/, "_bg.wasm"))});
const methods = await import(pathToFileURL(resolve(methodsPath)));
await methods.loadModule();

const matrix = (values) => ({
    data: Float64Array.from(values.flat()),
    rows: values.length,
    cols: values[0].length,
});
const operators = new Map([
    ["identity", 0], ["finite_difference", 15], ["detrend_poly", 7],
]);
const describeChain = (chain) => {
    const param_offsets = [0];
    const chain_params = [];
    const op_kinds = chain.map(([name, parameters]) => {
        chain_params.push(...parameters);
        param_offsets.push(chain_params.length);
        const kind = Number.isInteger(name) ? name : operators.get(name);
        assert.notEqual(kind, undefined, name);
        return kind;
    });
    return { op_kinds, param_offsets, chain_params };
};
const scale = { scale_x: false, scale_y: false };

async function run(fixture) {
    const locations = new Map(fixture.calibration_ids.map((id, index) => [id, index]));
    let scope;
    let x;
    let y;
    let foldIds;
    let model;
    function invoke(payload) {
        const task = JSON.parse(payload);
        const reply = (operation, rest = {}) => JSON.stringify({
            operation, fold_set_fingerprint: scope, ...rest,
        });
        if (task.operation === "plan") {
            scope = task.fold_set_fingerprint;
            const { sample_ids, folds } = task.fold_set;
            assert.equal(sample_ids.length, locations.size);
            const index = sample_ids.map(id => {
                assert.ok(locations.has(id), id);
                return locations.get(id);
            });
            x = matrix(index.map(i => fixture.x[i]));
            y = Float64Array.from(index.map(i => fixture.y[i]));
            const validation = new Map(folds.flatMap((fold, i) =>
                fold.validation_sample_ids.map(id => [id, i])));
            foldIds = sample_ids.map(id => validation.get(id));
            return reply("ready");
        }
        assert.equal(task.fold_set_fingerprint, scope);
        if (task.operation === "refit") {
            const { id, group, params } = task.candidate;
            model = new methods.AOMFixedCandidate({
                ...describeChain(params.chain), ...scale, ...params.fit,
                head: group, param: params.parameter,
            }).fit(x, y);
            return reply("fitted", {
                candidate_id: id,
                model: { handle: 1, kind: "model", owner_controller: "controller:methods.aom" },
            });
        }
        assert.ok(["screen", "exact_score"].includes(task.operation));
        const scores = task.candidates.map(({ id, group, params }) => {
            const chain = describeChain(params.chain);
            const result = new methods.AomChainScores({
                ...chain, ...scale, ...params.fit, ...task.policy,
                chain_offsets: [0, chain.op_kinds.length],
                cv: new Set(foldIds).size,
                heads: group,
                ridge_lambdas: group === "ridge" ? [params.parameter] : [],
                pls_components: group === "pls" ? [params.parameter] : [],
            }).run(x, y, { foldIds });
            assert.equal(result.score_only, 1);
            assert.equal(result.candidate_scores.rows, 1);
            return { candidate_id: id, loss: result.candidate_scores.data[4] };
        });
        return reply("scores", { scores });
    }


    const recipe = JSON.stringify(fixture.request);
    const started = performance.now();

    const actual = JSON.parse(mode === 'cli'
        ? dag.execute_staged_selection_json(recipe, invoke)
        : await core.runStagedSelectionPipeline(recipe, invoke, { dagMl: dag }));


    const expected = fixture.outcome;
    const tolerance = 1e-10;
    const deltas = [];
    function close(left, right) {
        const delta = Math.abs(left - right);
        assert.ok(delta <= tolerance, `${left} differs from ${right}`);
        deltas.push(delta);
    }
    function compareScores(left, right) {
        assert.deepEqual(left.map(row => row.candidate_id), right.map(row => row.candidate_id));
        left.forEach((row, i) => close(row.loss, right[i].loss));
    }
    assert.equal(actual.fold_set_fingerprint, expected.fold_set_fingerprint);
    assert.deepEqual(actual.screens.map(s => s.stage_id), expected.screens.map(s => s.stage_id));
    actual.screens.forEach((screen, i) => {
        compareScores(screen.global, expected.screens[i].global);
        assert.deepEqual(Object.keys(screen.groups), Object.keys(expected.screens[i].groups));
        for (const [group, scores] of Object.entries(screen.groups)) {
            compareScores(scores, expected.screens[i].groups[group]);
        }
    });
    compareScores(actual.exact_scores, expected.exact_scores);
    compareScores([actual.winner], [expected.winner]);
    const maxScoreDelta = Math.max(...deltas);
    deltas.length = 0;
    const predicted = model.predict(matrix(fixture.holdout)).data;
    assert.equal(predicted.length, fixture.predictions.length);
    predicted.forEach((value, i) => close(value, fixture.predictions[i]));
    const elapsed_ms = performance.now() - started;
    model.dispose();
    return {
        stages: actual.screens.map(s => s.stage_id),
        screening: fixture.request.stages
            ? fixture.request.stages.map(stage => stage.pls_score_mode)
            : fixture.request.screens.map(screen => screen.policy.pls_score_mode),
        shape: [x.rows, x.cols],
        fold_set_fingerprint: actual.fold_set_fingerprint,
        screen_retention: actual.screens,
        exact_scores: actual.exact_scores,
        winner: actual.winner.candidate_id,
        predictions: Array.from(predicted),
        retained: actual.exact_scores.map(row => row.candidate_id),
        max_score_delta: maxScoreDelta,
        max_prediction_delta: Math.max(...deltas),
        tolerance, elapsed_ms, entry_point: mode === 'cli' ? 'Node / n4m WASM' : 'nirs4all.runStagedSelectionPipeline',
        scenario_key: fixture.scenario_key, partition: fixture.partition,
        recipe_sha256: (await import('node:crypto')).createHash('sha256').update(recipe).digest('hex'),

    };
}

const rows = [];
for (const fixture of JSON.parse(readFileSync(fixturePath, "utf8"))) rows.push(await run(fixture));
console.log(JSON.stringify(rows, null, 2));
