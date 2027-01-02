// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Generic estimator roles: the shared N4ME fixture (written by the Python
// binding, also replayed by R) predicts identically in JS/WASM, and JS fits
// reproduce the Python fits.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as n4m from "../dist/index.js";
import { checkStandardScale } from "./run_standard_scale.mjs";
import { checkRowL2Normalize } from "./run_row_l2_normalize.mjs";
import { checkSpectralConversions } from "./run_spectral_conversions.mjs";
import { checkFiniteColumnQuantiles } from "./run_finite_column_quantiles.mjs";
import { checkSynthesis } from "./run_synthesis.mjs";
import { checkTransferChoice } from "./run_transfer_choice.mjs";
import { checkPairedBootstrap } from "./run_paired_bootstrap.mjs";
import { checkTwoBlockPLS } from "./run_two_block_pls.mjs";

await n4m.loadModule();
const fixture = JSON.parse(readFileSync(
    new URL("../../../parity/fixtures/estimator_roles_n4me.json", import.meta.url), "utf-8"));

const matrix = (rows) => ({
    data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length,
});
// Fixture outputs come from Linux x86-64; iterative kernels drift by a few
// ulps on other platforms, so replays compare at 1e-9.
const REPLAY_TOL = 1e-9;
let operandErrors;
const close = (actual, expected, tol, label) => {
    assert.equal(actual.length, expected.length, label);
    let maxScaledError = 0;
    for (let i = 0; i < expected.length; ++i) {
        const scale = 1 + Math.abs(expected[i]);
        const error = Math.abs(actual[i] - expected[i]) / scale;
        assert.ok(error <= tol, `${label}[${i}]: ${actual[i]} vs ${expected[i]}`);
        maxScaledError = Math.max(maxScaledError, error);
    }
    operandErrors?.push({ label, samples: expected.length, max_scaled_error: maxScaledError,
        tolerance: tol, actual: Array.from(actual).flat(), reference: Array.from(expected).flat() });
};

const xTest = matrix(fixture.x_test);
const xTrain = matrix(fixture.x_train);
const yTrain = Float64Array.from(fixture.y_train);
const checkClassifier = (est, c, tol, label) => {
    assert.deepEqual(est.classes(), c.classes, `${label} classes`);
    assert.deepEqual(est.predictLabels(xTest), c.predict_labels, `${label} labels`);
    close(est.decisionFunction(xTest).data, c.decision_function.flat(), tol, `${label} decision`);
    if (c.predict_proba) {
        close(est.predictProba(xTest).data, c.predict_proba.flat(), tol, `${label} proba`);
    } else {
        assert.equal(typeof est.predictProba, "undefined", `${label} must not define probabilities`);
    }
};
const inputsFor = (names) => ({
    ...(names.includes("feature_groups") ? { featureGroups: fixture.feature_groups } : {}),
    ...(names.includes("blocks") ? { blocks: fixture.blocks } : {}),
    ...(names.includes("axis") ? { axis: fixture.axis } : {}),
    ...(names.includes("X_target") ? { XTarget: matrix(fixture.x_target) } : {}),
});

const classes = Object.values(n4m).filter(
    (c) => typeof c === "function" && c.prototype instanceof n4m.NativeEstimator);
const byMethod = new Map(classes.map((c) => [new c().methodId, c]));
const estimatorIds = fixture.cases.map(c => c.method_id);
const xFree = new Set(n4m.manifest().methods.filter(m => m.x_required === false).map(m => m.method_id));
assert.deepEqual([...byMethod.keys()].filter(id => !xFree.has(id)).sort(), estimatorIds.slice().sort());

checkStandardScale();
checkRowL2Normalize();
checkSpectralConversions();
checkFiniteColumnQuantiles();
checkSynthesis();
checkPairedBootstrap();
checkTwoBlockPLS();

{
    const scorer = new n4m.ClassificationMetrics();
    const predicted = matrix([[7], [21], [7], [7], [21], [7]]);
    const observed = Float64Array.of(7, 7, 7, 7, 21, 21);
    const scores = scorer.run(predicted, observed);
    close([scores.accuracy, scores.balanced_accuracy, scores.specificity_binary],
        [4 / 6, 0.625, 0.75], 1e-14, "hard-label classification");
    assert.throws(() => scorer.run(matrix([[7, 7], [21, 21]]), Float64Array.of(7, 21)),
        n4m.N4mError);
}

{
    const scorer = new n4m.ClassificationMetrics({ prediction_kind: "probabilities" });
    const probability = matrix([[0], [0.5], [0.5], [1], [0.75], [0]]);
    const truth = Float64Array.of(0, 1, 0, 1, 0, 1);
    const scores = scorer.run(probability, truth);
    const expectedLoss = -(2 * Math.log(0.5) + Math.log(0.25) + Math.log(Number.EPSILON)
        + 2 * Math.log1p(-Number.EPSILON)) / 6;
    close([scores.roc_auc, scores.log_loss], [5 / 9, expectedLoss], 1e-14,
        "classification probabilities with ties and endpoints");
    const singleClass = scorer.run(probability, new Float64Array(truth.length));
    assert.ok(Number.isNaN(singleClass.roc_auc));
    assert.ok(Number.isFinite(singleClass.log_loss));
}

// A catalog preset resolves in the core: reflectance_from_references
// preset "plantcv" equals the explicit clip="unit_interval".
{
    const references = { white_reference: [1, 2, 3, 4, 5], dark_reference: [0, 0.5, 1, 1.5, 2] };
    const X = { data: Float64Array.from([-0.5, 1, 2, 3, 9, 0.5, 1.25, 2, 2.75, 3.5, 1.2, 2.9, 3.4, 4.5, 1]),
                rows: 3, cols: 5 };
    const run = (params) => {
        const est = new n4m.ReflectanceFromReferences({ ...references, ...params });
        try { return Array.from(est.fit(X).transform(X).data); } finally { est.dispose(); }
    };
    const clipped = run({ clip: "unit_interval" });
    assert.equal(Math.min(...clipped), 0);
    assert.equal(Math.max(...clipped), 1);
    assert.deepEqual(run({ preset: "plantcv" }), clipped);
}

{
    // getMask takes the target as fit does: a vector or a rows x targets matrix.
    const Y = { data: Float64Array.from(Array.from(yTrain).flatMap((v) => [v, -v])), rows: xTrain.rows, cols: 2 };
    const est = new n4m.XOutlierFilter().fit(xTrain, Y);
    assert.deepEqual(est.getMask(xTrain, Y), est.getMask(xTrain, yTrain));
    assert.throws(() => est.getMask(xTrain, { data: Y.data.slice(2), rows: xTrain.rows - 1, cols: 2 }),
        /y must have \d+ rows/);
    est.dispose();
}

const yTest = Float64Array.from(fixture.y_test);
const checkMask = (est, c, label) => {
    if (c.mask) close(est.getMask(xTest, yTest).map(Number), c.mask, 0, `${label} mask`);
};

const reportOperands = process.argv.includes("--report-operands");
let failures = 0;
const checkCase = (c, operation, run) => {
    if (reportOperands) operandErrors = [];
    try {
        run();
        if (reportOperands) console.log(JSON.stringify({
            method_id: c.method_id, operation, status: "pass", operands: operandErrors,
        }));
    } catch (error) {
        ++failures;
        if (!reportOperands) console.error(error);
        console.log(JSON.stringify({ method_id: c.method_id, operation, status: "failure", reason: error.message }));
    } finally {
        operandErrors = undefined;
    }
};

for (const Cls of [n4m.PLSDA, n4m.OPLSDA]) {
    const fitted = new Cls().fit(xTrain, fixture.labels_train);
    try {
        const labels = fitted.classes();
        const scores = fitted.decisionFunction(xTest).data;
        const predicted = fitted.predictLabels(xTest);
        for (let i = 0; i < predicted.length; ++i) {
            const row = scores.slice(i * labels.length, (i + 1) * labels.length);
            assert.equal(predicted[i], labels[row.indexOf(Math.max(...row))]);
        }
        assert.equal(fitted.predictProba(xTest).data.length, scores.length);
    } finally {
        fitted.dispose();
    }
}

// AOM-PLS-DA: the stored reference is an enumeration by pls::simpls.fit and scikit-learn.
const enumerated = JSON.parse(readFileSync(
    new URL("../../../parity/fixtures/aom_pls_da_v1.json", import.meta.url), "utf-8"));
for (const [name, c] of Object.entries(enumerated.cases)) {
    const { X, y, X_new: held } = enumerated.data[c.data];
    const model = new n4m.AOMPLSDA({ selection: c.selection, n_components: c.n_components,
        max_components: c.max_components, C: c.C,
        ...(c.n_operators === 1 ? { op_kinds: [0], param_offsets: [0, 0], op_params: [] } : {}) });
    try {
        model.fit(matrix(X), y, c.default_folds ? {} : { foldIds: c.fold_ids });
        assert.deepEqual(Array.from(model.fitResult().selected_operator_indices, Number),
            Array(c.selected_n_components).fill(c.selected_operator), name);
        close(model.predictProba(matrix(held)).data, c.probabilities.flat(), 2e-8, name);
        assert.deepEqual(model.predictLabels(matrix(held)), c.labels, name);
    } finally {
        model.dispose();
    }
}

// The AOM-Ridge classifier: the stored reference is an enumeration by scikit-learn.
const ridged = JSON.parse(readFileSync(
    new URL("../../../parity/fixtures/aom_ridge_classifier_v1.json", import.meta.url), "utf-8"));
for (const [name, c] of Object.entries(ridged.cases)) {
    const { X, y, X_new: held } = ridged.data[c.data];
    const [low, high, size] = c.grid;
    const model = new n4m.AOMRidgeClassifier({ alpha_grid_low: low, alpha_grid_high: high,
        alpha_grid_size: size, C: c.C,
        ...(c.n_operators === 1 ? { op_kinds: [0], param_offsets: [0, 0], op_params: [] } : {}) });
    try {
        model.fit(matrix(X), y, c.default_folds ? {} : { foldIds: c.fold_ids });
        assert.equal(model.fitResult().selected_candidate_id, c.selected_candidate, name);
        close(model.predictProba(matrix(held)).data, c.probabilities.flat(), 1e-9, name);
        assert.deepEqual(model.predictLabels(matrix(held)), c.labels, name);
    } finally {
        model.dispose();
    }
}

// Koopman PLS: the stored reference is scikit-learn for the PLS and PyDMD for the dynamics.
const koopman = JSON.parse(readFileSync(
    new URL("../../../parity/fixtures/koopman_pls_v1.json", import.meta.url), "utf-8"));
for (const [name, c] of Object.entries(koopman.cases)) {
    const model = new n4m.KoopmanPLS(c.params);
    try {
        model.fit(matrix(c.X), matrix(c.y), { groups: c.groups, externalParameter: c.time });
        close(model.predict(matrix(c.X_new)).data, c.predictions.flat(), 1e-9, name);
    } finally {
        model.dispose();
    }
}

for (const c of fixture.cases) checkCase(c, c.n4me_base64 === null ? "fit" : "fit_and_replay", () => {
    const Cls = byMethod.get(c.method_id);
    if (c.n4me_base64 === null) {
        // Train-only filters have no serializable state.
        const fitted = new Cls(c.params).fit(xTrain, yTrain, inputsFor(c.fit_inputs));
        checkMask(fitted, c, `${c.method_id} JS fit`);
        fitted.dispose();
        return;
    }
    const payload = Uint8Array.from(Buffer.from(c.n4me_base64, "base64"));
    const est = n4m.NativeEstimator.fromN4me(payload);
    try {
        assert.equal(est.methodId, c.method_id);
        // Training rows leave only with the explicit opt-in.
        if (est.containsTrainingRows()) assert.throws(() => est.toN4me(), /training rows/);
        const reexported = est.toN4me({ allowTrainingRows: true });
        assert.deepEqual(reexported, payload, `${c.method_id} re-export`);
        if (c.predict) {
            close(est.predict(xTest).data, c.predict.flat(), REPLAY_TOL, `${c.method_id} predict`);
        } else {
            assert.equal(typeof est.predict, "undefined", `${c.method_id} must not predict`);
        }
        if (c.selected_indices) assert.deepEqual(est.selectedIndices(), c.selected_indices);
        if (c.classes) checkClassifier(est, c, REPLAY_TOL, c.method_id);
        checkMask(est, c, c.method_id);
        if (c.transform) {
            close(est.transform(xTest).data, c.transform.flat(), REPLAY_TOL, `${c.method_id} transform`);
        } else {
            assert.equal(typeof est.transform, "undefined", `${c.method_id} must not transform`);
        }
    } finally {
        est.dispose();
    }

    const target = c.no_target ? undefined : c.y ? matrix(fixture[c.y]) : c.classes ? fixture.labels_train : yTrain;
    const fitted = new Cls(c.params).fit(xTrain, target, inputsFor(c.fit_inputs));
    try {
        const label = `${c.method_id} JS fit`;
        if (c.classes) checkClassifier(fitted, c, 1e-9, label);
        checkMask(fitted, c, label);
        if (c.predict) close(fitted.predict(xTest).data, c.predict.flat(), 1e-9, label);
        if (c.selected_indices) assert.deepEqual(fitted.selectedIndices(), c.selected_indices, label);
        if (c.transform) close(fitted.transform(xTest).data, c.transform.flat(), 1e-9, label);
    } finally {
        fitted.dispose();
    }
});

// Procedures: the same parameters give the Python run's folds, augmented rows
// and named outputs.
for (const c of fixture.procedures) checkCase(c, "run", () => {
    const proc = new (n4m.methodClass(c.method_id))(c.params);
    assert.ok(proc instanceof n4m.NativeProcedure, c.method_id);
    const X = c.x === "x_train" ? xTrain : matrix(fixture[c.x]);
    const y = c.inputs.includes("y") ? Float64Array.from(fixture[c.y ?? "y_train"]) : undefined;
    if (c.folds) {
        const folds = proc.split(X, y, c.inputs.includes("groups") ? fixture.groups : undefined);
        assert.equal(folds.length, c.folds.length, `${c.method_id} fold count`);
        for (const [i, fold] of folds.entries()) {
            close(fold.train, c.folds[i][0], 0, `${c.method_id} fold ${i} train`);
            close(fold.test, c.folds[i][1], 0, `${c.method_id} fold ${i} test`);
        }
    }
    if (c.X) {
        const axis = c.inputs.includes("axis") ? fixture.axis : undefined;
        if (c.Y) {
            const out = proc.augment(X, y, axis);
            close(out.X.data, c.X.flat(), REPLAY_TOL, `${c.method_id} augment`);
            close(out.Y.data, c.Y, REPLAY_TOL, `${c.method_id} augment targets`);
        } else {
            close(proc.augment(X, axis).data, c.X.flat(), REPLAY_TOL, `${c.method_id} augment`);
        }
    }
    if (c.outputs) {
        const inputs = {
            ...(c.inputs.includes("X_target") ? { XTarget: matrix(fixture.x_target) } : {}),
            ...(c.inputs.includes("fold_ids") ? { foldIds: fixture.fold_ids } : {}),
            ...(c.inputs.includes("groups") ? { groups: fixture.groups } : {}),
            ...(c.inputs.includes("labels") ? { labels: c.labels } : {}),
        };
        const out = proc.run(X, y, inputs);
        assert.deepEqual(Object.keys(out).sort(), Object.keys(c.outputs).sort(), c.method_id);
        for (const [name, expected] of Object.entries(c.outputs)) {
            const got = out[name];
            if (c.nan_masks?.[name]) {
                const mask = c.nan_masks[name].flat();
                close(Array.from(got.data, v => Number(Number.isNaN(v))), mask, 0, `${name} NaN mask`);
                const valid = (_, i) => !mask[i];
                close(got.data.filter(valid), expected.flat().filter(valid), 1e-9, `${c.method_id}.${name}`);
            } else if (typeof expected === "number") close([got], [expected], 1e-9, `${c.method_id}.${name}`);
            else if (typeof expected[0] === "string") assert.deepEqual(got, expected, `${c.method_id}.${name}`);
            else close(got.data ?? got, expected.flat(), 1e-9, `${c.method_id}.${name}`);
        }
    }
});
for (const Ctor of [n4m.Mixup, n4m.LocalMixup]) {
    const sameDraw = new Ctor({ seed: 3 }).augment(xTrain, yTrain);
    const traced = new Ctor({ seed: 3, return_lineage: true }).augment(xTrain, yTrain);
    assert.equal(sameDraw.lineage, undefined);
    assert.deepEqual(traced.X, sameDraw.X);
    assert.deepEqual(traced.Y, sameDraw.Y);
    const { partnerIndices, primaryWeights } = traced.lineage;
    assert.equal(partnerIndices.length, xTrain.rows);
    assert.equal(primaryWeights.length, xTrain.rows);
    const mixed = (source, cols) => Float64Array.from(source, (_, i) => {
        const row = Math.floor(i / cols);
        const partner = partnerIndices[row];
        const weight = primaryWeights[row];
        assert.ok(Number.isInteger(partner) && partner >= 0 && partner < xTrain.rows);
        assert.ok(weight >= 0 && weight <= 1);
        return weight * source[i] + (1 - weight) * source[partner * cols + i % cols];
    });
    close(traced.X.data, mixed(xTrain.data, xTrain.cols), 1e-14, `${Ctor.name} lineage spectra`);
    close(traced.Y.data, mixed(yTrain, traced.Y.cols), 1e-14, `${Ctor.name} lineage targets`);
}
assert.throws(() => n4m.methodClass("models.pls.missing"), /no n4m role class/);
const native = n4m.manifest();
const transfer = native.methods.find(m => m.method_id === "utilities.transfer_metrics");
assert.equal(transfer.target_domain_alignment.length, 2);
assert.equal(native.methods.find(m => m.method_id === "augmentation.environmental.temperature").axis_unit_required, "nm");
assert.deepEqual(native.methods.find(m => m.method_id === "models.multiblock.rosa").selection_outputs,
    ["selected_block_per_component"]);
const fixtureIds = [...estimatorIds, ...fixture.procedures.map(c => c.method_id)];
assert.deepEqual(native.methods.filter(m => m.x_required !== false).map(m => m.method_id).sort(), fixtureIds.sort());
if (failures) process.exitCode = 1;
for (const m of native.methods) assert.ok(n4m.methodClass(m.method_id), m.method_id);

assert.throws(() => new n4m.GroupSparsePLS().fit(xTrain, yTrain), /feature_groups/);
assert.throws(() => new n4m.CPPLS().fit(xTrain, yTrain, { groups: new Array(xTrain.rows).fill(1) }),
              /not used/);
assert.throws(() => new n4m.PLSRegression({ solver: "bogus" }).fit(xTrain, yTrain), /solver/);
assert.throws(() => new n4m.PLSLDA().fit(xTrain), /labels/);

// OPLS: the generated class fits, and its N4ME
// state replays the same predictions, scores and bytes.
{
    const opls = new n4m.OPLS({ n_components: 3, scale_x: false, scale_y: false })
        .fit(xTrain, yTrain);
    assert.equal(opls.methodId, "models.pls.opls");
    const state = opls.toN4me();
    const replay = n4m.NativeEstimator.fromN4me(state);
    assert.equal(replay.methodId, "models.pls.opls");
    assert.deepEqual(replay.predict(xTest).data, opls.predict(xTest).data);
    const scores = opls.transform(xTest);
    assert.equal(scores.cols, 3);
    assert.deepEqual(replay.transform(xTest).data, scores.data);
    assert.deepEqual(replay.toN4me(), state);
    replay.dispose();
    opls.dispose();
}

// getParams: the value in use of each parameter, of a new estimator and of an imported state.
{
    const robust = new n4m.RobustPLS({ n_components: 2 });
    const used = robust.getParams();
    assert.deepEqual([used.n_components, used.max_irls_iter, used.preset, used.center_x],
        [2, 30, "none", true]);
    const item = fixture.cases.find((c) => c.method_id === "models.regularized.robust_pls");
    const stored = n4m.NativeEstimator.fromN4me(Buffer.from(item.n4me_base64, "base64"));
    const held = stored.getParams();
    assert.deepEqual([held.max_irls_iter, held.huber_k, held.preset],
        [30, 0, "none"]);
    assert.deepEqual(new n4m.RobustPLS(held).getParams(), held);
    const lists = new n4m.AOMChainRidgePLS({ pls_components: [1, 2], ridge_lambdas: [0.1, 1.5] }).getParams();
    assert.deepEqual([lists.pls_components, lists.ridge_lambdas], [[1, 2], [0.1, 1.5]]);
    stored.dispose();
}

// The number of columns that a method gives, before any fit.
assert.deepEqual(new n4m.SNV().outputColumns(80), { form: "exact", columns: 80 });
assert.deepEqual(new n4m.IntegerKBinsDiscretizer({ encode: "onehot", n_bins: 4 }).outputColumns(5),
    { form: "at_most", columns: 20 });
assert.deepEqual(new n4m.Ridge().outputColumns(80), { form: "unknown" });
assert.throws(() => new n4m.PLSRegression({ n_components: 50 }).outputColumns(20),
    /n_components upper bound is 20; got 50/);

// Imported estimators and pipelines keep their parameters on refit.
{
    for (const id of ["aom_pop.aom_pls", "aom_pop.aom_pls_superblock", "models.local.lw_pls",
        "models.ensembles.random_subspace_pls"]) {
        const c = fixture.cases.find((item) => item.method_id === id);
        const state = Uint8Array.from(Buffer.from(c.n4me_base64, "base64"));
        const given = [{ methodId: id, params: c.params }];
        const pipeline = n4m.RolePipeline.fromStates(given, [state]);
        for (const model of [n4m.NativeEstimator.fromN4me(state), pipeline]) {
            close(model.fit(xTrain, yTrain).predict(xTest).data, c.predict, 1e-9, `${id} fitted again`);
            model.dispose();
        }
    }
    const id = "models.regularized.robust_pls";
    for (const step of [id, "aom_pop.aom_pls", { methodId: id, params: { preset: "chemometrics_1_4_4_l1m" } }]) {
        const fitted = n4m.RolePipeline.fromSteps([step]).fit(xTrain, yTrain);
        const imported = n4m.RolePipeline.fromStates([step], fitted.exportStates());
        assert.deepEqual(imported.steps, [step]);
        imported.dispose();
        fitted.dispose();
    }
}

console.log(`estimator roles: ${fixture.cases.length} estimators and ${fixture.procedures.length} procedures checked in JS/WASM, ${failures} failures`);

// Independent two-sequence population statistics, with physical time spans.
const ragged = new n4m.RaggedSummary({offsets: [0, 2, 3], time_coordinates: [0, 0.25, 0]});
const summaries = ragged.run(matrix([[1, 2], [3, 4], [6, 8]])).features;
assert.deepEqual([summaries.rows, summaries.cols], [2, 11]);
close(summaries.data, [2, 1, 1, 3, 3, 1, 2, 4, 2, 0.25, 1,
    6, 0, 6, 6, 8, 0, 8, 8, 1, 0, 1], 1e-12, "native ragged summary");
console.log("independent ragged population summary PASS");

const cropPositions = new n4m.CropTransformer({start: 1, end: 3});
try {
    cropPositions.fit(xTrain);
    assert.deepEqual(Array.from(cropPositions.fitResult().axis_positions.data), [1, 2]);
} finally {
    cropPositions.dispose();
}

const affineModel = new n4m.Ridge().fit(xTrain, yTrain);
const nonAffine = new n4m.SNV().fit(xTrain);
try {
    const result = n4m.explainLinearEstimator(affineModel, xTrain, xTrain);
    assert.ok(result.additivityMaxAbsError < 1e-12);
    assert.throws(() => n4m.explainLinearEstimator(nonAffine, xTrain, xTrain));
} finally {
    affineModel.dispose();
    nonAffine.dispose();
}

const campaignBank = {chain_offsets: [0, 1, 2], op_kinds: [0, 7], param_offsets: [0, 0, 1], chain_params: [1]};
for (const model of [new n4m.AomChainScreenRefit(campaignBank),
    new n4m.AomStagedChainCampaign({...campaignBank, stage_offsets: [0, 1, 2]})]) {
    try {
        model.fit(xTrain, yTrain);
        assert.equal(model.predict(xTrain).rows, xTrain.rows);
    } finally {
        model.dispose();
    }
}

// The last column is constant: it comes back to its constant.
const scaled = matrix([[1, 200, 5], [2, 400, 5], [4, 100, 5], [3, 50, 5]]);
for (const scaler of [new n4m.StandardScale(), new n4m.SimpleScale(), new n4m.Normalize(),
    new n4m.BaselineCenter()]) {
    const imported = n4m.NativeEstimator.fromN4me(scaler.fit(scaled).toN4me());
    try {
        for (const fitted of [scaler, imported]) {
            close(fitted.inverseTransform(fitted.transform(scaled)).data, scaled.data, 1e-13,
                `${scaler.methodId} inverse`);
        }
    } finally {
        scaler.dispose();
        imported.dispose();
    }
}
assert.equal("inverseTransform" in new n4m.SNV(), false);

// Flush the qualification transcript before the independent reference check.
if (reportOperands) await new Promise(resolve => process.stdout.write("", resolve));
checkTransferChoice();
