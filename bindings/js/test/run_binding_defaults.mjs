// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// A convenience wrapper that is called without a hyper-parameter gives the same
// numbers as the native role with its declared defaults. The expected values come
// from the roles and from the native manifest, so no default is repeated here.

import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();

let state = 20261222;
const uniform = () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648;
};
const ROWS = 40, COLS = 24;
const matrix = (rows, cols, value) => ({ rows, cols,
    data: Float64Array.from({ length: rows * cols }, (_, i) => value(Math.floor(i / cols), i % cols)) });
// Positive smooth spectra whose columns have very different spreads.
const latent = Array.from({ length: ROWS }, () => [uniform(), uniform(), uniform()]);
const X = matrix(ROWS, COLS, (i, j) => 0.2 + 0.02 * j
    + latent[i][0] * Math.exp(-(((j - 6) / 3) ** 2)) + latent[i][1] * 0.3 * Math.exp(-(((j - 15) / 4) ** 2))
    + latent[i][2] * 0.01 * j + 0.004 * (1 + j / 4) * uniform());
const y = matrix(ROWS, 1, (i) => 3 * latent[i][0] - latent[i][1] + 0.1 * uniform());
const Y2 = matrix(ROWS, 2, (i, t) => (t ? 0.2 * latent[i][1] + latent[i][2] : 3 * latent[i][0]) + 0.05 * uniform());
const signedX = matrix(ROWS, COLS, (i, j) => X.data[i * COLS + j] - 0.4);

const methods = new Map(n4m.manifest().methods.map((m) => [m.method_id, m]));
const role = (id, params = {}) => Object.assign(new (n4m.methodClass(id))(), { params });
const close = (actual, expected, label, tol = 1e-10) => {
    assert.equal(actual.length, expected.length, label);
    const scale = Math.max(1e-12, ...expected.map(Math.abs));
    const worst = Math.max(...Array.from(expected, (v, i) => Math.abs(v - actual[i]) / scale));
    assert.ok(worst <= tol, `${label}: relative difference ${worst}`);
};
const failures = [];
let checks = 0;
const check = (label, body) => {
    checks += 1;
    try { body(); } catch (error) { failures.push(`${label}: ${error.message}`); }
};

// Regression models: fitModel(token) equals the estimator role.
const MODELS = {
    PLS: "models.pls.pls_fit_simple", PCR: "models.pls.pcr", Ridge: "models.regularized.ridge",
    RidgePLS: "models.regularized.ridge_pls", ContinuumRegression: "models.regularized.continuum_regression",
    RobustPLS: "models.regularized.robust_pls", CPPLS: "models.pls.cppls",
    SparseSIMPLS: "models.sparse.sparse_simpls", FusedSparsePLS: "models.sparse.fused_sparse_pls",
    BaggingPLS: "models.ensembles.bagging_pls", BoostingPLS: "models.ensembles.boosting_pls",
    RandomSubspacePLS: "models.ensembles.random_subspace_pls", ECR: "models.specialized.ecr",
};
for (const [token, id] of Object.entries(MODELS)) {
    check(`fitModel ${token}`, () => {
        const declared = methods.get(id).params.some((p) => p.name === "n_components");
        for (const target of token === "RobustPLS" ? [y] : [y, Y2]) {
            const expected = role(id, declared ? { n_components: 2 } : {}).fit(X, target).predict(X);
            close(n4m.predictModel(n4m.fitModel(token, X, target, 2), X).data, expected.data,
                `${token}, ${target.cols} target(s)`);
        }
    });
}
const blockSizes = [10, 14], groupIds = Array.from({ length: COLS }, (_, j) => Math.floor(j / 6));
const MORE = [
    ["MIRPLS", "models.multiblock.mir_pls", Y2, [], {}],
    ["MBPLS", "models.multiblock.mb_pls", y, blockSizes, { blocks: blockSizes }],
    ["MissingAwareNIPALS", "models.specialized.missing_aware_nipals", y, [], {}],
];
for (const [token, id, target, params, inputs] of MORE) {
    check(`fitModel ${token}`, () => close(n4m.predictModel(n4m.fitModel(token, X, target, 2, params), X).data,
        role(id, { n_components: 2 }).fit(X, target, inputs).predict(X).data, token));
}
check("fitModel PLSDA", () => {
    const labels = latent.map((row) => (row[0] < 0.33 ? 0 : row[0] < 0.66 ? 1 : 2));
    const oneHot = matrix(ROWS, 3, (i, c) => Number(labels[i] === c));
    close(n4m.predictModel(n4m.fitModel("PLSDA", X, oneHot, 2), X).data,
        role("models.classification.pls_da", { n_components: 2 }).fit(X, labels).decisionFunction(X).data, "PLSDA");
});
check("fitModel GroupSparsePLS", () => close(
    n4m.predictModel(n4m.fitModel("GroupSparsePLS", X, y, 2, [0, ...groupIds]), X).data,
    role("models.sparse.group_sparse_pls", { n_components: 2 }).fit(X, y, { featureGroups: groupIds })
        .predict(X).data, "GroupSparsePLS"));
check("fitModel O2PLS", () => {
    const Y4 = matrix(ROWS, 4, (i, t) => X.data[i * COLS + 5 * t] + 0.05 * uniform());
    close(n4m.predictModel(n4m.fitModel("O2PLS", X, Y4, 2), X).data,
        role("models.multiblock.o2pls", { n_predictive: 2 }).fit(X, Y4).predict(X).data, "O2PLS");
});
check("fitModel NPLS", () => close(n4m.predictModel(n4m.fitModel("NPLS", X, y, 2, [6, 4]), X).data,
    role("models.specialized.tensor_pls", { n_components: 2, mode_j: 6, mode_k: 4 }).fit(X, y).predict(X).data, "NPLS"));

// Operator-adaptive models.
check("fitAom", () => close(n4m.predictModel(n4m.fitAom(X, y, 3), X).data,
    role("aom_pop.aom_pls", { max_components: 3 }).fit(X, y).predict(X).data, "fitAom"));
check("fitPop", () => close(n4m.predictModel(n4m.fitPop(X, y, 3), X).data,
    role("aom_pop.pop_pls", { max_components: 3 }).fit(X, y).predict(X).data, "fitPop"));
check("fitAomRidge", () => close(n4m.predictModel(n4m.fitAomRidge(X, y), X).data,
    role("aom_pop.ridge_blender").fit(X, y).predict(X).data, "fitAomRidge"));
check("fitAomStack", () => close(n4m.predictModel(n4m.fitAomStack(X, y), X).data,
    role("aom_pop.operator_pls_stack").fit(X, y).predict(X).data, "fitAomStack"));
check("fitAomChain", () => {
    const chain = { chainOffsets: [0, 1, 2], operatorKinds: [0, 7], parameterOffsets: [0, 0, 1], parameters: [1] };
    close(n4m.predictModel(n4m.fitAomChain(X, y, chain, { head: "ridge", ridgeLambdas: [0.1, 1] }), X).data,
        role("aom_pop.aom_chain_sweep", { chain_offsets: chain.chainOffsets, op_kinds: chain.operatorKinds,
            param_offsets: chain.parameterOffsets, chain_params: chain.parameters, head: undefined,
            ridge_lambdas: [0.1, 1] }).fit(X, y).predict(X).data, "fitAomChain");
});

// Preprocessing: ppCreate(token) equals the transformer role.
const OPERATORS = {
    StandardNormalVariate: "preprocessing.scatter.snv",
    SavitzkyGolay: "preprocessing.derivatives.savitzky_golay",
    Derivative: "preprocessing.derivatives.first_derivative",
    Detrend: "preprocessing.baselines.detrend", GaussianFilter: "preprocessing.smoothing.gaussian",
    AsLS: "preprocessing.baselines.asls", AirPLS: "preprocessing.baselines.airpls",
    ArPLS: "preprocessing.baselines.arpls", ModPoly: "preprocessing.baselines.modpoly",
    IModPoly: "preprocessing.baselines.imodpoly", SNIP: "preprocessing.baselines.snip",
    RollingBall: "preprocessing.baselines.rolling_ball", IAsLS: "preprocessing.baselines.iasls",
    BEADS: "preprocessing.baselines.beads",
    ToAbsorbance: "preprocessing.signal_conversion.to_absorbance",
    FromAbsorbance: "preprocessing.signal_conversion.from_absorbance",
    PercentToFraction: "preprocessing.signal_conversion.percent_to_fraction",
    FractionToPercent: "preprocessing.signal_conversion.fraction_to_percent",
    KubelkaMunk: "preprocessing.signal_conversion.kubelka_munk",
    RobustNormalVariate: "preprocessing.scatter.robust_snv", LocalSNV: "preprocessing.scatter.local_snv",
    AreaNormalization: "preprocessing.scatter.area_normalization",
    NorrisWilliams: "preprocessing.derivatives.norris_williams",
    LogTransform: "preprocessing.scaling.log_transform",
    WaveletDenoise: "preprocessing.wavelets.wavelet_denoise",
};
for (const [token, id] of Object.entries(OPERATORS)) {
    // Signed values reach the clipping and zero-area branches; the logarithm has a
    // data-dependent offset there, which the stateless surface does not offer.
    for (const [kind, input] of [["positive", X], ["signed", token === "LogTransform" ? X : signedX]]) {
        check(`ppCreate ${token} (${kind})`, () => {
            const op = n4m.ppCreate(token);
            try {
                close(n4m.ppTransform(op, input.data, ROWS, COLS),
                    role(id).fit(input).transform(input).data, token);
            } finally { n4m.ppDestroy(op); }
        });
    }
}
// The positional parameters reach the parameter of the same name.
check("positional parameters", () => {
    const op = n4m.ppCreate("SavitzkyGolay", [9, 3, 1, 4]);
    close(n4m.ppTransform(op, X.data, ROWS, COLS), role("preprocessing.derivatives.savitzky_golay",
        { window_length: 9, polyorder: 3, deriv: 1, mode: "interp" }).fit(X).transform(X).data, "SavitzkyGolay");
    n4m.ppDestroy(op);
    assert.throws(() => n4m.ppCreate("Detrend", [1, 2]), /unconstructable/);
});

// Splitters: the same rows as the splitter role.
const groups = Array.from({ length: ROWS }, (_, i) => Math.floor(i / 2));
const sorted = (values) => Array.from(values, Number).sort((a, b) => a - b);
const SPLITTERS = {
    KennardStone: ["splitters.kennard_stone", X, null], SPXY: ["splitters.spxy", X, y],
    SPXYFold: ["splitters.spxy_fold", X, y], SPXYGroupFold: ["splitters.spxy_g_fold", X, y, groups],
    KMeans: ["splitters.kmeans", X, null], KBinsStratified: ["splitters.kbins_stratified", null, y],
    BinnedStratGroupFold: ["splitters.binned_strat_group_kfold", null, y, groups],
    SystematicCircular: ["splitters.systematic_circular", null, y],
    DataTwinning: ["splitters.split_splitter", X, null],
};
for (const [kind, [id, x, target, g]] of Object.entries(SPLITTERS)) {
    check(`splitNative ${kind}`, () => {
        const folds = role(id).split(x ?? X, target ?? undefined, g);
        folds.forEach((fold, foldIndex) => {
            const split = n4m.splitNative(kind, x, target, { ...(g ? { groups: g } : {}), foldIndex });
            assert.deepEqual(sorted(split.testIndices), sorted(fold.test), kind);
        });
        if (folds.length > 1) {
            assert.throws(() => n4m.splitNative(kind, x, target,
                { ...(g ? { groups: g } : {}), foldIndex: folds.length }), /fold configuration/);
        } else {
            assert.deepEqual(sorted(n4m.computeSplitIndices(kind, X, target).testIndices),
                sorted(folds[0].test), kind);
        }
    });
}

// Outlier filters and the spectral encoder.
for (const [kind, id] of [["leverage", "filters.high_leverage"], ["quality", "filters.spectral_quality"]]) {
    check(`CompositeFilter ${kind}`, () => {
        const outlying = { ...X, data: X.data.slice() };
        for (let j = 0; j < COLS; j += 2) outlying.data[3 * COLS + j] += 5;
        for (let j = 0; j < COLS / 2 + 2; ++j) outlying.data[7 * COLS + j] = 0;
        const filter = new n4m.CompositeFilter("any", [{ kind }]).fit(outlying);
        assert.deepEqual(filter.apply(outlying).keep,
            Array.from(role(id).fit(outlying).getMask(outlying), Boolean));
        filter.dispose();
    });
}
check("SpectralEncoder", () => {
    const wide = matrix(ROWS, 160, (i, j) => X.data[i * COLS + (j % COLS)] + 0.01 * uniform());
    for (const kind of ["lvse", "gcu"]) {
        const encoder = new n4m.SpectralEncoder({ kind }).fit(wide);
        close(encoder.transform(wide).data, role("preprocessing.feature_selection.spectral_encoding", { kind })
            .fit(wide).transform(wide).data, kind);
        encoder.dispose();
    }
});

assert.deepEqual(failures, [], `${failures.length} of ${checks} wrappers disagree with their role`);
console.log(`JS binding defaults: ${checks} wrappers equal their native role`);
