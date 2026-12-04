// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Dedicated exact-replay route through the public n4m npm / WASM API.
//
//   node replay_witness.mjs DIST/index.js METHOD [FIXTURE]
//
// METHOD is one of ranking, hdbscan, fanova, mixed, modelshap, treeshap or
// preflight. Each method calls the exported functions on the inputs embedded
// in the matching R driver (ranking.R, hdbscan.R, ...) and prints the rows of
// the standalone C++ witness. The script contains no numerical code: it only
// reorders and flattens results and casts integers to binary64. Values the API
// reports as null (nonfinite) are printed as NaN, unless the result names their
// nonfinite kind (nonfinite_diagnostics). fANOVA rows hold the API's unique i < j
// pairs (see matched_witness_replays.canonical_rows).
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [distIndex, method, fixture] = process.argv.slice(2);
const api = await import(pathToFileURL(distIndex).href);
await api.loadModule();

const view = new DataView(new ArrayBuffer(8));
const hexDouble = (text) => { view.setBigUint64(0, BigInt(`0x${text}`)); return view.getFloat64(0); };
const doubleHex = (value) => {
    view.setFloat64(0, value === null ? NaN : Number(value));
    return view.getBigUint64(0).toString(16).padStart(16, "0");
};
const emit = (prefix, id, values) => console.log([prefix, id, ...Array.from(values, doubleHex)].join(" "));
const matrix = (rows, cols, values) => ({ data: Float64Array.from(values), rows, cols });
const jsonNumber = (value) => (value === null || !Number.isFinite(Number(value)) ? null : Number(value));

const RANKING_METHODS = ["average_rank", "elo", "bradley_terry", "trueskill", "openskill"];
const CANDIDATE_FIELDS = ["score", "uncertainty", "average_rank", "observations", "matches", "component",
    "wins", "ties", "losses", "rank"];

function runRanking() {
    const fields = readFileSync(fixture, "utf8").split(/\s+/).filter(Boolean);
    let cursor = 0;
    const take = (n) => {
        if (cursor + n > fields.length) throw new Error("truncated ranking fixture");
        cursor += n;
        return fields.slice(cursor - n, cursor);
    };
    while (cursor < fields.length) {
        const [id] = take(1);
        const [code, higher, rows, cols] = take(4).map(Number);
        const scores = take(rows * cols).map(Number);
        const present = Uint8Array.from(take(rows * cols), (v) => (Number(v) === 1 ? 1 : 0));
        present.forEach((flag, i) => { if (!flag) scores[i] = NaN; });
        const r = api.rank(matrix(rows, cols, scores), present,
            { method: RANKING_METHODS[code], higher_is_better: higher === 1 });
        const candidates = r.candidates.flatMap((c) => CANDIDATE_FIELDS.map((key) => c[key]));
        const summary = [r.coverage.blocks, r.coverage.complete_blocks, r.coverage.paired_comparisons,
            r.coverage.connected_components, r.inference.friedman_statistic, r.inference.degrees_of_freedom,
            r.convergence.converged ? 1 : 0, r.convergence.iterations, r.inference.friedman_p_value];
        const row = { id, candidates: candidates.map(jsonNumber), summary: summary.map(jsonNumber) };
        console.log(`N4M_RANKING_ROUTE_ROW ${JSON.stringify(row)}`);
    }
}

function runHdbscan() {
    const spec = JSON.parse(readFileSync(fixture, "utf8"));
    for (const c of spec.cases) {
        const p = c.params;
        const r = api.clusterHdbscan(matrix(c.rows, c.cols, c.input_hex.map(hexDouble)), {
            minClusterSize: p.min_cluster_size, minSamples: p.min_samples,
            selection: ["eom", "leaf"][p.selection_method], allowSingleCluster: Boolean(p.allow_single_cluster),
        });
        const sizes = new Array(r.persistence.length).fill(0);
        for (const label of r.labels) if (label >= 0) sizes[label] += 1;
        const hex = (values) => Array.from(values, doubleHex);
        const row = {
            id: c.name, labels: r.labels.map(Number), cluster_sizes: sizes,
            membership: hex(r.membership), outlier_scores: hex(r.outlierScores), persistence: hex(r.persistence),
            tree_parent: r.tree.map((n) => n.parent), tree_size: r.tree.map((n) => n.size),
            tree_label: r.tree.map((n) => n.label), tree_lambda_birth: hex(r.tree.map((n) => n.lambdaBirth)),
            tree_lambda_death: hex(r.tree.map((n) => n.lambdaDeath)),
            tree_stability: hex(r.tree.map((n) => n.stability)),
        };
        console.log(`N4M_HDBSCAN_ROUTE_ROW ${JSON.stringify(row)}`);
    }
}

const FANOVA_DIAGNOSTICS = ["fit_state", "observations", "features", "trees", "informative_trees",
    "marginal_evaluations", "total_variance_mean", "remaining_fraction", "train_rmse", "validation_rmse",
    "validation_r2"];

function runFanova() {
    const xs = [], a = [], b = [];
    for (let i = 0; i < 32; ++i) {
        a.push(Math.floor(i / 2) % 2);
        b.push(i % 2);
        xs.push(a[i], b[i]);
    }
    const x = matrix(32, 2, xs), bounds = matrix(2, 2, [0, 1, 0, 1]), types = Uint32Array.from([0, 2]);
    const plans = {
        main_only: a.map((v, i) => 2 * v + b[i]),
        interaction: a.map((v, i) => 2 * v + b[i] + 3 * v * b[i]),
        constant: new Array(32).fill(2),
    };
    // The options parser runs before the backend check, so probe availability
    // without the seed (bindings without bigint options refuse a seed above 2^53).
    const probe = api.fanova(x, matrix(32, 1, plans.constant), types, bounds, { n_trees: 12 });
    if (probe.reason === "fanova_backend_not_compiled") {
        emit("FANOVA", "backend_off", [0]);
        return;
    }
    for (const [id, y] of Object.entries(plans)) {
        const validation = id === "constant" ? {} : { X_valid: matrix(4, 2, xs.slice(0, 8)), y_valid: matrix(4, 1, y.slice(0, 4)) };
        const fit = api.fanova(x, matrix(32, 1, y), types, bounds, {
            n_trees: 12, seed: 9007199254740993n, max_order: id === "main_only" ? 1 : 2, ...validation,
        });
        if (fit.state !== (id === "constant" ? "unavailable" : "ready")) throw new Error(`unexpected fANOVA state for ${id}`);
        const p = 2;
        const mains = fit.feature_importance.flatMap((e) => [e.fraction, e.tree_sd]);
        // The API lists each unordered pair once (i < j, row-major). With max_order=1 it
        // lists none, and the ABI contract reports every pair as NaN (absent).
        const upper = [];
        for (let i = 0; i < p; ++i) for (let j = i + 1; j < p; ++j) upper.push([i, j]);
        const listed = JSON.stringify(fit.interactions.map((e) => e.indices));
        if (listed !== JSON.stringify(upper) && listed !== "[]") throw new Error(`unexpected fANOVA interaction listing for ${id}: ${listed}`);
        const pairs = fit.interactions.length ? fit.interactions.flatMap((e) => [e.fraction, e.tree_sd])
            : new Array(2 * upper.length).fill(NaN);
        emit("FANOVA", id, [...mains, ...pairs, ...FANOVA_DIAGNOSTICS.map((key) => fit.diagnostics[key])]);
    }
}

const MIXED_STATES = ["fitted", "fitted_boundary", "rank_deficient", "unidentifiable", "nonconverged",
    "numerical_refusal"];
const MIXED_DIAGNOSTICS = ["fit_state", "reason", "converged", "singular", "boundary", "optimizer_status",
    "observations", "fixed_effects", "group_terms", "design_rank", "total_group_levels", "evaluations",
    "objective", "log_likelihood", "residual_df", "condition_number"];

function runMixed() {
    const offsets = [-2, 0.5, 1.5, -1, 2, 0];
    const xs = [], ones = [], y = [], groups = new BigInt64Array(24);
    for (let i = 0; i < 6; ++i) {
        for (let j = 0; j < 4; ++j) {
            const row = i * 4 + j;
            xs.push(1, j - 1);
            ones.push(1, 1);
            y.push(3 + 2 * (j - 1) + offsets[i] + ((i * 3 + j * 5) % 7 - 3) / 8);
            groups[row] = 9007199254740993n + BigInt(i);
        }
    }
    const plans = { ml: [xs, false], reml: [xs, true], rank_deficient: [ones, true] };
    for (const [id, [design, reml]] of Object.entries(plans)) {
        const fit = api.mixedEffects(matrix(24, 2, design), matrix(24, 1, y), { data: groups, rows: 24, cols: 1 }, { reml });
        if (fit.reason === "mixed_effects_backend_not_compiled") {
            emit("MIXED", "backend_off", [0]);
            return;
        }
        if (fit.state !== (id === "rank_deficient" ? "unavailable" : "ready")) throw new Error(`unexpected mixed-effects state for ${id}`);
        const diagnostics = { ...fit.diagnostics, fit_state: MIXED_STATES.indexOf(fit.diagnostics.fit_state) };
        // Bindings with the additive map keep +/-Inf distinct from NaN (older ones: absent).
        for (const [key, kind] of Object.entries(fit.nonfinite_diagnostics ?? {})) {
            if (diagnostics[key] !== null) throw new Error(`${key} is finite but listed as ${kind}`);
            diagnostics[key] = Number(kind);
        }
        emit("MIXED", id, [...fit.beta, ...fit.covariance.flat(), ...fit.standard_errors, ...fit.variances,
            ...MIXED_DIAGNOSTICS.map((key) => diagnostics[key])]);
    }
}

async function runModelShap() {
    const predictBatch = (rows, nRows, nFeatures) => {
        const out = new Float64Array(nRows * 2);
        for (let i = 0; i < nRows; ++i) {
            const z = rows.subarray(i * nFeatures, (i + 1) * nFeatures);
            out[i * 2] = z[0] * z[2] + 2 * z[1] + 7;
            out[i * 2 + 1] = 3 * z[2] - 2 * z[0];
        }
        return out;
    };
    for (const name of ["exact", "permutation", "kernel"]) {
        const r = await api.explainModel({
            X: matrix(2, 3, [2, 3, 4, -1, 2, -3]), background: matrix(2, 3, [0, 0, 0, 1, 1, 1]),
            grouping: { featureGroup: Int32Array.from([0, 0, 1]), nGroups: 2 }, nOutputs: 2, predictBatch,
            options: { method: `${name}_shap`, nPermutations: 4, maxBatchRows: 3, seed: 19 },
        });
        emit("MODELSHAP", name, [...r.attributions, ...r.expected, ...r.predictions, ...(r.stdError ?? [])]);
    }
}

function runTreeShap() {
    const X = matrix(4, 2, [-1, 1, 0, 2, 1, 3, NaN, NaN]);
    for (const decision of [0, 1]) {
        const r = api.treeShap({
            X,
            trees: {
                treeOffsets: [0, 3, 6], feature: [0, -1, -1, 1, -1, -1], threshold: Float64Array.from([0, 0, 0, 2, 0, 0]),
                left: [1, -1, -1, 1, -1, -1], right: [2, -1, -1, 2, -1, -1], defaultLeft: Uint8Array.from([1, 0, 0, 0, 0, 0]),
                cover: Float64Array.from([8, 2, 6, 8, 4, 4]), value: Float64Array.from([0, 0, 1, -2, 3, 4, 0, 0, -1, 2, 7, 6]),
                nOutputs: 2, decisionType: decision, baseOffset: Float64Array.from([0.25, -0.5]), treeScale: 0.5,
            },
            grouping: decision ? { featureGroup: Int32Array.from([0, 0]), nGroups: 1 } : undefined,
        });
        emit("TREESHAP", decision ? "grouped_lt" : "features_le", [...r.attributions, ...r.expected, ...r.predictions]);
    }
}

function runPreflight() {
    for (const rows of [4, 2]) {
        const p = api.preflightPca(matrix(rows, 8 / rows, [1, 2, 0, 3, 5, 6, 9, 12]), 2);
        emit("PREFLIGHT", rows === 4 ? "pca_tall" : "pca_wide", [...p.scores.data, ...p.loadings.data,
            ...p.eigenvalues, ...p.fullMoments, p.resolution, ...p.unresolved]);
    }
    emit("PREFLIGHT", "summary", api.preflightSummary(Float64Array.from([-4, NaN, 6, 9, 0]),
        Uint8Array.from([1, 0, 1, 0, 1])));
    const x = matrix(4, 5, [1, 2, 4, 6, 9, 2, 3, 5, 7, 11, 11, 12, 14, 17, 18, 12, 13, 16, 20, 21]);
    const groups = [0, 0, 1, 1];
    const valid = new Uint8Array(20).fill(1);
    valid[3 * 5 + 2] = 0;
    const rep = api.preflightRepeatability(x, groups, valid);
    emit("PREFLIGHT", "repeatability", [...rep.pooledSd, ...rep.icc, ...rep.nCompleteGroups, ...rep.bandStatus]);
    const noise = api.preflightNoiseProxy(x, 3, 1, valid);
    emit("PREFLIGHT", "noise_proxy", [...noise.bandNoise, ...noise.bandCounts, noise.pooled, noise.gain]);
    const snv = api.preflightSnv(x, groups, 2);
    emit("PREFLIGHT", "grouped_snv", [...snv.matrix.data, ...snv.errorBounds]);
    const near = api.preflightNearestNeighbors(x, x, 3, groups, groups);
    emit("PREFLIGHT", "nearest_neighbors", [...near.indices, ...near.distances]);
    for (const [kind, target] of [["continuous", [1, 4, 9, 15]], ["categorical", [0, 1, 1, 0]]]) {
        const c = api.preflightLocalContrast(Float64Array.from(target), near.indices, near.k, kind === "categorical", groups);
        emit("PREFLIGHT", `contrast_${kind}`, [c.contrast, c.fractionRowsWithNeighbors, c.observedSameClassFraction,
            c.expectedSameClassFraction]);
    }
    for (const [id, reference] of [["pairs_within", undefined], ["pairs_across", x]]) {
        const r = api.preflightPairsWithinTolerance(x, 18, 2, reference, groups, reference ? groups : undefined);
        emit("PREFLIGHT", id, [...r.pairs, ...r.distances, ...r.queryFlags, ...(reference ? r.referenceFlags : []),
            r.totalPairs, r.candidatePairs]);
    }
    const factors = [-4, -4, 2, 2, 7, 7, 7, -4];
    for (const [kind, target] of [["continuous", [1, 4, 9, 15, 20, 25, 30, 2]], ["categorical", [1, 0, 1, 1, 0, 0, 0, 1]]]) {
        const r = api.preflightFactorAssociation(factors, Float64Array.from(target), kind === "categorical", 31,
            9007199254740993n);
        emit("PREFLIGHT", `factor_${kind}`, [r.effectSize, r.statistic, r.df1, r.df2, r.nLevels, r.nTargetValues,
            r.log10DistinctPermutations, r.pValue, r.nAtLeastObserved, r.nPermutationsExecuted]);
    }
}

const runners = { ranking: runRanking, hdbscan: runHdbscan, fanova: runFanova, mixed: runMixed,
    modelshap: runModelShap, treeshap: runTreeShap, preflight: runPreflight };
if (!Object.hasOwn(runners, method)) throw new Error(`usage: replay_witness.mjs DIST/index.js {${Object.keys(runners)}} [FIXTURE]`);
if ((method === "ranking" || method === "hdbscan") !== (fixture !== undefined)) {
    throw new Error(`${method} ${fixture === undefined ? "requires" : "takes no"} fixture`);
}
console.log("N4M_DEDICATED_RUNTIME js_wasm");
// Report the WASM revision before the method runs, so a refusing route still identifies its build.
const wasm = api.getModule();
console.log(`N4M_REPLAY_LIBRARY ${wasm.UTF8ToString(wasm.ccall("n4m_get_git_revision", "number", [], []))}`);
await runners[method]();
