// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Run planned splitter cases through the Methods JS/WASM package.
//
// Usage: node splitter_hosts.mjs DIST REQUEST.json OUT.json
//
// Two package routes run on the same inputs. `js-wasm-split-native` is the typed
// `splitNative` marshalling path (n4m_wasm_splitter_indices). `js-wasm-role` is the generated
// splitter role class, which runs the generic n4m_procedure_run ABI inside the same WASM image.
// Inputs are row-major little-endian float64 files and int64 group files; doubles in the
// request are IEEE-754 bit patterns, so nothing is rounded between the harness and the host.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [distDir, requestPath, outPath] = process.argv.slice(2);
if (!outPath) {
    console.error("usage: node splitter_hosts.mjs DIST REQUEST.json OUT.json");
    process.exit(2);
}
const api = await import(pathToFileURL(`${distDir}/index.js`).href);
await api.loadModule();
const request = JSON.parse(readFileSync(requestPath, "utf8"));
const sha256 = (path) => createHash("sha256").update(readFileSync(path)).digest("hex");

const NATIVE_KIND = {
    "splitters.kennard_stone": "KennardStone",
    "splitters.spxy": "SPXY",
    "splitters.spxy_fold": "SPXYFold",
    "splitters.spxy_g_fold": "SPXYGroupFold",
    "splitters.kmeans": "KMeans",
    "splitters.kbins_stratified": "KBinsStratified",
    "splitters.binned_strat_group_kfold": "BinnedStratGroupFold",
    "splitters.systematic_circular": "SystematicCircular",
    "splitters.split_splitter": "DataTwinning",
};
const ROLE_CLASS = {
    "splitters.kennard_stone": "KennardStone",
    "splitters.spxy": "SPXY",
    "splitters.spxy_fold": "SPXYFold",
    "splitters.spxy_g_fold": "SPXYGroupFold",
    "splitters.kmeans": "KMeans",
    "splitters.kbins_stratified": "KBinsStratified",
    "splitters.binned_strat_group_kfold": "BinnedStratifiedGroupKFold",
    "splitters.systematic_circular": "SystematicCircular",
    "splitters.split_splitter": "SPlitSplitter",
};
// splitNative takes X for these kinds, Y for the others, as in bindings/js/src/nativeSplitter.ts.
const NATIVE_TAKES_X = new Set(["KennardStone", "SPXY", "SPXYFold", "SPXYGroupFold", "KMeans", "DataTwinning"]);
const NATIVE_TAKES_Y = new Set(["SPXY", "SPXYFold", "SPXYGroupFold", "KBinsStratified",
                                "BinnedStratGroupFold", "SystematicCircular"]);
const NATIVE_FOLDED = new Set(["SPXYFold", "SPXYGroupFold", "BinnedStratGroupFold"]);
const ENUM_CODES = {
    y_metric: { x_only: 0, euclidean: 1, hamming: 2 },
    strategy: { uniform: 0, quantile: 1 },
    aggregation: { mean: 0, median: 1 },
};
const NATIVE_OPTION = {
    test_size: "testSize", n_splits: "nSplits", y_metric: "yMetric", aggregation: "aggregation",
    n_bins: "nBins", strategy: "strategy", shuffle: "shuffle", max_iter: "maxIter", seed: "seed",
};

function float64(path) {
    const bytes = readFileSync(path);
    return new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}
function int64(path) {
    const bytes = readFileSync(path);
    return new BigInt64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}
function doubleFromBits(bits) {
    const view = new DataView(new ArrayBuffer(8));
    view.setBigUint64(0, BigInt(`0x${bits}`));
    return view.getFloat64(0);
}
function parameterValue(item) {
    switch (item.type) {
        case "int": return Number.isSafeInteger(item.int) ? item.int : BigInt(item.int);
        case "double": return doubleFromBits(item.bits);
        case "bool": return item.bool;
        case "enum": return item.text;
        default: throw new Error(`unsupported parameter type ${item.type}`);
    }
}
function refusal(error, kind) {
    return {
        status: "refused",
        reason: String(error?.message ?? error),
        error_kind: kind ?? error?.constructor?.name ?? "Error",
        native_status: error?.status ?? error?.code ?? null,
    };
}
function nativeRoute(item, x, y, groups) {
    const kind = NATIVE_KIND[item.method_id];
    const options = {};
    for (const param of item.params) {
        if (!(param.name in NATIVE_OPTION)) {
            return refusal(new Error(`splitNative has no option for parameter ${param.name}`), "UnsupportedParameter");
        }
        const value = parameterValue(param);
        options[NATIVE_OPTION[param.name]] = ENUM_CODES[param.name] ? ENUM_CODES[param.name][value] : value;
    }
    const folded = NATIVE_FOLDED.has(kind);
    if (groups !== null && (kind === "SPXYGroupFold" || kind === "BinnedStratGroupFold")) options.groups = Array.from(groups);
    const matrixX = NATIVE_TAKES_X.has(kind) ? x : null;
    // Cohort cases supply what the kind takes. A probe supplies its inputs unmasked, so that an
    // input the kind does not use is judged by the package's own validation.
    const matrixY = item.probe || NATIVE_TAKES_Y.has(kind) ? y : null;
    if (NATIVE_TAKES_Y.has(kind) && y === null) {
        return refusal(new Error(`${kind} needs a Y matrix`), "MissingInput");
    }
    const count = folded ? options.nSplits ?? 3 : 1;
    const folds = [];
    const started = performance.now();
    try {
        for (let index = 0; index < count; ++index) {
            const split = api.splitNative(kind, matrixX, matrixY, folded ? { ...options, foldIndex: index } : options);
            folds.push({ train: Array.from(split.trainIndices), test: Array.from(split.testIndices) });
        }
    } catch (error) {
        return refusal(error);
    }
    return { status: "ok", elapsed_ms: performance.now() - started, folds };
}
function roleRoute(item, x, y, groups) {
    const Role = api[ROLE_CLASS[item.method_id]];
    if (!Role) return refusal(new Error(`package exports no ${ROLE_CLASS[item.method_id]} role`), "MissingRole");
    if (y !== null && y.cols !== 1) {
        return refusal(new Error(
            "NativeProcedure.split(X, y, groups) types y as one vector (Float64Array | ArrayLike<number>); " +
            `a ${y.cols}-column Y matrix has no typed entry in the role class`), "UnsupportedInput");
    }
    const params = {};
    for (const param of item.params) params[param.name] = parameterValue(param);
    const started = performance.now();
    try {
        const folds = new Role(params).split(x, y === null ? undefined : y.data,
            groups === null ? undefined : Array.from(groups, Number));
        return { status: "ok", elapsed_ms: performance.now() - started,
                 folds: folds.map((fold) => ({ train: Array.from(fold.train), test: Array.from(fold.test) })) };
    } catch (error) {
        return refusal(error);
    }
}

const results = [];
for (const item of request.cases) {
    const x = { data: float64(item.files.x), rows: item.rows, cols: item.x_cols };
    const y = item.files.y ? { data: float64(item.files.y), rows: item.rows, cols: item.y_cols } : null;
    const groups = item.files.groups ? int64(item.files.groups) : null;
    for (const [route, run] of [["js-wasm-split-native", nativeRoute], ["js-wasm-role", roleRoute]]) {
        let outcome;
        try {
            outcome = run(item, x, y, groups);
        } catch (error) {
            outcome = refusal(error, "Harness");
        }
        results.push({ id: item.id, route, ...outcome });
    }
}
const runtime = {
    node: process.version,
    node_executable: process.execPath,
    package_version: api.version(),
    abi_version: api.abiVersion(),
    wasm_sha256: sha256(`${distDir}/n4m.wasm`),
    wasm_loader_sha256: sha256(`${distDir}/n4m.js`),
    package_index_sha256: sha256(`${distDir}/index.js`),
    package_dist: distDir,
};
writeFileSync(outPath, JSON.stringify({ runtime, cases: results }));
