// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Fit and transform matched spectral cases through the Methods JS/WASM package.
//
// Usage: node direct_spectral.mjs DIST REQUEST.json OUT.json
//
// Nothing here is specific to a method: `methodClass(method_id)` is the package's generic role
// registry, the typed parameters and the fit inputs (y, axis, X_target) come from the request, and
// the transformed held-out matrix is written to the case's `output` file as row-major
// little-endian float64. Doubles in the request are IEEE-754 bit patterns and the matrices are
// binary files, so nothing is rounded between the harness and the host.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [distDir, requestPath, outPath] = process.argv.slice(2);
if (!outPath) {
    console.error("usage: node direct_spectral.mjs DIST REQUEST.json OUT.json");
    process.exit(2);
}
const api = await import(pathToFileURL(`${distDir}/index.js`).href);
await api.loadModule();
const request = JSON.parse(readFileSync(requestPath, "utf8"));
const sha256 = (path) => createHash("sha256").update(readFileSync(path)).digest("hex");

function float64(path) {
    const bytes = readFileSync(path);
    return new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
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
        case "double_array": return Float64Array.from(item.list, doubleFromBits);
        case "int_array": return item.integers;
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
function run(item) {
    const files = item.files;
    const x = { data: float64(files.x), rows: item.rows, cols: item.x_cols };
    const evaluation = files.x_eval ? { data: float64(files.x_eval), rows: item.eval_rows, cols: item.eval_cols ?? item.x_cols } : x;
    const y = files.y ? { data: float64(files.y), rows: item.rows, cols: item.y_cols } : undefined;
    const inputs = {};
    if (files.axis) inputs.axis = float64(files.axis);
    if (files.sample_weight) inputs.sampleWeight = float64(files.sample_weight);
    if (files.x_target) inputs.XTarget = { data: float64(files.x_target), rows: item.target_rows, cols: item.x_cols };
    if (item.fit_inputs?.blocks) inputs.blocks = item.fit_inputs.blocks;
    if (item.fit_inputs?.feature_groups) inputs.featureGroups = item.fit_inputs.feature_groups;
    if (item.fit_inputs?.fold_ids) inputs.foldIds = item.fit_inputs.fold_ids;
    if (item.fit_inputs?.draws) inputs.draws = item.fit_inputs.draws.map(record => record.values);
    for (const [name, values] of Object.entries(item.category_inputs ?? {})) {
        inputs[name] = BigInt64Array.from(values, BigInt);
    }
    const params = {};
    for (const param of item.params) params[param.name] = parameterValue(param);
    if (files.external_parameter) {
        const tail = Object.fromEntries(request.terminal.params.map(param => [param.name, parameterValue(param)]));
        const pipeline = api.RolePipeline.fromSteps([[item.method_id, params], [request.terminal.method_id, tail]]);
        try {
            pipeline.fit(x, y, { externalParameter: float64(files.external_parameter) });
            const output = pipeline.transform(evaluation, undefined, { externalParameter: float64(files.evaluate_parameter) });
            const { data } = output;
            writeFileSync(item.output, Buffer.from(data.buffer, data.byteOffset, data.byteLength));
            return { status: "ok", rows: output.rows, cols: output.cols };
        } finally {
            pipeline.dispose();
        }
    }
    const Role = api.methodClass(item.method_id);
    const model = new Role(params);
    try {
        if (item.operation === "procedure") {
            const number = value => Number.isFinite(value) ? value : String(value);
            const outputs = model.runTyped(x, y, inputs).map(({ name, kind, value }) => {
                if (kind === "scalar") return { name, kind, value: number(value) };
                const values = kind === "double_matrix"
                    ? Array.from({ length: value.rows }, (_, row) =>
                        Array.from(value.data.subarray(row * value.cols, (row + 1) * value.cols), number))
                    : kind === "int64_vector" ? Array.from(value, String) : Array.from(value);
                return { name, kind, values };
            });
            return { status: "ok", outputs };
        }
        let output;
        const result = { status: "ok" };
        if (item.operation === "affine_stack_prediction") {
            const affine = model.run(x);
            const context = api.Context.create();
            let predictor;
            try {
                predictor = api.NativeModel.fromLinearPredictor(context, affine.coefficients,
                    affine.intercept.data, item.source_training_samples);
                output = predictor.predict(evaluation);
            } finally {
                predictor?.destroy();
                context.destroy();
            }
        } else if (item.operation === "augment") {
            output = model.augment(x, inputs.axis);
        } else {
            const classifier = ["predict_labels", "decision_scores", "predict_probabilities"].includes(item.operation);
            model.fit(x, classifier ? y.data : y, inputs);
            if (item.operation === "selector_fit") {
                const encodeNumber = value => Number.isFinite(value) ? value : String(value);
                const outputs = Object.entries(model.fitResult() ?? {}).map(([name, value]) => {
                    if (typeof value === "number") return { name, kind: "scalar", value: encodeNumber(value) };
                    if (Array.isArray(value)) return { name, kind: "vector", values: value.map(encodeNumber) };
                    const values = Array.from({ length: value.rows }, (_, row) =>
                        Array.from(value.data.subarray(row * value.cols, (row + 1) * value.cols), encodeNumber));
                    return { name, kind: "double_matrix", values };
                });
                return { status: "ok", selected_indices: model.selectedIndices(), outputs };
            }
            switch (item.operation) {
                case "predict": output = model.predict(evaluation); break;
                case "predict_labels":
                    output = { data: Float64Array.from(model.predictLabels(evaluation)), rows: evaluation.rows, cols: 1 };
                    break;
                case "decision_scores": output = model.decisionFunction(evaluation); break;
                case "predict_probabilities": output = model.predictProba(evaluation); break;
                case "retention":
                    output = { data: Float64Array.from(model.getMask(evaluation, y?.data)), rows: evaluation.rows, cols: 1 };
                    break;
                default: output = model.transform(evaluation);
            }
            if (item.observe_calibration) {
                const { data } = model.transform(x);
                writeFileSync(`${item.output}.calibration`, Buffer.from(data.buffer, data.byteOffset, data.byteLength));
            }
            if (item.observe_axis) {
                const { axis, axis_unit } = model.fitResult();
                const { data } = axis;
                writeFileSync(`${item.output}.axis`, Buffer.from(data.buffer, data.byteOffset, data.byteLength));
                result.axis_unit = axis_unit;
            }
        }
        writeFileSync(item.output, Buffer.from(output.data.buffer, output.data.byteOffset, output.data.byteLength));
        return { ...result, rows: output.rows, cols: output.cols };
    } finally {
        model.dispose?.();
    }
}

const results = [];
for (const item of request.cases) {
    const started = performance.now();
    let outcome;
    try {
        outcome = run(item);
    } catch (error) {
        outcome = refusal(error);
    }
    results.push({ id: item.id, elapsed_ms: performance.now() - started, ...outcome });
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
