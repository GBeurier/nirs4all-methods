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
    const evaluation = files.x_eval ? { data: float64(files.x_eval), rows: item.eval_rows, cols: item.x_cols } : x;
    const y = files.y ? { data: float64(files.y), rows: item.rows, cols: item.y_cols } : undefined;
    const inputs = {};
    if (files.axis) inputs.axis = float64(files.axis);
    if (files.x_target) inputs.XTarget = { data: float64(files.x_target), rows: item.target_rows, cols: item.x_cols };
    const params = {};
    for (const param of item.params) params[param.name] = parameterValue(param);
    const Role = api.methodClass(item.method_id);
    const model = new Role(params);
    try {
        model.fit(x, y, inputs);
        const output = model.transform(evaluation);
        writeFileSync(item.output, Buffer.from(output.data.buffer, output.data.byteOffset, output.data.byteLength));
        return { status: "ok", rows: output.rows, cols: output.cols };
    } finally {
        model.dispose();
    }
}

const results = [];
for (const item of request.cases) {
    let outcome;
    try {
        outcome = run(item);
    } catch (error) {
        outcome = refusal(error);
    }
    results.push({ id: item.id, ...outcome });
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
