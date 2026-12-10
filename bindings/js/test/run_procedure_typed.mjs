// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Typed generic procedure results through the real WASM transport: every entry
// keeps its native order, kind, shape and bits (NativeProcedure.runTyped,
// MethodResult.entries), and the untyped run() view is unchanged.
import assert from "node:assert/strict";
import * as n4m from "../dist/index.js";

await n4m.loadModule();

const bits = (values) => Array.from(new Uint8Array(Float64Array.from(values).buffer));
const sameBits = (a, b, what) => assert.deepEqual(bits(a), bits(b), `${what}: bits differ`);

// Native order is n4m_method_result_entry order, read straight from the ABI.
function nativeEntries(procedure, X) {
    return procedure.runRaw(X, undefined, {}, (result) => {
        const m = n4m.getModule();
        const scratch = m._malloc(8);
        try {
            assert.equal(m.ccall("n4m_method_result_entry_count", "number", ["number", "number"], [result, scratch]), 0);
            return Array.from({ length: m.getValue(scratch, "i32") }, (_, i) => {
                assert.equal(m.ccall("n4m_method_result_entry", "number",
                    ["number", "number", "number", "number"], [result, i, scratch, scratch + 4]), 0);
                return [m.UTF8ToString(m.getValue(scratch, "i32")), m.getValue(scratch + 4, "i32")];
            });
        } finally {
            m._free(scratch);
        }
    });
}

const KIND = ["double_matrix", "int_vector", "int64_vector", "scalar", "string_vector"];

// Every typed entry equals the untyped view of the same run, with its kind kept.
function checkAgainstUntyped(procedure, X) {
    const typed = procedure.runTyped(X);
    const untyped = procedure.run(X);
    assert.deepEqual(typed.map((e) => [e.name, e.kind]),
        nativeEntries(procedure, X).map(([name, kind]) => [name, KIND[kind]]));
    assert.deepEqual(typed.map((e) => e.name).sort(), Object.keys(untyped).sort());
    for (const entry of typed) {
        const plain = untyped[entry.name];
        if (entry.kind === "double_matrix") {
            assert.ok(entry.value.data instanceof Float64Array);
            assert.equal(entry.value.rows, plain.rows);
            assert.equal(entry.value.cols, plain.cols);
            assert.equal(entry.value.data.length, entry.value.rows * entry.value.cols);
            sameBits(entry.value.data, plain.data, entry.name);
        } else if (entry.kind === "scalar") {
            assert.equal(typeof entry.value, "number");
            sameBits([entry.value], [plain], entry.name);
        } else if (entry.kind === "int_vector") {
            assert.ok(entry.value instanceof Int32Array);
            assert.deepEqual(Array.from(entry.value), plain);
        } else if (entry.kind === "int64_vector") {
            assert.ok(entry.value instanceof BigInt64Array);
            assert.deepEqual(Array.from(entry.value, Number), plain);
        } else {
            assert.deepEqual(entry.value, plain);
        }
    }
    return typed;
}

function spectra(rows, cols, seed) {
    const data = new Float64Array(rows * cols);
    for (let i = 0; i < rows; ++i) {
        for (let j = 0; j < cols; ++j) {
            data[i * cols + j] = Math.sin(0.13 * (i + 1) * (j + seed)) + 0.01 * ((i * 7 + j * 3) % 11);
        }
    }
    return { data, rows, cols };
}

// int64 + double matrix with non-finite values and -0.
const quantiles = new n4m.FiniteColumnQuantiles({ probabilities: [0.1, 0.5, 0.9, 0, 1, 0.5] });
const X = { data: Float64Array.from([
    3, 7, NaN, Infinity, 1, Infinity, NaN, 2,
    4, -Infinity, Infinity, NaN, -0, NaN, -Infinity, 6,
]), rows: 4, cols: 4 };
const q = checkAgainstUntyped(quantiles, X);
assert.deepEqual(q.map((e) => [e.name, e.kind]), [["finite_counts", "int64_vector"], ["quantiles", "double_matrix"]]);
assert.deepEqual(Array.from(q[0].value), [4n, 1n, 0n, 2n]);
assert.deepEqual([q[1].value.rows, q[1].value.cols], [6, 4]);
assert.ok(Object.is(q[1].value.data[12], -0), "the probability-0 quantile of column 0 keeps the sign of -0");

// Scalar entries stay distinct from a 1x1 matrix; int32 vectors stay int32.
const hotelling = checkAgainstUntyped(new n4m.HotellingT2({ n_components: 2 }), spectra(26, 7, 1));
assert.deepEqual(hotelling.map((e) => [e.name, e.kind]),
    [["n_components_used", "scalar"], ["t2", "double_matrix"], ["ucl", "scalar"]]);
assert.deepEqual([hotelling[1].value.rows, hotelling[1].value.cols], [1, 26]);
const density = checkAgainstUntyped(new n4m.LocalDensity(), spectra(40, 4, 2));
assert.ok(density.some((e) => e.kind === "int_vector" && e.value.length === 40));
assert.ok(density.some((e) => e.kind === "double_matrix" && e.value.rows === 40 && e.value.cols === 1));
checkAgainstUntyped(new n4m.SpectralNoiseProxy(), spectra(10, 60, 3));
checkAgainstUntyped(new n4m.SpectralEventsQc(), spectra(6, 145, 4));
checkAgainstUntyped(new n4m.QResiduals({ n_components: 2 }), spectra(35, 7, 5));

// Exact signed int64 beyond 2^53, read through the same ABI accessor: the
// values are written into a real result's own int64 buffer.
const extremes = [9007199254740993n, -9223372036854775808n, 9223372036854775807n, -1n];
const typed64 = quantiles.runRaw(X, undefined, {}, (result) => {
    const m = n4m.getModule();
    const key = m._malloc(32);
    const scratch = m._malloc(16);
    try {
        m.stringToUTF8("finite_counts", key, 32);
        assert.equal(m.ccall("n4m_method_result_get_int64_vector", "number",
            ["number", "number", "number", "number"], [result, key, scratch, scratch + 8]), 0);
        const base = m.getValue(scratch, "i32") >>> 0;
        extremes.forEach((v, i) => m.setValue(base + 8 * i, v, "i64"));
    } finally {
        m._free(key);
        m._free(scratch);
    }
    return new n4m.MethodResult(result).entries();  // borrowed: runRaw destroys it
});
assert.deepEqual(Array.from(typed64[0].value), extremes);
assert.equal(Number(typed64[0].value[0]), 9007199254740992, "the untyped view rounds; the typed one does not");

// String entries (an estimator fit result) through MethodResult.entries().
const aom = new (n4m.methodClass("aom_pop.aom_pls"))();
const y = new Float64Array(40).map((_, i) => Math.sin(0.37 * i));
aom.fit(spectra(40, 60, 6), y);
const fitEntries = (() => {
    const m = n4m.getModule();
    const out = m._malloc(4);
    try {
        assert.equal(m.ccall("n4m_estimator_fit_result", "number", ["number", "number"], [aom.handle(), out]), 0);
        return new n4m.MethodResult(m.getValue(out, "i32")).entries();  // owned by the estimator
    } finally {
        m._free(out);
    }
})();
const names = fitEntries.find((e) => e.name === "operator_names");
assert.equal(names.kind, "string_vector");
assert.deepEqual(names.value, aom.fitResult().operator_names);
assert.ok(names.value.includes("identity"));
aom.dispose();

const folds = Array.from({ length: 40 }, (_, i) => i % 3);
const scorer = new n4m.AomChainScores({ chain_offsets: [0, 1], op_kinds: [0], param_offsets: [0, 0],
    ridge_lambdas: [1], cv: 3, scale_x: false, scale_y: false });
const scoringInput = spectra(40, 8, 6);
const numericScores = scorer.runTyped(scoringInput, y, { foldIds: folds });
const exactScores = scorer.runTyped(scoringInput, y, { foldIds: BigInt64Array.from(folds, id => BigInt(id)) });
assert.deepEqual(exactScores, numericScores);
assert.deepEqual(Array.from(exactScores.find(entry => entry.name === "fold_ids").value), folds);

// Refusals are those of run().
const invalid = (error) => error.status === n4m.Status.ERR_INVALID_ARGUMENT;
assert.throws(() => new n4m.FiniteColumnQuantiles().runTyped(X), invalid);
assert.throws(() => new n4m.FiniteColumnQuantiles({ probabilities: [1.1] }).runTyped(X),
    /invalid value for parameter 'probabilities'/);
assert.throws(() => quantiles.runTyped({ data: new Float64Array(3), rows: 2, cols: 2 }));

const revision = n4m.gitRevision();
assert.match(revision, /^([0-9a-f]{40})?$/);
if (process.env.N4M_EXPECT_GIT_REVISION) {
    assert.equal(revision, process.env.N4M_EXPECT_GIT_REVISION, "WASM source revision");
}
console.log(`typed generic procedure results PASS (git revision ${revision || "none"})`);
