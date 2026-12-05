// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Owning wrapper around n4m_method_result_t — the universal output
// container used by every method shipped in Batches 1-12 of the C ABI.

import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import { Matrix } from "./types.js";

const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

/** Copy a string result from a borrowed handle and a UTF-8 encoded key. */
export function readResultStrings(result: number, key: number, scratch: number): string[] {
    const m = getModule();
    checkStatus(m.ccall<number>("n4m_method_result_get_string_vector_size", "number",
        ["number", "number", "number"], [result, key, scratch + 8]));
    const count = Number(m.getValue(scratch + 8, "i64"));
    const values: string[] = [];
    for (let i = 0; i < count; ++i) {
        checkStatus(m.ccall<number>("n4m_method_result_get_string_vector_entry", "number",
            ["number", "number", "i64", "number", "number"],
            [result, key, BigInt(i), scratch, scratch + 8]));
        const start = m.getValue(scratch, "i32") >>> 0;
        const bytes = Number(m.getValue(scratch + 8, "i64"));
        values.push(utf8.decode(m.HEAPU8.subarray(start, start + bytes)));
    }
    return values;
}

/** Native kind of a result entry, named after n4m_method_result_entry_kind_t. */
export type MethodResultKind =
    "double_matrix" | "int_vector" | "int64_vector" | "scalar" | "string_vector";

/** Kind names indexed by their n4m_method_result_entry_kind_t value. */
const RESULT_KINDS: readonly MethodResultKind[] =
    ["double_matrix", "int_vector", "int64_vector", "scalar", "string_vector"];

/**
 * One named result entry with its native kind. Every value is a JS-owned copy:
 * a row-major binary64 matrix with the native rows and columns (zero extents
 * included), one binary64 scalar (distinct from a 1x1 matrix), int32 values, exact
 * signed int64 values as BigInt, or UTF-8 strings.
 */
export type TypedResultEntry =
    | { readonly name: string; readonly kind: "double_matrix"; readonly value: Matrix }
    | { readonly name: string; readonly kind: "int_vector"; readonly value: Int32Array }
    | { readonly name: string; readonly kind: "int64_vector"; readonly value: BigInt64Array }
    | { readonly name: string; readonly kind: "scalar"; readonly value: number }
    | { readonly name: string; readonly kind: "string_vector"; readonly value: string[] };

function readCount(m: ReturnType<typeof getModule>, at: number, what: string): number {
    const count = BigInt(m.getValue(at, "i64"));
    if (count < 0n || count > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new RangeError(`Invalid native ${what}.`);
    }
    return Number(count);
}

/** Copy one entry of a borrowed result; `kind` is its n4m_method_result_entry_kind_t. */
export function readTypedEntry(result: number, name: string, kind: number): TypedResultEntry {
    const m = getModule();
    const kindName = RESULT_KINDS[kind];
    if (kindName === undefined) throw new RangeError(`Unknown native result kind ${kind} for '${name}'.`);
    const keyBytes = m.lengthBytesUTF8(name) + 1;
    const key = m._malloc(keyBytes);
    const scratch = m._malloc(24);
    try {
        m.stringToUTF8(name, key, keyBytes);
        if (kindName === "double_matrix") {
            checkStatus(m.ccall("n4m_method_result_get_double_matrix", "number",
                ["number", "number", "number", "number", "number"],
                [result, key, scratch, scratch + 8, scratch + 16]));
            const rows = readCount(m, scratch + 8, `row count of '${name}'`);
            const cols = readCount(m, scratch + 16, `column count of '${name}'`);
            const start = (m.getValue(scratch, "i32") >>> 0) / 8;
            if (rows * cols > m.HEAPF64.length - start) {
                throw new RangeError(`Invalid double matrix buffer for '${name}'.`);
            }
            // Same-type typed-array copy: every binary64 bit pattern is kept.
            return { name, kind: kindName, value: { data: m.HEAPF64.slice(start, start + rows * cols), rows, cols } };
        }
        if (kindName === "scalar") {
            checkStatus(m.ccall("n4m_method_result_get_scalar", "number",
                ["number", "number", "number"], [result, key, scratch]));
            return { name, kind: kindName, value: m.getValue(scratch, "double") };
        }
        if (kindName === "int_vector") {
            checkStatus(m.ccall("n4m_method_result_get_int_vector", "number",
                ["number", "number", "number", "number"], [result, key, scratch, scratch + 8]));
            const start = (m.getValue(scratch, "i32") >>> 0) / 4;
            const size = m.getValue(scratch + 8, "i32");
            if (size < 0) throw new RangeError(`Invalid native length of '${name}'.`);
            return { name, kind: kindName, value: m.HEAP32.slice(start, start + size) };
        }
        if (kindName === "int64_vector") {
            checkStatus(m.ccall("n4m_method_result_get_int64_vector", "number",
                ["number", "number", "number", "number"], [result, key, scratch, scratch + 8]));
            const start = m.getValue(scratch, "i32") >>> 0;
            const size = readCount(m, scratch + 8, `length of '${name}'`);
            if (size > Math.floor((m.HEAPU8.byteLength - start) / 8)) {
                throw new RangeError(`Invalid int64 vector buffer for '${name}'.`);
            }
            const value = new BigInt64Array(size);
            const view = new DataView(m.HEAPU8.buffer, m.HEAPU8.byteOffset + start, size * 8);
            for (let i = 0; i < size; i += 1) value[i] = view.getBigInt64(i * 8, true);
            return { name, kind: kindName, value };
        }
        return { name, kind: kindName, value: readResultStrings(result, key, scratch) };
    } finally {
        m._free(key);
        m._free(scratch);
    }
}

/**
 * Every entry of a borrowed n4m_method_result_t, in native enumeration order
 * (n4m_method_result_entry), each with its native kind. The caller keeps
 * ownership of `result`.
 */
export function readTypedEntries(result: number): TypedResultEntry[] {
    const m = getModule();
    const scratch = m._malloc(8);
    try {
        checkStatus(m.ccall("n4m_method_result_entry_count", "number", ["number", "number"],
            [result, scratch]));
        const count = m.getValue(scratch, "i32");
        const entries: TypedResultEntry[] = [];
        for (let i = 0; i < count; ++i) {
            checkStatus(m.ccall("n4m_method_result_entry", "number",
                ["number", "number", "number", "number"], [result, i, scratch, scratch + 4]));
            entries.push(readTypedEntry(result, m.UTF8ToString(m.getValue(scratch, "i32")),
                m.getValue(scratch + 4, "i32")));
        }
        return entries;
    } finally {
        m._free(scratch);
    }
}

export class MethodResult {
    private _ptr: number;

    constructor(ptr: number) {
        this._ptr = ptr;
    }

    /** Generic runner for the `(ctx, cfg, X[, Y, ...views], ...scalar-extras)
     *  -> n4m_method_result_t**` family — the bulk of the ~150 method_result
     *  producers. Matrix views are built BigInt-safe via makeMatrixView, so
     *  the deep entrypoints get correct dimensions under WASM_BIGINT=1.
     *  Returns an owning MethodResult; read outputs with matrix()/vector().
     *
     *  `extra` are the positional scalar args after the views, matching the C
     *  signature: "int" -> int32_t, "double" -> double, "int64" -> int64_t.
     *  (Methods taking raw caller buffers — e.g. weighted_pls sample_weights —
     *  need a thin per-method wrapper that mallocs the buffer; not handled
     *  here.) */
    static run(
        symbol: string,
        ctxHandle: number,
        cfgHandle: number,
        views: Matrix[],
        extra: ReadonlyArray<{ kind: "int" | "double" | "int64"; value: number }>
            = [],
    ): MethodResult {
        const m = getModule();
        const built = views.map((v) => makeMatrixView(v.data, v.rows, v.cols));
        const resPP = m._malloc(4);
        m.setValue(resPP, 0, "i32");
        try {
            const argTypes: string[] = ["number", "number"];
            const args: unknown[] = [ctxHandle, cfgHandle];
            for (const b of built) { argTypes.push("number"); args.push(b.viewPtr); }
            for (const e of extra) {
                if (e.kind === "double") { argTypes.push("number"); args.push(e.value); }
                else if (e.kind === "int64") { argTypes.push("i64"); args.push(BigInt(e.value)); }
                else { argTypes.push("number"); args.push(e.value | 0); }
            }
            argTypes.push("number"); args.push(resPP); // n4m_method_result_t** out
            const status = m.ccall(symbol, "number", argTypes, args) as number;
            checkStatus(status, ctxHandle);
            const ptr = m.getValue(resPP, "i32");
            return new MethodResult(ptr);
        } finally {
            for (const b of built) b.free();
            m._free(resPP);
        }
    }

    get handle(): number {
        return this._ptr;
    }

    /** Every entry in native order with its native kind (see TypedResultEntry). */
    entries(): TypedResultEntry[] {
        return readTypedEntries(this._ptr);
    }

    /** Read a named double matrix by name. Returns a copy in JS-owned memory. */
    matrix(name: string): Matrix {
        const m = getModule();
        const nameBytes = m.lengthBytesUTF8(name);
        const namePtr = m._malloc(nameBytes + 1);
        const dataPtrPtr = m._malloc(4);
        const rowsPtr = m._malloc(8);
        const colsPtr = m._malloc(8);
        try {
            m.stringToUTF8(name, namePtr, nameBytes + 1);
            const status = m.ccall(
                "n4m_method_result_get_double_matrix", "number",
                ["number", "number", "number", "number", "number"],
                [this._ptr, namePtr, dataPtrPtr, rowsPtr, colsPtr]) as number;
            checkStatus(status);
            const dataPtr = m.getValue(dataPtrPtr, "i32") >>> 0;
            // i64 lo/hi pair — WASM_BIGINT=1 returns BigInt; use HEAP32 instead.
            const rows = m.getValue(rowsPtr, "i64") as unknown as number;
            const cols = m.getValue(colsPtr, "i64") as unknown as number;
            const n = Number(rows) * Number(cols);
            const data = new Float64Array(n);
            if (n > 0) {
                data.set(m.HEAPF64.subarray(dataPtr / 8, dataPtr / 8 + n));
            }
            return { data, rows: Number(rows), cols: Number(cols) };
        } finally {
            m._free(namePtr);
            m._free(dataPtrPtr);
            m._free(rowsPtr);
            m._free(colsPtr);
        }
    }

    /** Read a named int32 vector. */
    vectorInt(name: string): Int32Array {
        const m = getModule();
        const nameBytes = m.lengthBytesUTF8(name);
        const namePtr = m._malloc(nameBytes + 1);
        const dataPtrPtr = m._malloc(4);
        const sizePtr = m._malloc(4);
        try {
            m.stringToUTF8(name, namePtr, nameBytes + 1);
            const status = m.ccall(
                "n4m_method_result_get_int_vector", "number",
                ["number", "number", "number", "number"],
                [this._ptr, namePtr, dataPtrPtr, sizePtr]) as number;
            checkStatus(status);
            const dataPtr = m.getValue(dataPtrPtr, "i32");
            const size = m.getValue(sizePtr, "i32");
            const out = new Int32Array(size);
            if (size > 0) {
                out.set(m.HEAP32.subarray(dataPtr / 4, dataPtr / 4 + size));
            }
            return out;
        } finally {
            m._free(namePtr);
            m._free(dataPtrPtr);
            m._free(sizePtr);
        }
    }

    /** Read a named int64 vector without narrowing its elements to JS numbers. */
    vectorInt64(name: string): BigInt64Array {
        const m = getModule();
        const nameBytes = m.lengthBytesUTF8(name);
        const namePtr = m._malloc(nameBytes + 1);
        const dataPtrPtr = m._malloc(4);
        const sizePtr = m._malloc(8);
        try {
            m.stringToUTF8(name, namePtr, nameBytes + 1);
            const status = m.ccall(
                "n4m_method_result_get_int64_vector", "number",
                ["number", "number", "number", "number"],
                [this._ptr, namePtr, dataPtrPtr, sizePtr]) as number;
            checkStatus(status);
            const dataPtr = m.getValue(dataPtrPtr, "i32") >>> 0;
            const size64 = BigInt(m.getValue(sizePtr, "i64"));
            if (size64 < 0n || size64 > BigInt(Number.MAX_SAFE_INTEGER)) {
                throw new RangeError(`Invalid int64 vector length for '${name}'.`);
            }
            const size = Number(size64);
            if (dataPtr < 0 || size > Math.floor((m.HEAPU8.byteLength - dataPtr) / 8)) {
                throw new RangeError(`Invalid int64 vector buffer for '${name}'.`);
            }
            const out = new BigInt64Array(size);
            const view = new DataView(m.HEAPU8.buffer, m.HEAPU8.byteOffset + dataPtr, size * 8);
            for (let i = 0; i < size; i += 1) out[i] = view.getBigInt64(i * 8, true);
            return out;
        } finally {
            m._free(namePtr);
            m._free(dataPtrPtr);
            m._free(sizePtr);
        }
    }

    /** Read a named UTF-8 vector as JS-owned strings. */
    vectorString(name: string): string[] {
        const m = getModule();
        const keyBytes = m.lengthBytesUTF8(name) + 1;
        const key = m._malloc(keyBytes);
        const scratch = m._malloc(16);
        try {
            m.stringToUTF8(name, key, keyBytes);
            return readResultStrings(this._ptr, key, scratch);
        } finally {
            m._free(key);
            m._free(scratch);
        }
    }

    /** Read a named scalar (returns NaN if not present). */
    scalar(name: string): number {
        const m = getModule();
        const nameBytes = m.lengthBytesUTF8(name);
        const namePtr = m._malloc(nameBytes + 1);
        const outPtr = m._malloc(8);
        try {
            m.stringToUTF8(name, namePtr, nameBytes + 1);
            const status = m.ccall(
                "n4m_method_result_get_scalar", "number",
                ["number", "number", "number"],
                [this._ptr, namePtr, outPtr]) as number;
            if (status !== 0) return NaN;
            return m.getValue(outPtr, "double");
        } finally {
            m._free(namePtr);
            m._free(outPtr);
        }
    }

    destroy(): void {
        if (this._ptr === 0) return;
        getModule().ccall(
            "n4m_method_result_destroy", null, ["number"], [this._ptr]);
        this._ptr = 0;
    }
}
