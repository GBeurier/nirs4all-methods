// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// Generic native estimator roles (ABI 2.13; model-intrinsic structure ABI 2.24).
//
// The helpers exported below (contexts, allocations, typed parameters, fit
// inputs) are shared with rolePipeline.ts; the package index does not
// re-export them.
//
// Every class in estimatorRolesGenerated.ts extends NativeEstimator and
// implements exactly the role interfaces its native method declares
// (Regressor, Transformer, ...). Parameters, defaults, required inputs,
// fitting and the portable N4ME state are native; this file marshals only.

import { readTypedEntries, readTypedEntry, type TypedResultEntry } from "./methodResult.js";
import { explainFitted, type AttributionResult, type FeatureGrouping } from "./explain.js";
import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import type { Matrix } from "./types.js";

/** Regressor role: Data[n, p] + Target[n, q] -> Prediction[n, q]. */
export interface Regressor {
    predict(X: Matrix): Matrix;
}

/**
 * Classifier role: Data[n, p] + Labels[n] -> class ids and scores. The core
 * works on integer class ids; callers map their own label names.
 */
export interface Classifier {
    /** Class id of each row. */
    predictLabels(X: Matrix): number[];
    /** Method-defined class scores, one column per class in classes() order. */
    decisionFunction(X: Matrix): Matrix;
    /** Fitted class ids, ascending. */
    classes(): number[];
}

/** Classifier that defines class probabilities. */
export interface ProbabilisticClassifier extends Classifier {
    /** Class probabilities, one column per class in classes() order. */
    predictProba(X: Matrix): Matrix;
}

/**
 * Sample-filter role: Data[n, p] (+ Target) -> keep mask[n], train only.
 * Filters on the target read `y` at fit and in getMask; the others ignore it.
 */
export interface SampleFilter {
    /** Keep mask of the rows of X (true keeps the row). */
    getMask(X: Matrix, y?: Matrix | Float64Array | ArrayLike<number>): boolean[];
}

/** Transformer role: Data[n, p] (+ Target) -> Data[n, k]. */
export interface Transformer {
    transform(X: Matrix): Matrix;
}

/** Transformer whose `inverseTransform` returns the input of `transform` (column scalers). */
export interface InvertibleTransformer extends Transformer {
    inverseTransform(X: Matrix): Matrix;
}

/** Selector role: Data[n, p] (+ Target) -> the k selected input columns. */
export interface Selector {
    /** Selected columns in ascending input order. */
    transform(X: Matrix): Matrix;
    /** Selected input columns (0-based) in native selection order. */
    selectedIndices(): number[];
}

/** Native parameter types, as published by the manifest. */
export type ParamType = "int" | "double" | "bool" | "enum" | "string" | "int_array" | "double_array";
export type ParamValue = number | boolean | string | number[];
type CategoryCodes = number[] | BigInt64Array;

/** Optional fit inputs; the native core refuses those a method does not use. */
export interface FitInputs {
    /**
     * Integer category codes, one per row of X: the first categorical operand of
     * a procedure that declares `labels` (a term, a factor, a partition).
     * Use BigInt64Array for codes outside the safe integer range. A
     * classifier's class ids are the `y` of its fit, not this input.
     */
    labels?: CategoryCodes;
    sampleWeight?: Float64Array | number[];
    /** One category code per row. Use BigInt64Array for the full signed int64 range. */
    groups?: CategoryCodes;
    featureGroups?: number[];
    blocks?: number[];
    axis?: Float64Array | number[];
    XTarget?: Matrix;
    /** One signed fold identifier per row. Use BigInt64Array for exact int64 transport. */
    foldIds?: number[] | BigInt64Array;
    /** ABI 2.28: the measured external parameter of each row (EPO's d), finite. */
    externalParameter?: Float64Array | number[];
    /**
     * ABI 2.29: recorded random draws of a stochastic method, one record per
     * random call in call order, replayed instead of its seeded stream. The
     * native core checks each record against its call.
     */
    draws?: Array<Float64Array | number[]>;
    factors?: Record<string, string[]>;
    covariates?: Record<string, Matrix | number[] | Float64Array>;
    tables?: Record<string, [string[], Matrix, string[]?]>;
    kernels?: Record<string, [string[], Matrix, string[]?]>;
    /** Inverse of a kernel by its entries: ids, then rows (row, column, value), from zero. */
    precisions?: Record<string, [string[], Matrix]>;
    classify?: string;
    formula?: string;
    levels?: Record<string, string[]>;
}

const FIT_KEYS = [
    "labels", "sampleWeight", "groups", "featureGroups", "blocks", "axis", "XTarget",
    "foldIds", "externalParameter", "draws", "factors", "covariates", "tables", "kernels", "precisions", "classify", "formula", "levels",
] satisfies (keyof FitInputs)[];

export function checkKeys(values: object, known: readonly string[], kind: string): void {
    for (const key of Object.keys(values)) {
        if (!known.includes(key)) {
            throw new TypeError(`unknown ${kind} '${key}'; known keys: ${known.join(", ") || "none"}`);
        }
    }
}

// n4m_fit_inputs_v1_t on wasm32 (pointers 4 bytes, int64 8-aligned); checked
// against offsetof() of the C header when the layout was written.
const FIT_INPUTS_SIZE = 184;

// n4m_named_input_v1_t has two 8-aligned counts on wasm32.
function namedViews(raw: number, inputs: FitInputs, hold: (a: Alloc) => number): void {
    const m = getModule();
    const factors = { ...inputs.factors, ...inputs.levels };
    if (inputs.classify !== undefined) factors[".classify"] = [inputs.classify];
    if (inputs.formula !== undefined) factors[".formula"] = [inputs.formula];
    const groups = [factors, inputs.covariates, inputs.tables, inputs.kernels, inputs.precisions];
    const n = groups.reduce((s, group) => s + Object.keys(group ?? {}).length, 0);
    if (!n) return;
    const space = (size: number) => {
        const ptr = m._malloc(size);
        if (!ptr) throw new Error("named input allocation failed");
        return hold({ptr, free: () => m._free(ptr)});
    };
    const i64 = (ptr: number, v: number) => m.setValue(ptr, BigInt(v) as unknown as number, "i64");
    let at = space(48 * n);
    m.setValue(raw + 168, at, "i32");
    i64(raw + 176, n);
    const ids = (ptr: number, values: string[]) => {
        const start = values.length ? space(values.length * 4) : 0;
        values.forEach((v, j) => {
            if (typeof v !== "string" || v.includes("\0")) throw new TypeError("expected string ids");
            m.setValue(start + j * 4, hold(cString(v)), "i32");
        });
        m.setValue(ptr, start, "i32");
        i64(ptr + 8, values.length);
    };
    function add(kind: number, name: string, matrix: Matrix, rows: string[] = [], cols: string[] = []) {
        checkMatrix(name, matrix);
        const view = makeMatrixView(matrix.data, matrix.rows, matrix.cols, kind === 1 ? 4 : 1);
        m.setValue(at, 48, "i32");
        m.setValue(at + 4, kind, "i32");
        m.setValue(at + 8, hold(cString(name)), "i32");
        m.setValue(at + 12, hold({ptr:view.viewPtr, free:view.free}), "i32");
        ids(at + 16, rows);
        ids(at + 32, cols);
        at += 48;
    }
    for (const [name, labels] of Object.entries(factors)) {
        const levels = [...new Set(labels)].sort((a,b) => {
            const x = Array.from(a), y = Array.from(b);
            for (let j = 0; j < Math.min(x.length,y.length); j++) {
                const d = x[j]!.codePointAt(0)! - y[j]!.codePointAt(0)!;
                if (d) return d;
            }
            return x.length - y.length;
        });
        const codes = new Map(levels.map((v,j) => [v, BigInt(j)]));
        const values = BigInt64Array.from(labels.map(v => codes.get(v)!));
        add(1, name, {rows:labels.length, cols:1, data:new Float64Array(values.buffer)}, levels);
    }
    for (const [name, v] of Object.entries(inputs.covariates ?? {})) {
        add(2, name, "rows" in v ? v : {rows:v.length, cols:1, data:Float64Array.from(v)});
    }
    for (const [name, [r,v,c]] of Object.entries(inputs.tables ?? {})) add(3,name,v,r,c);
    for (const [name, [r,v,c]] of Object.entries(inputs.kernels ?? {})) add(4,name,v,r,c);
    for (const [name, [r,v]] of Object.entries(inputs.precisions ?? {})) add(5,name,v,r);
}
const OFF = {
    X: 4, Y: 8, labels: 12, nLabels: 16, sampleWeight: 24, nSampleWeight: 32, groups: 40, nGroups: 48,
    featureGroups: 56, nFeatureGroups: 64, blocks: 72, nBlocks: 80, axis: 88,
    nAxis: 96, XTarget: 104, foldIds: 108, nFoldIds: 112, externalParameter: 120, nExternalParameter: 128,
    draws: 136, nDraws: 144, drawLengths: 152, nDrawCalls: 160,
} as const;

/** Runs `fn` with a fresh native context, destroyed afterwards. */
export function withContext<T>(fn: (ctx: number) => T): T {
    const m = getModule();
    const out = m._malloc(4);
    try {
        m.setValue(out, 0, "i32");
        checkStatus(m.ccall("n4m_context_create", "number", ["number"], [out]) as number);
        const ctx = m.getValue(out, "i32");
        try {
            return fn(ctx);
        } finally {
            m.ccall("n4m_context_destroy", null, ["number"], [ctx]);
        }
    } finally {
        m._free(out);
    }
}

export function readI64(ptr: number): number {
    const m = getModule();
    return Number(m.getValue(ptr, "i64") as unknown as bigint);
}

export type Alloc = { ptr: number; free: () => void };

function allocF64(values: Float64Array | number[]): Alloc {
    const m = getModule();
    const ptr = m._malloc(Math.max(1, values.length) * 8);
    m.HEAPF64.set(values instanceof Float64Array ? values : Float64Array.from(values), ptr / 8);
    return { ptr, free: () => m._free(ptr) };
}

function allocI64(values: CategoryCodes): Alloc {
    const m = getModule();
    const ptr = m._malloc(Math.max(1, values.length) * 8);
    values.forEach((v, i) => m.setValue(ptr + 8 * i, BigInt(v) as unknown as number, "i64"));
    return { ptr, free: () => m._free(ptr) };
}

const registry = new Map<string, new () => NativeMethod>();

/** What the native parameters of a method are made from. */
export type MethodParams = Pick<NativeMethod, "methodId" | "paramTypes" | "params">;

export function cString(s: string): Alloc {
    const m = getModule();
    const n = m.lengthBytesUTF8(s) + 1;
    const ptr = m._malloc(n);
    m.stringToUTF8(s, ptr, n);
    return { ptr, free: () => m._free(ptr) };
}

/** SNV host types must survive marshalling without coercion or i32 overflow. */
function validateSnvParams(method: MethodParams): void {
    if (method.methodId !== "preprocessing.scatter.snv") return;
    for (const name of ["with_mean", "with_std"]) {
        const value = method.params[name];
        if (value !== undefined && typeof value !== "boolean") {
            throw new TypeError(`SNV ${name} must be a boolean`);
        }
    }
    const ddof = method.params.ddof;
    if (ddof !== undefined && (typeof ddof !== "number" ||
        !Number.isSafeInteger(ddof) || ddof < 0 || ddof > 2147483647)) {
        throw new TypeError("SNV ddof must be an integer number in [0, INT32_MAX]");
    }
}

/** Validated native parameters of a method; the caller destroys them. */
export function nativeParams(ctx: number, method: MethodParams): number {
    checkKeys(method.params, Object.keys(method.paramTypes), "parameter");
    validateSnvParams(method);
    const m = getModule();
    const indexPtr = m._malloc(4);
    const out = m._malloc(4);
    const allocs: Alloc[] = [];
    const id = cString(method.methodId);
    allocs.push(id);
    try {
        checkStatus(m.ccall("n4m_method_find", "number", ["number", "number"], [id.ptr, indexPtr]) as number);
        m.setValue(out, 0, "i32");
        checkStatus(m.ccall("n4m_params_create", "number", ["number", "number", "number"],
            [ctx, m.getValue(indexPtr, "i32"), out]) as number, ctx);
        const params = m.getValue(out, "i32");
        try {
            for (const [name, value] of Object.entries(method.params)) {
                if (value === undefined) continue;
                const type = method.paramTypes[name];
                const key = cString(name);
                allocs.push(key);
                let status: number;
                if (type === "int") {
                    status = m.ccall("n4m_params_set_int", "number", ["number", "number", "i64"], [params, key.ptr, BigInt(value as number)]) as number;
                } else if (type === "double") {
                    status = m.ccall("n4m_params_set_double", "number", ["number", "number", "number"], [params, key.ptr, value]) as number;
                } else if (type === "bool") {
                    status = m.ccall("n4m_params_set_bool", "number", ["number", "number", "number"], [params, key.ptr, value ? 1 : 0]) as number;
                } else if (type === "enum" || type === "string") {
                    const choice = cString(String(value));
                    allocs.push(choice);
                    status = m.ccall("n4m_params_set_" + type, "number", ["number", "number", "number"], [params, key.ptr, choice.ptr]) as number;
                } else if (type === "int_array") {
                    const arr = allocI64(value as number[]);
                    allocs.push(arr);
                    status = m.ccall("n4m_params_set_int_array", "number", ["number", "number", "number", "i64"], [params, key.ptr, arr.ptr, BigInt((value as number[]).length)]) as number;
                } else {
                    const arr = allocF64(value as number[]);
                    allocs.push(arr);
                    status = m.ccall("n4m_params_set_double_array", "number", ["number", "number", "number", "i64"], [params, key.ptr, arr.ptr, BigInt((value as number[]).length)]) as number;
                }
                if (status !== 0) throw new Error(`${method.methodId}: invalid value for parameter '${name}'`);
            }
            checkStatus(m.ccall("n4m_params_validate", "number", ["number", "number"], [ctx, params]) as number, ctx);
            return params;
        } catch (error) {
            m.ccall("n4m_params_destroy", null, ["number"], [params]);
            throw error;
        }
    } finally {
        allocs.forEach((a) => a.free());
        m._free(indexPtr);
        m._free(out);
    }
}

function checkMatrix(name: string, M: Matrix): void {
    if (!Number.isInteger(M.rows) || !Number.isInteger(M.cols) || M.rows < 1 || M.cols < 1 ||
        M.data.length !== M.rows * M.cols) {
        throw new Error(`${name} must be a non-empty rows x cols matrix with rows*cols values; ` +
            `got ${M.rows} x ${M.cols} with ${M.data.length} values`);
    }
}

function checkLength(name: string, values: ArrayLike<unknown>, length: number, what: string): void {
    if (values.length !== length) {
        throw new Error(`${name} must have length ${length} (${what}); got ${values.length}`);
    }
}

function checkIntegers(name: string, values: ArrayLike<number> | BigInt64Array): void {
    if (values instanceof BigInt64Array) return;
    for (let i = 0; i < values.length; ++i) {
        if (!Number.isSafeInteger(values[i])) throw new Error(`${name} must contain integers in the safe numeric range`);
    }
}

/** The target as a matrix with one row per row of X (a vector is one column). */
function targetMatrix(y: Matrix | Float64Array | ArrayLike<number>, rows: number): Matrix {
    if ("data" in y && "rows" in y) {
        const ym = y as Matrix;
        checkMatrix("y", ym);
        if (ym.rows !== rows) {
            throw new Error(`y must have ${rows} rows (one per row of X); got ${ym.rows} x ${ym.cols}`);
        }
        return ym;
    }
    const values = y as ArrayLike<number>;
    checkLength("y", values, rows, "one per row of X");
    return { data: Float64Array.from(values), rows, cols: 1 };
}

/**
 * Runs `fn` over an n4m_fit_inputs_v1_t built from the given data. Per-row
 * inputs (y, labels, sampleWeight, groups, foldIds, externalParameter) must have one entry per
 * row of X and per-column inputs (featureGroups, axis) one per column; the
 * lengths are checked here with the argument named, and again natively.
 */
export function withFitInputs<T>(input: Matrix | null, y: Matrix | Float64Array | ArrayLike<number> | undefined,
                          labels: boolean, inputs: FitInputs,
                          fn: (struct: number, hold: (a: Alloc) => number) => T): T {
    const m = getModule();
    const allocs: Alloc[] = [];
    const hold = (a: Alloc) => (allocs.push(a), a.ptr);
    checkKeys(inputs, FIT_KEYS, "fit input");
    const struct = m._malloc(FIT_INPUTS_SIZE);
    try {
        m.HEAPU8.fill(0, struct, struct + FIT_INPUTS_SIZE);
        m.setValue(struct, FIT_INPUTS_SIZE, "i32");
        const X = input ?? { rows: y ? ("rows" in y ? y.rows : y.length) : 0, cols: 0 };
        if (input) checkMatrix("X", input);
        namedViews(struct, inputs, hold);
        const rows = "one per row of X";
        const cols = "one per column of X";
        if (inputs.labels) {
            if (labels && y !== undefined) {
                throw new Error("labels are given twice: as the y of a labelled role and as inputs.labels");
            }
            checkLength("labels", inputs.labels, X.rows, rows);
            checkIntegers("labels", inputs.labels);
        }
        if (inputs.sampleWeight) checkLength("sampleWeight", inputs.sampleWeight, X.rows, rows);
        if (inputs.externalParameter) checkLength("externalParameter", inputs.externalParameter, X.rows, rows);
        for (const [name, values] of [["groups", inputs.groups], ["foldIds", inputs.foldIds]] as const) {
            if (values) {
                checkLength(name, values, X.rows, rows);
                checkIntegers(name, values);
            }
        }
        if (inputs.featureGroups) {
            checkLength("featureGroups", inputs.featureGroups, X.cols, cols);
            checkIntegers("featureGroups", inputs.featureGroups);
        }
        if (inputs.blocks) checkIntegers("blocks", inputs.blocks);
        if (inputs.axis) checkLength("axis", inputs.axis, X.cols, cols);
        if (inputs.XTarget) checkMatrix("XTarget", inputs.XTarget);
        if (input) {
            const xv = makeMatrixView(input.data, input.rows, input.cols);
            allocs.push({ ptr: xv.viewPtr, free: xv.free });
            m.setValue(struct + OFF.X, xv.viewPtr, "i32");
        }
        const setArray = (ptrOff: number, lenOff: number, a: Alloc, n: number) => {
            m.setValue(struct + ptrOff, hold(a), "i32");
            m.setValue(struct + lenOff, BigInt(n) as unknown as number, "i64");
        };
        if (y !== undefined && labels) {
            const ids = Array.from(y as ArrayLike<number>);
            checkLength("labels", ids, X.rows, rows);
            checkIntegers("labels", ids);
            setArray(OFF.labels, OFF.nLabels, allocI64(ids), ids.length);
        } else if (y !== undefined) {
            const ym = targetMatrix(y, X.rows);
            const yv = makeMatrixView(ym.data, ym.rows, ym.cols);
            allocs.push({ ptr: yv.viewPtr, free: yv.free });
            m.setValue(struct + OFF.Y, yv.viewPtr, "i32");
        }
        if (inputs.labels) setArray(OFF.labels, OFF.nLabels, allocI64(inputs.labels), inputs.labels.length);
        if (inputs.sampleWeight) setArray(OFF.sampleWeight, OFF.nSampleWeight, allocF64(inputs.sampleWeight), inputs.sampleWeight.length);
        if (inputs.groups) setArray(OFF.groups, OFF.nGroups, allocI64(inputs.groups), inputs.groups.length);
        if (inputs.featureGroups) setArray(OFF.featureGroups, OFF.nFeatureGroups, allocI64(inputs.featureGroups), inputs.featureGroups.length);
        if (inputs.blocks) setArray(OFF.blocks, OFF.nBlocks, allocI64(inputs.blocks), inputs.blocks.length);
        if (inputs.axis) setArray(OFF.axis, OFF.nAxis, allocF64(inputs.axis), inputs.axis.length);
        if (inputs.foldIds) setArray(OFF.foldIds, OFF.nFoldIds, allocI64(inputs.foldIds), inputs.foldIds.length);
        if (inputs.externalParameter) {
            setArray(OFF.externalParameter, OFF.nExternalParameter, allocF64(inputs.externalParameter),
                inputs.externalParameter.length);
        }
        if (inputs.draws) {
            const lengths = inputs.draws.map((r) => r.length);
            const values = new Float64Array(lengths.reduce((a, b) => a + b, 0));
            let at = 0;
            for (const r of inputs.draws) {
                values.set(r, at);
                at += r.length;
            }
            setArray(OFF.draws, OFF.nDraws, allocF64(values), values.length);
            setArray(OFF.drawLengths, OFF.nDrawCalls, allocI64(lengths), lengths.length);
        }
        if (inputs.XTarget) {
            const tv = makeMatrixView(inputs.XTarget.data, inputs.XTarget.rows, inputs.XTarget.cols);
            allocs.push({ ptr: tv.viewPtr, free: tv.free });
            m.setValue(struct + OFF.XTarget, tv.viewPtr, "i32");
        }
        return fn(struct, hold);
    } finally {
        allocs.forEach((a) => a.free());
        m._free(struct);
    }
}

/** Number of columns that a step gives; "at_most" when the data decide. */
export type OutputColumns = { form: "unknown" } | { form: "exact" | "at_most"; columns: number };

/** Parameters of one catalog method (estimator or procedure). */
export abstract class NativeMethod {
    /** Catalog method id, for example "models.pls.pls_regression". */
    abstract readonly methodId: string;
    /** Parameter name -> native type. */
    abstract readonly paramTypes: Readonly<Record<string, ParamType>>;
    /** Explicit parameter values (unset ones take the native default). */
    params: Record<string, ParamValue | undefined> = {};

    /**
     * Columns of X after a step with these parameters, for an X of `nColumns`
     * columns, before any fit. Throws what a fit on that number of columns
     * would also throw, for example too many PLS components.
     */
    outputColumns(nColumns: number): OutputColumns {
        const m = getModule(), out = allocI64([0, 0]);
        try {
            return withContext((ctx) => {
                const params = nativeParams(ctx, this);
                try {
                    checkStatus(m.ccall("n4m_params_output_columns", "number",
                        ["number", "number", "i64", "number", "number"],
                        [ctx, params, BigInt(nColumns), out.ptr, out.ptr + 8]) as number, ctx);
                } finally {
                    m.ccall("n4m_params_destroy", null, ["number"], [params]);
                }
                const form = m.getValue(out.ptr, "i32");
                if (form === 0) return { form: "unknown" };
                return { form: form === 1 ? "exact" : "at_most", columns: readI64(out.ptr + 8) };
            });
        } finally {
            out.free();
        }
    }

    /** Registers a generated class so fromN4me() and methodClass() find it. */
    static register(methodId: string, cls: new () => NativeMethod): void {
        registry.set(methodId, cls);
    }
}

/**
 * The native manifest: every method's roles, node kinds, fit inputs, conditional
 * input requirements (`required_when`, ABI 2.29) and typed parameters.
 */
export function manifest(): { abi: string; methods: Array<Record<string, unknown>> } {
    const m = getModule();
    const sizePtr = m._malloc(4);
    try {
        checkStatus(m.ccall("n4m_method_manifest_json", "number", ["number", "number", "number"],
            [0, 0, sizePtr]) as number);
        const size = m.getValue(sizePtr, "i32");
        const buf = m._malloc(Math.max(1, size));
        try {
            checkStatus(m.ccall("n4m_method_manifest_json", "number", ["number", "number", "number"],
                [buf, size, sizePtr]) as number);
            return JSON.parse(new TextDecoder().decode(m.HEAPU8.subarray(buf, buf + size)));
        } finally {
            m._free(buf);
        }
    } finally {
        m._free(sizePtr);
    }
}

let manifestMethods: Array<Record<string, unknown>> | undefined;  // read once: every import needs it

/** The generated class of a catalog method id. */
export function methodClass(methodId: string): new () => NativeMethod {
    const cls = registry.get(methodId);
    if (cls === undefined) throw new Error(`no n4m role class for '${methodId}'`);
    return cls;
}

/** Base of every generated estimator: parameters, fit and N4ME state. */
export abstract class NativeEstimator extends NativeMethod {
    /** True when the fit target is class labels (classifiers). */
    protected readonly labelTarget: boolean = false;
    private ptr = 0;

    get fitted(): boolean {
        return this.ptr !== 0;
    }

    /**
     * Fit on row-major X and the target: responses for a regressor (a vector
     * or a row-major matrix, one row per row of X), integer class ids for a
     * classifier (one per row). Returns this. The fitted state is replaced
     * only when the fit succeeds: a failed refit leaves the previous one.
     */
    fit(X: Matrix | null, y?: Matrix | Float64Array | ArrayLike<number>, inputs: FitInputs = {}): this {
        const m = getModule();
        const est = withFitInputs(X, y, this.labelTarget, inputs, (struct, hold) => withContext((ctx) => {
            const params = nativeParams(ctx, this);
            const out = m._malloc(4);
            try {
                m.setValue(out, 0, "i32");
                const idPtr = hold(cString(this.methodId));
                checkStatus(m.ccall("n4m_estimator_create", "number",
                    ["number", "number", "number", "number"], [ctx, idPtr, params, out]) as number, ctx);
                const handle = m.getValue(out, "i32");
                const status = m.ccall("n4m_estimator_fit", "number",
                    ["number", "number", "number"], [ctx, handle, struct]) as number;
                if (status !== 0) {
                    m.ccall("n4m_estimator_destroy", null, ["number"], [handle]);
                    checkStatus(status, ctx);
                }
                return handle;
            } finally {
                m._free(out);
                m.ccall("n4m_params_destroy", null, ["number"], [params]);
            }
        }));
        this.dispose();
        this.ptr = est;
        return this;
    }

    query(operation: string, inputs: FitInputs & {X?: Matrix} = {}): Record<string, ProcedureOutput> {
        const {X, ...aux} = inputs;
        const m = getModule();
        return withFitInputs(X ?? null, undefined, false, aux, (raw, hold) => withContext(ctx => {
            const out = hold(allocI64([0]));
            checkStatus(m.ccall("n4m_estimator_query", "number", Array(5).fill("number"),
                [ctx, this.handle(), hold(cString(operation)), raw, out]) as number, ctx);
            const result = m.getValue(out, "i32");
            try { return untypedOutputs(result); }
            finally { m.ccall("n4m_method_result_destroy", null, ["number"], [result]); }
        }));
    }

    /** The value in use of every parameter: of the fitted state, also after fromN4me, else of `params`. */
    getParams(): Record<string, ParamValue> {
        const m = getModule(), cell = allocI64([0]);
        manifestMethods ??= manifest().methods;
        const specs = manifestMethods.find((item) => item.method_id === this.methodId)!.params as
            Array<{ name: string; type: ParamType; choices: string[] }>;
        return withContext((ctx) => {
            if (this.fitted) {
                checkStatus(m.ccall("n4m_estimator_get_params", "number", ["number", "number", "number"],
                    [ctx, this.ptr, cell.ptr]) as number, ctx);
            }
            const params = this.fitted ? m.getValue(cell.ptr, "i32") : nativeParams(ctx, this);
            const entries = specs.map(({ name, type, choices }): [string, ParamValue] => {
                const real = type.startsWith("double"), key = cString(name);
                if (type === "string") {
                    checkStatus(m.ccall("n4m_params_get_string", "number", ["number", "number", "number"],
                        [params, key.ptr, cell.ptr]) as number, ctx);
                    key.free();
                    return [name, m.UTF8ToString(m.getValue(cell.ptr, "i32"))];
                }
                const read = (out: number, size: number) => m.ccall(
                    real ? "n4m_params_get_double" : "n4m_params_get_int", "number",
                    ["number", "number", "number", "i64", "number"], [params, key.ptr, out, BigInt(size), cell.ptr]);
                read(0, 0);
                const count = readI64(cell.ptr), out = allocF64(new Float64Array(count));
                read(out.ptr, count);
                const values = Array.from({ length: count }, (_, i) =>
                    real ? m.HEAPF64[out.ptr / 8 + i]! : readI64(out.ptr + 8 * i));
                out.free();
                key.free();
                if (type.endsWith("_array")) return [name, values];
                return [name, type === "enum" ? choices[values[0]!]! : type === "bool" ? values[0] === 1 : values[0]!];
            });
            m.ccall("n4m_params_destroy", null, ["number"], [params]);
            cell.free();
            return Object.fromEntries(entries);
        });
    }

    /** True when the fitted state embeds training rows (kernel PLS, GPR-PLS, LW-PLS, ...). */
    containsTrainingRows(): boolean {
        const m = getModule();
        const out = m._malloc(4);
        try {
            checkStatus(m.ccall("n4m_estimator_contains_training_rows", "number", ["number", "number"],
                [this.handle(), out]) as number);
            return m.getValue(out, "i32") !== 0;
        } finally {
            m._free(out);
        }
    }

    /**
     * Named diagnostics of the last fit (n4m_estimator_fit_result), for
     * example the training loss history of a neural regressor; null when the
     * method keeps none, including after fromN4me (diagnostics are not state).
     */
    fitResult(): Record<string, ProcedureOutput> | null {
        const m = getModule();
        const handle = this.handle();
        const out = m._malloc(8);
        try {
            m.setValue(out, 0, "i32");
            const status = m.ccall("n4m_estimator_fit_result", "number", ["number", "number"],
                [handle, out]) as number;
            if (status === 10) return null;  // N4M_ERR_UNSUPPORTED: no fit diagnostics
            checkStatus(status);
            return untypedOutputs(m.getValue(out, "i32"));
        } finally {
            m._free(out);
        }
    }

    /**
     * Portable fitted state (N4ME bytes), readable by every n4m binding. A
     * state that embeds training rows (containsTrainingRows()) is refused
     * unless `allowTrainingRows` is set: sharing the export shares them.
     */
    toN4me(options: { allowTrainingRows?: boolean } = {}): Uint8Array {
        const m = getModule();
        const handle = this.handle();
        const flags = options.allowTrainingRows === true ? 1 : 0;
        return withContext((ctx) => {
            const sizePtr = m._malloc(4);
            try {
                checkStatus(m.ccall("n4m_estimator_export_size", "number",
                    ["number", "number", "number", "number"], [ctx, handle, flags, sizePtr]) as number, ctx);
                const size = m.getValue(sizePtr, "i32");
                const buf = m._malloc(Math.max(1, size));
                try {
                    checkStatus(m.ccall("n4m_estimator_export_to_buffer", "number",
                        ["number", "number", "number", "number", "number", "number"],
                        [ctx, handle, flags, buf, size, sizePtr]) as number, ctx);
                    return m.HEAPU8.slice(buf, buf + m.getValue(sizePtr, "i32"));
                } finally {
                    m._free(buf);
                }
            } finally {
                m._free(sizePtr);
            }
        });
    }

    /** Rebuilds a fitted estimator of the class registered for its method. */
    static fromN4me(payload: Uint8Array): NativeEstimator {
        const m = getModule();
        const data = m._malloc(Math.max(1, payload.byteLength));
        const out = m._malloc(4);
        try {
            m.HEAPU8.set(payload, data);
            m.setValue(out, 0, "i32");
            const handle = withContext((ctx) => {
                checkStatus(m.ccall("n4m_estimator_import_from_buffer", "number",
                    ["number", "number", "number", "number"], [ctx, data, payload.byteLength, out]) as number, ctx);
                return m.getValue(out, "i32");
            });
            const cls = registry.get(NativeEstimator.methodIdOf(handle));
            if (cls === undefined || !(cls.prototype instanceof NativeEstimator)) {
                m.ccall("n4m_estimator_destroy", null, ["number"], [handle]);
                throw new Error("no JS class registered for this N4ME method");
            }
            const est = new cls() as NativeEstimator;
            est.ptr = handle;
            est.params = est.getParams();  // a new fit keeps the settings
            return est;
        } finally {
            m._free(data);
            m._free(out);
        }
    }

    /**
     * Affine map predict(X) = X B + b of a fitted estimator declaring the
     * native N4M_CAP_AFFINE capability (PLS family, Ridge, ...), also after
     * fromN4me(). Throws the native UNSUPPORTED refusal otherwise.
     */
    affineCoefficients(): AffineCoefficients {
        const m = getModule();
        const handle = this.handle();
        const p = this.dim("n4m_estimator_n_features_in", handle);
        const q = this.dim("n4m_estimator_n_outputs", handle);
        const coef = m._malloc(Math.max(1, p * q) * 8);
        const icpt = m._malloc(Math.max(1, q) * 8);
        try {
            withContext((ctx) => checkStatus(m.ccall("n4m_estimator_affine_coefficients_v1", "number",
                ["number", "number", "number", "i64", "number", "i64"],
                [ctx, handle, coef, BigInt(p * q), icpt, BigInt(q)]) as number, ctx));
            return {
                coefficients: { data: m.HEAPF64.slice(coef / 8, coef / 8 + p * q), rows: p, cols: q },
                intercept: m.HEAPF64.slice(icpt / 8, icpt / 8 + q),
            };
        } finally {
            m._free(coef);
            m._free(icpt);
        }
    }

    /** W, R, P, Q, x mean / scale of a fitted latent-variable model; native refusal otherwise. */
    latentStructure(): LatentStructure {
        const m = getModule();
        const handle = this.handle();
        const p = this.dim("n4m_estimator_n_features_in", handle);
        const q = this.dim("n4m_estimator_n_outputs", handle);
        const aPtr = m._malloc(8);
        const allocs: number[] = [aPtr];
        try {
            return withContext((ctx) => {
                const call = (bufs: number[], pa: number, qa: number) => checkStatus(m.ccall(
                    "n4m_estimator_latent_structure_v1", "number",
                    ["number", "number", "number", "number", "number", "number", "i64", "number", "i64",
                     "number", "number", "i64"],
                    [ctx, handle, aPtr, bufs[0], bufs[1], bufs[2], BigInt(pa), bufs[3], BigInt(qa),
                     bufs[4], bufs[5], BigInt(p)]) as number, ctx);
                call([0, 0, 0, 0, 0, 0], 0, 0);
                const a = readI64(aPtr);
                const sizes = [p * a, p * a, p * a, q * a, p, p];
                const bufs = sizes.map((n) => {
                    const ptr = m._malloc(Math.max(1, n) * 8);
                    allocs.push(ptr);
                    return ptr;
                });
                call(bufs, p * a, q * a);
                const read = (i: number) => m.HEAPF64.slice(bufs[i]! / 8, bufs[i]! / 8 + sizes[i]!);
                return {
                    nComponents: a,
                    xWeights: { data: read(0), rows: p, cols: a },
                    xRotations: { data: read(1), rows: p, cols: a },
                    xLoadings: { data: read(2), rows: p, cols: a },
                    yLoadings: { data: read(3), rows: q, cols: a },
                    xMean: read(4),
                    xScale: read(5),
                };
            });
        } finally {
            allocs.forEach((ptr) => m._free(ptr));
        }
    }

    /**
     * Importance profile (nFeaturesIn values) on rows X given in this
     * estimator's input space (normally the preprocessed training rows):
     * VIP, target-projection selectivity ratio or standardized coefficients
     * (ddof = 1), computed natively.
     */
    modelImportance(X: Matrix, options: ModelImportanceOptions): Float64Array {
        const kind = IMPORTANCE_KINDS[options?.kind];
        if (kind === undefined) throw new Error(`unknown importance kind ${String(options?.kind)}`);
        const outputIndex = options.outputIndex ?? 0;
        if (!Number.isSafeInteger(outputIndex) || outputIndex < 0) {
            throw new Error("outputIndex must be a nonnegative integer");
        }
        checkMatrix("X", X);
        const m = getModule();
        const handle = this.handle();
        const p = this.dim("n4m_estimator_n_features_in", handle);
        const xv = makeMatrixView(X.data, X.rows, X.cols);
        const out = m._malloc(Math.max(1, p) * 8);
        try {
            withContext((ctx) => checkStatus(m.ccall("n4m_estimator_importance_v1", "number",
                ["number", "number", "number", "number", "i64", "number", "i64"],
                [ctx, handle, xv.viewPtr, kind, BigInt(outputIndex), out, BigInt(p)]) as number, ctx));
            return m.HEAPF64.slice(out / 8, out / 8 + p);
        } finally {
            xv.free();
            m._free(out);
        }
    }

    private dim(symbol: string, handle: number): number {
        const m = getModule();
        const ptr = m._malloc(8);
        try {
            checkStatus(m.ccall(symbol, "number", ["number", "number"], [handle, ptr]) as number);
            return readI64(ptr);
        } finally {
            m._free(ptr);
        }
    }

    /** Releases the native estimator. */
    dispose(): void {
        if (this.ptr !== 0) {
            getModule().ccall("n4m_estimator_destroy", null, ["number"], [this.ptr]);
            this.ptr = 0;
        }
    }

    protected predictMatrix(X: Matrix): Matrix {
        return this.matrixOp("n4m_estimator_predict", "n4m_estimator_n_outputs", X);
    }

    protected transformMatrix(X: Matrix): Matrix {
        return this.matrixOp("n4m_estimator_transform", "n4m_estimator_transform_cols", X);
    }

    protected inverseTransformMatrix(X: Matrix): Matrix {
        return this.matrixOp("n4m_estimator_inverse_transform", "n4m_estimator_n_features_in", X);
    }

    protected decisionMatrix(X: Matrix): Matrix {
        return this.matrixOp("n4m_estimator_decision_function", "n4m_estimator_n_outputs", X);
    }

    protected probaMatrix(X: Matrix): Matrix {
        return this.matrixOp("n4m_estimator_predict_proba", "n4m_estimator_n_outputs", X);
    }

    protected labelArray(X: Matrix): number[] {
        const m = getModule();
        const handle = this.handle();
        const xv = makeMatrixView(X.data, X.rows, X.cols);
        const buf = m._malloc(Math.max(1, X.rows) * 8);
        try {
            withContext((ctx) => checkStatus(m.ccall("n4m_estimator_predict_labels", "number",
                ["number", "number", "number", "number", "i64"], [ctx, handle, xv.viewPtr, buf, BigInt(X.rows)]) as number, ctx));
            return Array.from({ length: X.rows }, (_, i) => readI64(buf + 8 * i));
        } finally {
            xv.free();
            m._free(buf);
        }
    }

    protected maskArray(X: Matrix, y?: Matrix | Float64Array | ArrayLike<number>): boolean[] {
        const m = getModule();
        const handle = this.handle();
        checkMatrix("X", X);
        const target = y === undefined ? undefined : targetMatrix(y, X.rows);
        const xv = makeMatrixView(X.data, X.rows, X.cols);
        const yv = target && makeMatrixView(target.data, target.rows, target.cols);
        const buf = m._malloc(Math.max(1, X.rows));
        try {
            withContext((ctx) => checkStatus(m.ccall("n4m_estimator_apply_mask", "number",
                ["number", "number", "number", "number", "number", "i64"],
                [ctx, handle, xv.viewPtr, yv ? yv.viewPtr : 0, buf, BigInt(X.rows)]) as number, ctx));
            return Array.from(m.HEAPU8.subarray(buf, buf + X.rows), (v) => v !== 0);
        } finally {
            xv.free();
            yv?.free();
            m._free(buf);
        }
    }

    protected classArray(): number[] {
        return this.indexArray("n4m_estimator_classes");
    }

    protected selectedIndexArray(): number[] {
        return this.indexArray("n4m_estimator_selected_indices");
    }

    /** Reads a (handle, out, capacity, out_count) integer list. */
    private indexArray(symbol: string): number[] {
        const m = getModule();
        const handle = this.handle();
        const countPtr = m._malloc(8);
        try {
            checkStatus(m.ccall(symbol, "number",
                ["number", "number", "i64", "number"], [handle, 0, BigInt(0), countPtr]) as number);
            const count = readI64(countPtr);
            const buf = m._malloc(Math.max(1, count) * 8);
            try {
                checkStatus(m.ccall(symbol, "number",
                    ["number", "number", "i64", "number"], [handle, buf, BigInt(count), countPtr]) as number);
                return Array.from({ length: count }, (_, i) => readI64(buf + 8 * i));
            } finally {
                m._free(buf);
            }
        } finally {
            m._free(countPtr);
        }
    }

    private matrixOp(symbol: string, widthSymbol: string, X: Matrix): Matrix {
        const m = getModule();
        const handle = this.handle();
        const widthPtr = m._malloc(8);
        try {
            checkStatus(m.ccall(widthSymbol, "number", ["number", "number"], [handle, widthPtr]) as number);
            const cols = readI64(widthPtr);
            const xv = makeMatrixView(X.data, X.rows, X.cols);
            const ov = makeMatrixView(new Float64Array(X.rows * cols), X.rows, cols);
            try {
                withContext((ctx) => checkStatus(m.ccall(symbol, "number",
                    ["number", "number", "number", "number"], [ctx, handle, xv.viewPtr, ov.viewPtr]) as number, ctx));
                return { data: m.HEAPF64.slice(ov.dataPtr / 8, ov.dataPtr / 8 + X.rows * cols), rows: X.rows, cols };
            } finally {
                xv.free();
                ov.free();
            }
        } finally {
            m._free(widthPtr);
        }
    }

    explainLinear(X: Matrix, background: Matrix, grouping?: FeatureGrouping): AttributionResult {
        return explainFitted("estimator", this.handle(), X, background, grouping);
    }

    private handle(): number {
        if (this.ptr === 0) throw new Error(`${this.methodId} is not fitted`);
        return this.ptr;
    }

    private static methodIdOf(handle: number): string {
        const m = getModule();
        const indexPtr = m._malloc(4);
        const capsPtr = m._malloc(8);
        const info = m._malloc(72);
        try {
            checkStatus(m.ccall("n4m_estimator_info", "number", ["number", "number", "number"], [handle, indexPtr, capsPtr]) as number);
            m.HEAPU8.fill(0, info, info + 72);
            m.setValue(info, 72, "i32");
            checkStatus(m.ccall("n4m_method_info_v1", "number", ["number", "number"], [m.getValue(indexPtr, "i32"), info]) as number);
            return m.UTF8ToString(m.getValue(info + 8, "i32"));
        } finally {
            m._free(indexPtr);
            m._free(capsPtr);
            m._free(info);
        }
    }
}

/** predict(X) = X . coefficients + intercept (ABI 2.24). */
export interface AffineCoefficients {
    /** nFeaturesIn x nOutputs, row-major. */
    coefficients: Matrix;
    /** nOutputs. */
    intercept: Float64Array;
}

/** Latent structure of a fitted PLS-family model (ABI 2.24), row-major. */
export interface LatentStructure {
    nComponents: number;
    /** p x A (W). */
    xWeights: Matrix;
    /** p x A (R = W (P'W)^-1; scores T = ((X - xMean) / xScale) R). */
    xRotations: Matrix;
    /** p x A (P). */
    xLoadings: Matrix;
    /** q x A (Q, in the fitted Y units). */
    yLoadings: Matrix;
    /** p, centring used at fit (0 when uncentred). */
    xMean: Float64Array;
    /** p, scaling used at fit (1 when unscaled). */
    xScale: Float64Array;
}

/** Native n4m_importance_kind_t codes. */
export type ModelImportanceKind = "vip" | "selectivity_ratio" | "standardized_coefficients";
const IMPORTANCE_KINDS: Record<ModelImportanceKind, number> = {
    vip: 0, selectivity_ratio: 1, standardized_coefficients: 2,
};

export interface ModelImportanceOptions {
    kind: ModelImportanceKind;
    /** Output column (selectivity ratio, standardized coefficients); default 0. VIP uses every output. */
    outputIndex?: number;
}

/** Splitter role: Data[n, p] (+ Target, groups) -> folds of 0-based row indices. */
export interface Splitter {
    split(X: Matrix, y?: Matrix | Float64Array | ArrayLike<number>, groups?: number[]): Fold[];
}

/** Augmenter role: Data[n, p] -> augmented Data[n, p], train only. */
export interface Augmenter {
    augment(X: Matrix, axis?: Float64Array | number[]): Matrix;
}

/** Augmenter that mixes rows (mixup): the targets are mixed with the same draw, row for row. */
export interface TargetMixingAugmenter {
    augment(X: Matrix, y: Matrix | Float64Array | ArrayLike<number>,
            axis?: Float64Array | number[]): TargetMixingResult;
}

export interface TargetMixingResult {
    X: Matrix;
    Y: Matrix;
    /** Present with return_lineage. Row i is the primary row, with the recorded weight. */
    lineage?: { partnerIndices: number[]; primaryWeights: Float64Array };
}

/** Generic procedure (diagnostics, utilities): inputs -> named outputs. */
export interface Procedure {
    run(X: Matrix, y?: Matrix | Float64Array | ArrayLike<number>, inputs?: FitInputs): Record<string, ProcedureOutput>;
}

export interface Fold {
    train: number[];
    test: number[];
}

/**
 * A named output: a matrix, an integer vector, strings or a scalar. Integer
 * vectors are JS numbers (an int64 beyond 2^53 rounds) and the native kind is
 * not kept; NativeProcedure.runTyped() keeps both.
 */
export type ProcedureOutput = Matrix | number[] | string[] | number;

/** Base of the generated procedures: one native run, no fitted state. */
export abstract class NativeProcedure extends NativeMethod {
    protected runRaw<T>(X: Matrix | null, y: Matrix | Float64Array | ArrayLike<number> | undefined,
                        inputs: FitInputs, read: (result: number) => T): T {
        const m = getModule();
        const result = withFitInputs(X, y, false, inputs, (struct, hold) => withContext((ctx) => {
            const indexPtr = m._malloc(4);
            const out = m._malloc(4);
            const params = nativeParams(ctx, this);
            try {
                checkStatus(m.ccall("n4m_method_find", "number", ["number", "number"],
                    [hold(cString(this.methodId)), indexPtr]) as number);
                m.setValue(out, 0, "i32");
                checkStatus(m.ccall("n4m_procedure_run", "number",
                    ["number", "number", "number", "number", "number"],
                    [ctx, m.getValue(indexPtr, "i32"), params, struct, out]) as number, ctx);
                return m.getValue(out, "i32");
            } finally {
                m.ccall("n4m_params_destroy", null, ["number"], [params]);
                m._free(indexPtr);
                m._free(out);
            }
        }));
        try {
            return read(result);
        } finally {
            m.ccall("n4m_method_result_destroy", null, ["number"], [result]);
        }
    }

    protected splitFolds(X: Matrix, y?: Matrix | Float64Array | ArrayLike<number>, groups?: number[]): Fold[] {
        return this.runRaw(X, y, groups ? { groups } : {}, (result) => {
            const m = getModule();
            const scratch = m._malloc(32);
            try {
                checkStatus(m.ccall("n4m_method_result_get_n_folds", "number", ["number", "number"],
                    [result, scratch]) as number);
                const n = m.getValue(scratch, "i32");
                const folds: Fold[] = [];
                for (let f = 0; f < n; ++f) {
                    checkStatus(m.ccall("n4m_method_result_get_fold", "number",
                        ["number", "number", "number", "number", "number", "number"],
                        [result, f, scratch, scratch + 8, scratch + 16, scratch + 24]) as number);
                    const take = (ptrAt: number, lenAt: number) => {
                        const base = m.getValue(ptrAt, "i32");
                        return Array.from({ length: readI64(lenAt) }, (_, i) => readI64(base + 8 * i));
                    };
                    folds.push({ train: take(scratch, scratch + 8), test: take(scratch + 16, scratch + 24) });
                }
                return folds;
            } finally {
                m._free(scratch);
            }
        });
    }

    protected augmentMatrix(X: Matrix, axis?: Float64Array | number[]): Matrix {
        return this.runRaw(X, undefined, axis ? { axis } : {}, (result) => readEntry(result, "X", 0) as Matrix);
    }

    protected augmentWithTargets(X: Matrix, y: Matrix | Float64Array | ArrayLike<number>,
                                 axis?: Float64Array | number[]): TargetMixingResult {
        return this.runRaw(X, y, axis ? { axis } : {}, (result) => ({
            X: readEntry(result, "X", 0) as Matrix,
            Y: readEntry(result, "Y", 0) as Matrix,
            ...(this.params.return_lineage === true && {
                lineage: {
                    partnerIndices: readEntry(result, "partner_indices", 2) as number[],
                    primaryWeights: (readEntry(result, "primary_weights", 0) as Matrix).data,
                },
            }),
        }));
    }

    protected runOutputs(X: Matrix | null, y?: Matrix | Float64Array | ArrayLike<number>,
                         inputs: FitInputs = {}): Record<string, ProcedureOutput> {
        return this.runRaw(X, y, inputs, untypedOutputs);
    }

    /**
     * Run once and return every native output in native order with its native
     * kind (see TypedResultEntry): binary64 matrices with their native shape,
     * a scalar distinct from a 1x1 matrix, int32 vectors as Int32Array, int64
     * vectors as exact BigInt64Array, strings as UTF-8. Inputs, parameters and
     * refusals are those of run(); the untyped outputs of run() are unchanged.
     */
    runTyped(X: Matrix | null, y?: Matrix | Float64Array | ArrayLike<number>,
             inputs: FitInputs = {}): ProcedureResult {
        return this.runRaw(X, y, inputs, readTypedEntries);
    }
}

/** Every output of one procedure run, in native order (NativeProcedure.runTyped). */
export type ProcedureResult = TypedResultEntry[];

/** The untyped view of one entry: integer vectors become number[] (int64 values beyond 2^53 round). */
function untypedOutput(entry: TypedResultEntry): ProcedureOutput {
    if (entry.kind === "int_vector") return Array.from(entry.value);
    if (entry.kind === "int64_vector") return Array.from(entry.value, Number);
    return entry.value;
}

/** Untyped outputs by name (run(), fitResult()). */
function untypedOutputs(result: number): Record<string, ProcedureOutput> {
    const out: Record<string, ProcedureOutput> = {};
    for (const entry of readTypedEntries(result)) out[entry.name] = untypedOutput(entry);
    return out;
}

/** One named entry, untyped; `kind` is its n4m_method_result_entry_kind_t. */
function readEntry(result: number, name: string, kind: number): ProcedureOutput {
    return untypedOutput(readTypedEntry(result, name, kind));
}
