// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import { Config } from "./config.js";
import { Context } from "./context.js";
import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import { MethodResult } from "./methodResult.js";
import { Matrix } from "./types.js";

type ParamKind = "int" | "code" | "double" | "uint64" | "bool" | "doubleArray";
type ParamSpec = readonly [string, ParamKind, number | readonly number[] | null];
/**
 * `config: false` selectors take no n4m_config_t; they take the n_components
 * argument after X and Y (and the plan) unless `components` is false.
 */
/** validation: null X_val/Y_val pointers follow X and Y (leave-one-out). */
type SelectorSpec = { plan?: boolean; config?: boolean; components?: boolean; validation?: boolean;
    params: readonly ParamSpec[] };
const i = (name: string, fallback: number): ParamSpec => [name, "int", fallback];
/** Integer code of an enumerated choice (0, 1, ...). */
const c = (name: string, fallback: number): ParamSpec => [name, "code", fallback];
const d = (name: string, fallback: number): ParamSpec => [name, "double", fallback];
const u = (name: string, fallback = 0): ParamSpec => [name, "uint64", fallback];
const b = (name: string, fallback = 1): ParamSpec => [name, "bool", fallback];
const a = (name: string, fallback: readonly number[] | null = null): ParamSpec =>
    [name, "doubleArray", fallback];

/** Exact scalar ordering of the public feature_selection.h C ABI. */
const SELECTORS: Record<string, SelectorSpec> = {
    // m_max 0 selects min(N - 2, K).
    spa_select: { config: false, components: false, validation: true, params: [i("m_min", 1),
        c("m_max", 0), b("autoscaling", 0), b("elimination", 1)] },
    // pretreatment 0 center / 1 autoscaling; lv_rule 0 one-SD / 1 minimum;
    // cv_order 0 sorted / 1 random / 2 original.
    cars_select: { config: false, params: [i("n_folds", 5), c("pretreatment", 0), i("n_runs", 50),
        c("lv_rule", 0), c("cv_order", 0), u("seed")] },
    interval_select: { plan: true, params: [i("interval_width", 10), i("step", 1)] },
    // MC-UVE (libPLS mcuvepls): pretreatment 0 center / 1 autoscaling.
    stability_select: { config: false, params: [c("pretreatment", 0), i("n_runs", 1000),
        d("ratio", 0.75), i("top_k", 10), u("seed")] },
    uve_select: { plan: true, params: [i("noise_features", -1), d("noise_scale", 1e-10), u("noise_seed")] },
    random_frog_select: { config: false, params: [c("pretreatment", 0), i("n_iterations", 10000),
        i("initial_size", 2), i("top_k", 10), u("seed")] },
    scars_select: { config: false, params: [i("n_folds", 5), c("pretreatment", 0), i("n_loops", 50),
        i("n_monte_carlo", 100), d("sample_ratio", 0.7), c("lv_rule", 0), c("cv_order", 0), u("seed")] },
    // autoscaling 0 raw / 1 centred / 2 autoscaling; no n_components argument.
    ga_select: { config: false, components: false, params: [c("autoscaling", 2),
        i("n_deletion_groups", 5), i("population_size", 30), d("initial_variables_mean", 5),
        i("max_variables", 30), d("mutation_probability", 0.01), d("crossover_probability", 0.5),
        i("backward_frequency", 100), i("n_runs", 100), i("max_components", 15),
        i("n_evaluations", 200), u("seed")] },
    pso_select: { plan: true, params: [i("n_swarm", 30), i("n_iterations", 50),
        d("w", 0.729), d("c1", 1.494), d("c2", 1.494), d("v_max", 4), u("seed")] },
    vissa_select: { config: false, params: [i("n_folds", 5), c("pretreatment", 0),
        i("n_submodels", 5000), d("ratio", 0.05), u("seed")] },
    // method 0 SR / 1 VIP / 2 sMC (refused) / 3 LW / 4 RC; comp_type 0 CV / 1 max.
    shaving_select: { config: false, params: [c("method", 0), d("prop", 0.2), d("min_left", 2),
        c("comp_type", 0), i("n_segments", 10), u("seed")] },
    bve_select: { config: false, params: [d("ratio", 0.75), d("vip_threshold", 1), u("seed")] },
    t2_select: { config: false, params: [a("alpha_thresholds", [0.2, 0.15, 0.1, 0.05, 0.01]),
        d("ratio", 0.75), u("seed")] },
    wvc_select: { config: false, params: [i("top_k", 10), b("normalize")] },
    wvc_threshold_select: { config: false, params: [b("normalize"), d("threshold", 0.5)] },
    emcuve_select: { params: [c("sample_size", 0), i("n_runs", 100), c("noise_features", 0),
        d("noise_scale", 1e-10), u("noise_seed"), i("n_ensembles", 10), d("vote_threshold", 0.5),
        c("threshold_mode", 0)] },
    randomization_select: { params: [i("n_permutations", 100), u("randomization_seed"),
        d("alpha", 0.05)] },
    bipls_select: { plan: true, params: [i("n_intervals", 10), i("min_intervals", 1)] },
    sipls_select: { plan: true, params: [i("interval_width", 10), i("combination_size", 2)] },
    rep_select: { config: false, params: [d("ratio", 0.75), d("vip_threshold", 1), i("n_repeats", 3),
        u("seed")] },
    ipw_select: { config: false, params: [i("n_iterations", 10), d("threshold", 0.01), b("scale"),
        u("seed")] },
    st_select: { config: false, params: [a("shrink", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        i("n_segments", 10), u("seed")] },
    // libPLS iriv: n_components is A_max; pretreatment 0 center / 1 autoscaling.
    iriv_select: { config: false, params: [i("n_folds", 5), c("pretreatment", 0), u("seed")] },
    irf_select: { config: false, params: [c("pretreatment", 0), i("n_iterations", 1000),
        i("window_size", 10), i("initial_intervals", 20), u("seed")] },
    vip_spa_select: { config: false, validation: true, params: [d("vip_threshold", 1), i("m_min", 1),
        c("m_max", 0), b("autoscaling", 0), b("elimination", 1)] },
};

/** Selectors whose ABI 2.29 entry point carries the suffix _v2 (the unsuffixed
 * ABI <= 2.28 symbol refuses). */
const V2_SELECTORS = new Set(["bve_select", "rep_select", "ipw_select", "st_select", "cars_select", "random_frog_select", "stability_select", "irf_select", "iriv_select", "ga_select", "vissa_select", "scars_select", "uve_select", "emcuve_select", "bipls_select", "spa_select", "vip_spa_select", "shaving_select", "t2_select", "wvc_threshold_select"]);

export const selectorMethods = Object.freeze(Object.keys(SELECTORS));

function resolvedParam(spec: ParamSpec, params: Record<string, unknown>,
                       X: Matrix, nComponents: number): number | bigint | number[] {
    const [name, kind, fallback] = spec;
    const raw = params[name] ?? (fallback === -1 ? X.cols : fallback);
    if (kind === "doubleArray") {
        if (!Array.isArray(raw) || raw.length === 0 ||
            !raw.every((value) => typeof value === "number" && Number.isFinite(value))) {
            throw new TypeError(`${name} must be a non-empty finite numeric array.`);
        }
        return raw as number[];
    }
    if (kind === "bool") {
        if (typeof raw !== "boolean" && raw !== 0 && raw !== 1) {
            throw new TypeError(`${name} must be boolean.`);
        }
        return raw === true || raw === 1 ? 1 : 0;
    }
    if (kind === "uint64") {
        if (typeof raw === "string" && /^\d+$/.test(raw)) {
            const value = BigInt(raw);
            if (value <= 0xffffffffffffffffn) return value;
        }
        if (typeof raw === "number" && Number.isSafeInteger(raw) && raw >= 0) return BigInt(raw);
        throw new RangeError(`${name} must be a non-negative uint64 integer.`);
    }
    if (typeof raw !== "number" || !Number.isFinite(raw)) {
        throw new TypeError(`${name} must be finite numeric.`);
    }
    if (kind === "int" && (!Number.isInteger(raw) || raw < 1 || raw > 2147483647)) {
        throw new RangeError(`${name} must be a positive i32 integer.`);
    }
    if (kind === "code" && (!Number.isInteger(raw) || raw < 0 || raw > 2147483647)) {
        throw new RangeError(`${name} must be a non-negative i32 code.`);
    }
    return raw;
}

function allocInt64(values: number[]): number {
    const m = getModule();
    const ptr = m._malloc(values.length * 8);
    const view = new DataView(m.HEAPU8.buffer, m.HEAPU8.byteOffset + ptr, values.length * 8);
    values.forEach((value, index) => view.setBigInt64(index * 8, BigInt(value), true));
    return ptr;
}

function createPlan(rows: number): number {
    if (rows < 4) throw new RangeError("Selectors with validation plans require at least 4 training rows.");
    const m = getModule();
    const out = m._malloc(4);
    let plan = 0;
    try {
        checkStatus(m.ccall("n4m_validation_plan_create", "number", ["number"], [out]) as number);
        plan = m.getValue(out, "i32") >>> 0;
        checkStatus(m.ccall("n4m_validation_plan_set_n_samples", "number",
            ["number", "i64"], [plan, BigInt(rows)]) as number);
        const folds = Math.min(3, Math.floor(rows / 2));
        const foldSize = Math.floor(rows / folds);
        for (let fold = 0; fold < folds; fold += 1) {
            const start = fold * foldSize;
            const stop = fold === folds - 1 ? rows : start + foldSize;
            const train = Array.from({ length: rows }, (_, row) => row)
                .filter((row) => row < start || row >= stop);
            const test = Array.from({ length: stop - start }, (_, row) => start + row);
            const trainPtr = allocInt64(train);
            try {
                const testPtr = allocInt64(test);
                try {
                    checkStatus(m.ccall("n4m_validation_plan_add_fold", "number",
                        ["number", "number", "i64", "number", "i64"],
                        [plan, trainPtr, BigInt(train.length), testPtr, BigInt(test.length)]) as number);
                } finally {
                    m._free(testPtr);
                }
            } finally {
                m._free(trainPtr);
            }
        }
        return plan;
    } catch (error) {
        if (plan) m.ccall("n4m_validation_plan_destroy", null, ["number"], [plan]);
        throw error;
    } finally {
        m._free(out);
    }
}

/** Run one of the 25 native selectors, preserving its ranked int64 indices. */
export function selectVariables(method: string, X: Matrix, Y: Matrix,
                                nComponents: number = 2,
                                methodParams: Record<string, unknown> = {}): BigInt64Array {
    if (!Object.prototype.hasOwnProperty.call(SELECTORS, method)) {
        throw new RangeError(`Unsupported selector '${method}'.`);
    }
    const spec = SELECTORS[method]!;
    if (!methodParams || typeof methodParams !== "object" || Array.isArray(methodParams)) {
        throw new TypeError("Selector methodParams must be a mapping.");
    }
    const names = new Set(spec.params.map(([name]) => name));
    for (const key of Object.keys(methodParams)) {
        if (!names.has(key)) throw new TypeError(`Unsupported ${method} parameter '${key}'.`);
    }
    if (X.rows !== Y.rows || Y.cols !== 1 || X.rows < 2 || X.cols < 1) {
        throw new RangeError("Selector requires matching X/Y rows and one target column.");
    }
    if (!Number.isInteger(nComponents) || nComponents < 1 ||
        nComponents > Math.min(X.cols, X.rows - 1)) {
        throw new RangeError("Selector nComponents exceed the available training rank.");
    }
    const values = spec.params.map((param) => resolvedParam(param, methodParams, X, nComponents));
    const m = getModule();
    const context = Context.create();
    let config: Config | null = null;
    let plan = 0;
    const allocations: number[] = [];
    try {
        if (spec.config !== false) {
            config = Config.create();
            config.setNComponents(nComponents);
        }
        if (spec.plan) plan = createPlan(X.rows);
        const xv = makeMatrixView(X.data, X.rows, X.cols);
        try {
            const yv = makeMatrixView(Y.data, Y.rows, Y.cols);
            try {
                const out = m._malloc(4);
                allocations.push(out);
                m.setValue(out, 0, "i32");
                const argTypes = ["number"];
                const args: unknown[] = [context.handle];
                if (config) { argTypes.push("number"); args.push(config.handle); }
                argTypes.push("number", "number");
                args.push(xv.viewPtr, yv.viewPtr);
                if (spec.validation) { argTypes.push("number", "number"); args.push(0, 0); }
                if (plan) { argTypes.push("number"); args.push(plan); }
                if (!config && spec.components !== false) { argTypes.push("number"); args.push(nComponents); }
                values.forEach((value) => {
                    if (Array.isArray(value)) {
                        const ptr = m._malloc(value.length * 8);
                        allocations.push(ptr);
                        m.HEAPF64.set(value, ptr >>> 3);
                        argTypes.push("number", "i64");
                        args.push(ptr, BigInt(value.length));
                    } else if (typeof value === "bigint") {
                        argTypes.push("i64"); args.push(value);
                    } else {
                        argTypes.push("number"); args.push(value);
                    }
                });
                argTypes.push("number"); args.push(out);
                checkStatus(m.ccall(`n4m_feature_selection_${method}${V2_SELECTORS.has(method) ? "_v2" : ""}`, "number",
                    argTypes, args) as number, context.handle);
                const result = new MethodResult(m.getValue(out, "i32") >>> 0);
                try {
                    return result.vectorInt64("selected_indices");
                } finally {
                    result.destroy();
                }
            } finally {
                yv.free();
            }
        } finally {
            xv.free();
        }
    } finally {
        allocations.forEach((ptr) => m._free(ptr));
        if (plan) m.ccall("n4m_validation_plan_destroy", null, ["number"], [plan]);
        config?.destroy();
        context.destroy();
    }
}

/** Native SPA (the authors' spa.m with the elimination of Galvao et al. 2008)
 * scored by leave-one-out cross-validation; mMax 0 selects min(N - 2, K). */
export function selectSpa(X: Matrix, Y: Matrix, mMin: number = 1, mMax: number = 0,
                          autoscaling: boolean = false, elimination: boolean = true): BigInt64Array {
    return selectVariables("spa_select", X, Y, 1,
        { m_min: mMin, m_max: mMax, autoscaling, elimination });
}
