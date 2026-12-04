// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
/** Matrix-only adapters. Numerical fitting and normalization stay in the C ABI. */
import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import type { Matrix } from "./types.js";

type Field = readonly [string, number, "i32" | "i64" | "u64" | "f64"];
const nullable = (v: number): number | null => Number.isFinite(v) ? v : null;
/** JSON-safe spelling that JavaScript Number() and Python float() both parse back. */
const nonfiniteKind = (v: number): string => Number.isNaN(v) ? "NaN" : v > 0 ? "Infinity" : "-Infinity";
const INTEGER_RANGE = {i32: [-(2n**31n), 2n**31n-1n, "int32"], i64: [-(2n**63n), 2n**63n-1n, "int64"],
    u64: [0n, 2n**64n-1n, "uint64"]} as const;
const SAFE = BigInt(Number.MAX_SAFE_INTEGER);
/** Lossless JSON-safe integer echo: a number when safe, otherwise its exact decimal string. */
const exactInteger = (v: bigint): number | string => v >= -SAFE && v <= SAFE ? Number(v) : v.toString();
/** Integer option input: a safe-integer number or (for exact 64-bit values) a bigint. */
export type IntegerOption = number | bigint;
class Arena {
    readonly m = getModule();
    private ptrs: number[] = [];
    private views: ReturnType<typeof makeMatrixView>[] = [];
    alloc(bytes: number): number {
        if (!Number.isSafeInteger(bytes) || bytes < 1 || bytes > 0x7fffffff) throw new RangeError("analysis allocation exceeds WASM limit");
        const p = this.m._malloc(bytes);
        if (!p) throw new Error("analysis allocation failed");
        this.ptrs.push(p); return p;
    }
    matrix(x: Matrix): number {
        if (!Number.isSafeInteger(x.rows) || !Number.isSafeInteger(x.cols) || x.rows < 1 || x.cols < 1 ||
            x.data.length !== x.rows*x.cols) throw new Error("invalid nonempty matrix");
        const v = makeMatrixView(x.data, x.rows, x.cols); this.views.push(v); return v.viewPtr;
    }
    free(): void { for (const v of this.views) v.free(); for (const p of this.ptrs) this.m._free(p); }
    read(p: number, n: number): (number | null)[] {
        return Array.from(this.m.HEAPF64.subarray(p/8,p/8+n), nullable);
    }
    options(init: string, size: number, fields: readonly Field[], values: Record<string, number | bigint | boolean | undefined>): number {
        const p = this.alloc(size);
        checkStatus(this.m.ccall(init,"number",["number"],[p]) as number);
        for (const [key,value] of Object.entries(values)) {
            if (value === undefined) continue;
            const field = fields.find(f => f[0] === key);
            if (!field) throw new Error(`unknown component analysis option ${key}`);
            const [,offset,type] = field;
            const v = key === "reml" && typeof value === "boolean" ? Number(value) : value;
            // Integer fields also take a bigint, so 64-bit values above 2^53 stay exact.
            if (!(typeof v === "number" && Number.isFinite(v)) && !(typeof v === "bigint" && type !== "f64"))
                throw new Error(`${key} must be finite`);
            const d = new DataView(this.m.HEAPU8.buffer);
            if (type === "f64") d.setFloat64(p+offset,v as number,true);
            else {
                if (typeof v === "number" && !Number.isSafeInteger(v)) throw new Error(`${key} must be a safe integer`);
                const b = BigInt(v), [lower, upper, name] = INTEGER_RANGE[type];
                if (type === "u64" && b < 0n) throw new RangeError(`${key} must be nonnegative`);
                if (b < lower || b > upper) throw new RangeError(`${key} exceeds ${name} range`);
                if (type === "i32") d.setInt32(p+offset,Number(b),true);
                else if (type === "u64") d.setBigUint64(p+offset,b,true);
                else d.setBigInt64(p+offset,b,true);
            }
        }
        return p;
    }
    /** Read a struct; with ``exact`` 64-bit integers echo losslessly (see exactInteger). */
    fields(p: number, fields: readonly Field[], exact = false): Record<string,number|string|null> {
        const d = new DataView(this.m.HEAPU8.buffer);
        return Object.fromEntries(fields.map(([key,offset,type]) => {
            if (type === "f64") return [key, nullable(d.getFloat64(p+offset,true))];
            if (type === "i32") return [key, d.getInt32(p+offset,true)];
            const v = type === "u64" ? d.getBigUint64(p+offset,true) : d.getBigInt64(p+offset,true);
            return [key, exact ? exactInteger(v) : Number(v)];
        }));
    }
    /** Nonfinite f64 fields of a struct, named "NaN" (undefined) or "Infinity"/"-Infinity" (unbounded). */
    nonfinite(p: number, fields: readonly Field[]): Record<string,string> {
        const d = new DataView(this.m.HEAPU8.buffer);
        return Object.fromEntries(fields.filter(([,,type]) => type === "f64")
            .map(([key,offset]) => [key, d.getFloat64(p+offset,true)] as const)
            .filter(([,v]) => !Number.isFinite(v)).map(([key,v]) => [key, nonfiniteKind(v)]));
    }
}
export interface MixedEffectsOptions {
    reml?: boolean; max_evaluations?: IntegerOption; tolerance?: number; rank_tolerance?: number; boundary_tolerance?: number;
}
const MIXED_OPTIONS: readonly Field[] = [["reml",8,"i32"],["max_evaluations",16,"i64"],
    ["tolerance",24,"f64"],["rank_tolerance",32,"f64"],["boundary_tolerance",40,"f64"]];
const MIXED_SUMMARY: readonly Field[] = [["fit_state",8,"i32"],["reason",12,"i32"],["converged",16,"i32"],
    ["singular",20,"i32"],["boundary",24,"i32"],["optimizer_status",28,"i32"],
    ["observations",32,"i64"],["fixed_effects",40,"i64"],["group_terms",48,"i64"],
    ["design_rank",56,"i64"],["total_group_levels",64,"i64"],["evaluations",72,"i64"],
    ["objective",80,"f64"],["log_likelihood",88,"f64"],["residual_df",96,"f64"],["condition_number",104,"f64"]];
export interface MixedEffectsResult {
    schema_version: "n4m.mixed_effects/1"; state: "ready" | "unavailable"; reason: string | null;
    beta: (number|null)[] | null; standard_errors: (number|null)[] | null;
    covariance: (number|null)[][] | null; variances: (number|null)[] | null;
    diagnostics: Record<string,number|string|null>;
    /** Every nonfinite (null) diagnostic: "NaN" is undefined, "Infinity"/"-Infinity" unbounded. */
    nonfinite_diagnostics: Record<string,string>;
    /** 64-bit integer options are numbers, or exact decimal strings beyond Number.MAX_SAFE_INTEGER. */
    options: Record<string,number|string|null>;
    uncertainty_kind: "conditional_plugin_standard_error"; warnings: string[];
}
/** X includes any intercept explicitly. Group IDs preserve int64 with BigInt64Array. */
export function mixedEffects(X: Matrix, y: Matrix, groups: {data: BigInt64Array; rows: number; cols: number},
                             options: MixedEffectsOptions = {}): MixedEffectsResult {
    const a = new Arena();
    try {
        const opt=a.options("n4m_mixed_effects_options_init_v1",48,MIXED_OPTIONS,{...options});
        const base = {schema_version:"n4m.mixed_effects/1" as const, options:a.fields(opt,MIXED_OPTIONS,true),
            uncertainty_kind:"conditional_plugin_standard_error" as const,
            warnings:["Gaussian random-intercept associations are not causal effects.","Plug-in SE excludes variance-parameter uncertainty."]};
        if (!a.m.ccall("n4m_mixed_effects_backend_available_v1","number",[],[])) {
            return {...base,state:"unavailable",reason:"mixed_effects_backend_not_compiled",beta:null,
                covariance:null,standard_errors:null,variances:null,diagnostics:{},nonfinite_diagnostics:{}};
        }
        const xv=a.matrix(X), yv=a.matrix(y);
        if (!(groups.data instanceof BigInt64Array) || !Number.isSafeInteger(groups.rows) || !Number.isSafeInteger(groups.cols) ||
            groups.rows<1 || groups.cols<1 || groups.data.length!==groups.rows*groups.cols) throw new Error("invalid int64 group matrix");
        const gp=a.alloc(groups.data.byteLength), gv=a.alloc(48);
        a.m.HEAPU8.set(new Uint8Array(groups.data.buffer,groups.data.byteOffset,groups.data.byteLength),gp);
        checkStatus(a.m.ccall("n4m_matrix_view_init_rowmajor","number",["number","number","i64","i64","number"],
            [gv,gp,BigInt(groups.rows),BigInt(groups.cols),4]) as number);
        const p=X.cols,k=groups.cols,beta=a.alloc(p*8),cov=a.alloc(p*p*8),se=a.alloc(p*8),variances=a.alloc((k+1)*8),summary=a.alloc(112);
        new DataView(a.m.HEAPU8.buffer).setBigUint64(summary,112n,true);
        checkStatus(a.m.ccall("n4m_mixed_effects_fit_v1","number",
            ["number","number","number","number","number","i64","number","i64","number","i64","number","i64","number"],
            [xv,yv,gv,opt,beta,BigInt(p),cov,BigInt(p*p),se,BigInt(p),variances,BigInt(k+1),summary]) as number);
        const diagnostics:Record<string,number|string|null>=a.fields(summary,MIXED_SUMMARY);
        const nonfinite_diagnostics=a.nonfinite(summary,MIXED_SUMMARY);
        const state=diagnostics.fit_state as number,reason=diagnostics.reason as number;
        diagnostics.fit_state=["fitted","fitted_boundary","rank_deficient","unidentifiable","nonconverged","numerical_refusal"][state]!;
        return {...base,state:state<=1?"ready":"unavailable",reason:[null,"fixed_rank","no_residual_df","constant_response",
            "insufficient_group_levels","confounded_variances","zero_residual","optimizer_budget","optimizer_roundoff",
            "optimizer_failure","nonfinite_result","engine_rejected"][reason]!,
            beta:a.read(beta,p),standard_errors:a.read(se,p),covariance:Array.from({length:p},(_,i)=>a.read(cov+i*p*8,p)),
            variances:a.read(variances,k+1),diagnostics,nonfinite_diagnostics};
    } finally { a.free(); }
}
export interface FanovaOptions {
    n_trees?:number; max_depth?:number; min_samples_leaf?:number; max_features?:number;
    /** uint64; pass a bigint for values above Number.MAX_SAFE_INTEGER. */
    seed?:IntegerOption; max_order?:number; max_marginal_evaluations?:IntegerOption;
    X_valid?:Matrix; y_valid?:Matrix;
}
const FANOVA_OPTIONS: readonly Field[] = [["num_trees",8,"i32"],["max_depth",12,"i32"],["min_samples_leaf",16,"i32"],
    ["max_features",20,"i32"],["seed",24,"u64"],["max_order",32,"i32"],["max_marginal_evaluations",40,"i64"]];
const FANOVA_SUMMARY: readonly Field[] = [["fit_state",8,"i32"],["observations",16,"i64"],["features",24,"i64"],
    ["trees",32,"i64"],["informative_trees",40,"i64"],["marginal_evaluations",48,"i64"],
    ["total_variance_mean",56,"f64"],["remaining_fraction",64,"f64"],["train_rmse",72,"f64"],
    ["validation_rmse",80,"f64"],["validation_r2",88,"f64"]];
export interface FanovaResult {
    schema_version:"n4m.fanova/1"; state:"ready"|"unavailable"; reason:string|null;
    feature_importance:{index:number;fraction:number|null;tree_sd:number|null}[];
    interactions:{indices:[number,number];fraction:number|null;tree_sd:number|null}[];
    diagnostics:Record<string,number|null>;
    /** 64-bit integer options are numbers, or exact decimal strings beyond Number.MAX_SAFE_INTEGER. */
    options:Record<string,number|string|null>;
    domain_measure:"uniform_product";aggregation:"mean_per_tree_normalized_components";
    uncertainty_kind:"tree_dispersion_not_confidence";warnings:string[];
}
export function fanova(X: Matrix,y: Matrix,featureTypes:Uint32Array,bounds:Matrix,options:FanovaOptions={}):FanovaResult {
    const a=new Arena();
    try {
        const {n_trees=32,X_valid,y_valid,...rest}=options;
        if ((X_valid===undefined)!==(y_valid===undefined)) throw new Error("X_valid and y_valid are required together");
        const opt=a.options("n4m_fanova_options_init_v1",48,FANOVA_OPTIONS,
            {num_trees:n_trees,...rest});
        const resolved=a.fields(opt,FANOVA_OPTIONS,true);
        const base={schema_version:"n4m.fanova/1" as const,options:resolved,domain_measure:"uniform_product" as const,
            aggregation:"mean_per_tree_normalized_components" as const,uncertainty_kind:"tree_dispersion_not_confidence" as const,
            warnings:["Surrogate attribution under independent uniform domains is not causal.","Tree dispersion is not a confidence interval."]};
        if(!a.m.ccall("n4m_fanova_backend_available_v1","number",[],[])) return {...base,state:"unavailable",
            reason:"fanova_backend_not_compiled",feature_importance:[],interactions:[],diagnostics:{}};
        const xv=a.matrix(X),yv=a.matrix(y),bv=a.matrix(bounds),p=X.cols;
        if(!(featureTypes instanceof Uint32Array)||featureTypes.length!==p) throw new Error("one feature type is required per column");
        const types=a.alloc(p*4);a.m.HEAPU8.set(new Uint8Array(featureTypes.buffer,featureTypes.byteOffset,featureTypes.byteLength),types);
        const vx=X_valid?a.matrix(X_valid):0,vy=y_valid?a.matrix(y_valid):0;
        const mains=a.alloc(p*16),pairs=a.alloc(p*p*16),summary=a.alloc(96);
        new DataView(a.m.HEAPU8.buffer).setBigUint64(summary,96n,true);
        checkStatus(a.m.ccall("n4m_fanova_fit_v1","number",
            ["number","number","number","number","number","number","number","number","i64","number","i64","number"],
            [xv,yv,bv,types,vx,vy,opt,mains,BigInt(p*2),pairs,BigInt(p*p*2),summary]) as number);
        const diagnostics=a.fields(summary,FANOVA_SUMMARY) as Record<string,number|null>,state=diagnostics.fit_state!;
        const feature_importance=Array.from({length:p},(_,i)=>({index:i,fraction:a.read(mains+i*16,1)[0]!,tree_sd:a.read(mains+i*16+8,1)[0]!}));
        const interactions:FanovaResult["interactions"]=[];
        if(resolved.max_order===2) for(let i=0;i<p;i++) for(let j=i+1;j<p;j++) {
            const v=a.read(pairs+(i*p+j)*16,2);interactions.push({indices:[i,j],fraction:v[0]!,tree_sd:v[1]!});
        }
        return {...base,state:state===0?"ready":"unavailable",reason:[null,"zero_surrogate_variance","zero_surrogate_variance","numerical_refusal"][state]!,
            feature_importance,interactions,diagnostics};
    } finally { a.free(); }
}
export function normalizeLoss(values:Float64Array,baselines:Float64Array):Float64Array {
    if(values.length!==baselines.length||values.length<1) throw new Error("values and baselines must have the same nonempty length");
    const a=new Arena();try {
        const x=a.alloc(values.byteLength),b=a.alloc(baselines.byteLength),out=a.alloc(values.byteLength);
        a.m.HEAPF64.set(values,x/8);a.m.HEAPF64.set(baselines,b/8);
        checkStatus(a.m.ccall("n4m_component_normalize_loss_v1","number",["number","number","i64","number"],[x,b,BigInt(values.length),out]) as number);
        return a.m.HEAPF64.slice(out/8,out/8+values.length);
    } finally {a.free();}
}
