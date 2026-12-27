// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The choice of the preprocessing for a second instrument (n4m_transfer_choice_* of
// n4m/domain_adaptation.h). The native session holds the search and the score. The caller applies
// the steps, which can be any transformation.

import { Context } from "./context.js";
import { Arena, checkIntegers, checkMatrix, readI64, seedValue } from "./explain.js";
import { checkStatus, getModule, makeMatrixView } from "./ffi.js";
import { MethodResult } from "./methodResult.js";
import { N4mError, Status, type Matrix } from "./types.js";

export interface TransferChoiceOptions {
    /** Components of the measures (default 10). */
    nComponents?: number;
    /** Rounds of the search: the number of candidates in the longest chain (default 1). */
    depth?: number;
    /** Number of candidates that make longer chains (default 5). */
    keep?: number;
    /** uint64 (default 0): a bigint for the values above Number.MAX_SAFE_INTEGER. */
    seed?: number | bigint;
    /** Default 0.4. */
    centroidWeight?: number;
    /** Default 0.3. */
    covarianceWeight?: number;
    /** Default 0.2. */
    spreadWeight?: number;
    /** Default 0.1. */
    evrWeight?: number;
}

/** One estimator of the default candidates, with the parameters that differ from its defaults. */
export interface TransferCandidate {
    method_id: string;
    params: Record<string, number | string>;
}

export interface RankedChain {
    /** The steps, by the numbers of the caller. */
    steps: number[];
    score: number;
    /** By name. Only centroid_distance, covariance_similarity, spread_distance and evr_source make the score. */
    measures: Record<string, number>;
}

export interface TransferRanking {
    /** From the best to the worst. The chain without a step is always there. */
    chains: RankedChain[];
    /** Measures of the spectra without a step. */
    rawMeasures: Record<string, number>;
}

// n4m_transfer_choice_options_v1_t: uint64 struct_size @0, then 8 bytes for each field.
const INTEGERS = { nComponents: 8, depth: 16, keep: 24 } as const;
const SEED = 32;
const WEIGHTS = { centroidWeight: 40, covarianceWeight: 48, spreadWeight: 56, evrWeight: 64 } as const;
const OPTIONS_SIZE = 72;

function writeOptions(arena: Arena, options: TransferChoiceOptions): number {
    const m = getModule();
    const ptr = arena.alloc(OPTIONS_SIZE);
    checkStatus(m.ccall("n4m_transfer_choice_options_init_v1", "number", ["number"], [ptr]) as number);
    const view = new DataView(m.HEAPU8.buffer);
    for (const [name, value] of Object.entries(options)) {
        if (value === undefined) continue;
        if (name === "seed") {
            view.setBigUint64(ptr + SEED, seedValue(value), true);
        } else if (name in INTEGERS) {
            checkIntegers(name, [value], 1);
            view.setBigInt64(ptr + INTEGERS[name as keyof typeof INTEGERS], BigInt(value), true);
        } else if (name in WEIGHTS) {
            view.setFloat64(ptr + WEIGHTS[name as keyof typeof WEIGHTS], value, true);
        } else {
            throw new Error(`unknown transfer choice option ${name}`);
        }
    }
    return ptr;
}

/** Calls `use` with the views of the two matrices. */
function withViews<T>(source: Matrix, target: Matrix, use: (source: number, target: number) => T): T {
    checkMatrix("source", source);
    checkMatrix("target", target);
    const first = makeMatrixView(source.data, source.rows, source.cols);
    try {
        const second = makeMatrixView(target.data, target.rows, target.cols);
        try {
            return use(first.viewPtr, second.viewPtr);
        } finally {
            second.free();
        }
    } finally {
        first.free();
    }
}

function readResult(ctx: Context, call: (out: number) => number): Map<string, unknown> {
    const arena = new Arena();
    let result: MethodResult | null = null;
    try {
        const out = arena.alloc(4);
        checkStatus(call(out), ctx.handle);
        result = new MethodResult(getModule().getValue(out, "i32"));
        return new Map(result.entries().map(entry => [entry.name, entry.value]));
    } finally {
        result?.destroy();
        arena.free();
    }
}

/** The 18 default candidates, one estimator each. */
export function transferChoiceDefaultCandidates(): TransferCandidate[] {
    const ctx = Context.create();
    try {
        const result = readResult(ctx, out => getModule().ccall("n4m_transfer_choice_default_candidates_v1",
            "number", ["number", "number"], [ctx.handle, out]) as number);
        return (result.get("candidates") as string[]).map(text => JSON.parse(text) as TransferCandidate);
    } finally {
        ctx.destroy();
    }
}

/**
 * The native search. Until next() gives null, apply the chain that it gives, fitted on the source
 * rows, and submit the spectra of both instruments, or leaveOut() when a step fails.
 */
export class TransferChoiceSession {
    private readonly ctx: Context;
    private handle = 0;

    /** A candidate is a list of steps, each a number >= 0 of the caller: equal numbers are the same step. */
    constructor(source: Matrix, target: Matrix, candidates: ReadonlyArray<ArrayLike<number>>,
                options: TransferChoiceOptions = {}) {
        const steps: number[] = [], offsets = [0];
        for (const candidate of candidates) {
            checkIntegers("candidates", candidate, candidate.length);
            for (let i = 0; i < candidate.length; i += 1) steps.push(candidate[i]!);
            offsets.push(steps.length);
        }
        const m = getModule();
        const arena = new Arena();
        this.ctx = Context.create();
        try {
            withViews(source, target, (a, b) => {
                const out = arena.alloc(4);
                checkStatus(m.ccall("n4m_transfer_choice_create_v1", "number",
                    ["number", "number", "number", "number", "number", "i64", "number", "number"],
                    [this.ctx.handle, a, b, arena.int64(steps), arena.int64(offsets), BigInt(candidates.length),
                     writeOptions(arena, options), out]) as number, this.ctx.handle);
                this.handle = m.getValue(out, "i32");
            });
        } catch (error) {
            this.ctx.destroy();
            throw error;
        } finally {
            arena.free();
        }
    }

    private get native(): number {
        if (this.handle === 0) throw new Error("the transfer choice session was destroyed");
        return this.handle;
    }

    /** The chain to apply and its round, 1 for the candidates. null when the search is complete. */
    next(): { steps: number[]; round: number } | null {
        const m = getModule();
        const arena = new Arena();
        try {
            const steps = arena.alloc(4), count = arena.alloc(8), round = arena.alloc(8);
            checkStatus(m.ccall("n4m_transfer_choice_next_v1", "number",
                ["number", "number", "number", "number", "number"],
                [this.ctx.handle, this.native, steps, count, round]) as number, this.ctx.handle);
            const size = readI64(count);
            if (size === 0) return null;
            const view = new BigInt64Array(m.HEAPU8.buffer, m.getValue(steps, "i32") >>> 0, size);
            return { steps: Array.from(view, Number), round: readI64(round) };
        } finally {
            arena.free();
        }
    }

    /** The spectra of the two instruments after the chain. An N4mError with the status
     *  ERR_NUMERICAL_FAILURE says that the chain has no score: it is left out and the search goes on. */
    submit(source: Matrix, target: Matrix): void {
        withViews(source, target, (a, b) => checkStatus(getModule().ccall("n4m_transfer_choice_submit_v1", "number",
            ["number", "number", "number", "number"], [this.ctx.handle, this.native, a, b]) as number,
            this.ctx.handle));
    }

    /** Goes on without the chain. */
    leaveOut(): void {
        checkStatus(getModule().ccall("n4m_transfer_choice_leave_out_v1", "number", ["number", "number"],
            [this.ctx.handle, this.native]) as number, this.ctx.handle);
    }

    result(): TransferRanking {
        const entries = readResult(this.ctx, out => getModule().ccall("n4m_transfer_choice_result_v1", "number",
            ["number", "number", "number"], [this.ctx.handle, this.native, out]) as number);
        const names = entries.get("measure_names") as string[];
        const measures = (table: Matrix, row: number) => Object.fromEntries(
            names.map((name, column) => [name, table.data[row * table.cols + column]!]));
        const steps = entries.get("chain_steps") as BigInt64Array;
        const offsets = Array.from(entries.get("chain_offsets") as BigInt64Array, Number);
        const table = entries.get("measures") as Matrix;
        return {
            chains: Array.from((entries.get("scores") as Matrix).data, (score, row) => ({
                steps: Array.from(steps.subarray(offsets[row], offsets[row + 1]), Number),
                score, measures: measures(table, row),
            })),
            rawMeasures: measures(entries.get("raw_measures") as Matrix, 0),
        };
    }

    /** Free the native session. Safe to call several times. */
    destroy(): void {
        if (this.handle === 0) return;
        getModule().ccall("n4m_transfer_choice_destroy", null, ["number"], [this.handle]);
        this.handle = 0;
        this.ctx.destroy();
    }
}

/**
 * Rank the chains of steps that bring the rows of `target`, from a second instrument, close to those
 * of `source`. `apply` fits the steps of a chain on the source rows and returns both sides after them.
 * Its error leaves the chain out. `leftOut` has the candidates that failed, with the reason: a longer
 * chain that fails is not there.
 */
export function transferChoice(input: {
    source: Matrix; target: Matrix; candidates: ReadonlyArray<ArrayLike<number>>; options?: TransferChoiceOptions;
    apply: (steps: number[]) => { source: Matrix; target: Matrix };
}): TransferRanking & { leftOut: { steps: number[]; reason: string }[] } {
    const session = new TransferChoiceSession(input.source, input.target, input.candidates, input.options);
    const leftOut: { steps: number[]; reason: string }[] = [];
    try {
        for (let chain = session.next(); chain !== null; chain = session.next()) {
            let reason: string | null = null;
            let made: { source: Matrix; target: Matrix } | null = null;
            try {
                made = input.apply(chain.steps);
            } catch (error) {
                reason = error instanceof Error ? error.message : String(error);
                session.leaveOut();
            }
            if (made !== null) {
                try {
                    session.submit(made.source, made.target);
                } catch (error) {
                    if (!(error instanceof N4mError) || error.status !== Status.ERR_NUMERICAL_FAILURE) throw error;
                    reason = error.message;
                }
            }
            if (reason !== null && chain.round === 1) leftOut.push({ steps: chain.steps, reason });
        }
        return { ...session.result(), leftOut };
    } finally {
        session.destroy();
    }
}
