// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { checkStatus, getModule, omittedValue } from "./ffi.js";
import type { Matrix } from "./types.js";

export interface SpectralEncodingOptions {
    kind: "lvse" | "gcu";
    width?: number;
    rank?: number;
    overlap?: number;
    standardize?: boolean;
    snv?: boolean;
    maxIter?: number;
    tolerance?: number;
}

/** Fitted native LVSE/GCU. Call dispose() to release its WASM handle. */
export class SpectralEncoder {
    private ptr = 0;
    private features = 0;
    private outputs = 0;

    constructor(options: SpectralEncodingOptions) {
        if (options.kind !== "lvse" && options.kind !== "gcu") throw new Error("Unknown encoder kind");
        const omitted = (name: string) => omittedValue("preprocessing.feature_selection.spectral_encoding", name);
        const width = options.width ?? omitted("width");
        const rank = options.rank ?? omitted("rank");
        const iterations = options.maxIter ?? omitted("max_iter");
        for (const v of [width, rank, iterations]) {
            if (!Number.isInteger(v) || v < 1 || v > 2147483647) throw new Error("Invalid encoder integer parameter");
        }
        const m = getModule(), out = m._malloc(4);
        try {
            checkStatus(m.ccall("n4m_decomposition_spectral_create", "number",
                Array(9).fill("number"), [options.kind === "lvse" ? 0 : 1, width, rank,
                    options.overlap ?? omitted("overlap"), Number(options.standardize ?? omitted("standardize")),
                    Number(options.snv ?? omitted("snv")), iterations,
                    options.tolerance ?? omitted("tol"), out]) as number);
            this.ptr = m.HEAP32[out / 4]!;
        } finally { m._free(out); }
    }

    private check(X: Matrix): void {
        if (!this.ptr) throw new Error("Encoder is disposed");
        if (!Number.isInteger(X.rows) || !Number.isInteger(X.cols) || X.rows < 1 || X.cols < 1
            || X.rows > 2147483647 || X.cols > 2147483647 || X.data.length !== X.rows * X.cols)
            throw new Error("Invalid spectral matrix dimensions");
    }

    fit(X: Matrix): this {
        this.check(X);
        const m = getModule(), xp = m._malloc(X.data.length * 8), count = m._malloc(8);
        try {
            m.HEAPF64.set(X.data, xp / 8);
            checkStatus(m.ccall("n4m_wasm_spectral_fit", "number", Array(4).fill("number"),
                [this.ptr, xp, X.rows, X.cols]) as number);
            checkStatus(m.ccall("n4m_decomposition_spectral_output_cols", "number", ["number", "number"],
                [this.ptr, count]) as number);
            const view = new DataView(m.HEAPU8.buffer);
            this.outputs = Number(view.getBigInt64(count, true));
            this.features = X.cols;
            return this;
        } finally { m._free(xp); m._free(count); }
    }

    transform(X: Matrix): Matrix {
        this.check(X);
        if (!this.outputs || X.cols !== this.features) throw new Error("Unfitted encoder or feature mismatch");
        const m = getModule(), xp = m._malloc(X.data.length * 8), out = m._malloc(X.rows * this.outputs * 8);
        try {
            m.HEAPF64.set(X.data, xp / 8);
            checkStatus(m.ccall("n4m_wasm_spectral_transform", "number", Array(6).fill("number"),
                [this.ptr, xp, X.rows, X.cols, out, this.outputs]) as number);
            return { data: Float64Array.from(m.HEAPF64.subarray(out / 8, out / 8 + X.rows * this.outputs)),
                rows: X.rows, cols: this.outputs };
        } finally { m._free(xp); m._free(out); }
    }

    /** LVSE without SNV: transform(X) = X @ operator.T + offset. */
    exportAffine(): { operator: Matrix; offset: Float64Array } {
        if (!this.ptr || !this.outputs) throw new Error("Encoder is not fitted");
        const m = getModule(), size = this.outputs * this.features;
        const op = m._malloc(size * 8), offset = m._malloc(this.outputs * 8);
        try {
            checkStatus(m.ccall("n4m_wasm_spectral_affine", "number", Array(5).fill("number"),
                [this.ptr, op, offset, this.features, this.outputs]) as number);
            return { operator: { data: Float64Array.from(m.HEAPF64.subarray(op / 8, op / 8 + size)),
                rows: this.outputs, cols: this.features },
                offset: Float64Array.from(m.HEAPF64.subarray(offset / 8, offset / 8 + this.outputs)) };
        } finally { m._free(op); m._free(offset); }
    }

    dispose(): void {
        if (this.ptr) {
            getModule().ccall("n4m_decomposition_spectral_destroy", null, ["number"], [this.ptr]);
            this.ptr = 0;
        }
    }
}
