// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import { checkStatus, getModule, makeMatrixView, omittedValue } from "./ffi.js";
import type { HighLeverageFilterParams, SpectralQualityFilterParams } from "./estimatorRolesGenerated.js";
import type { Matrix } from "./types.js";

export type CompositeFilterSpec =
    | ({kind: "leverage"} & HighLeverageFilterParams)
    | ({kind: "quality"} & SpectralQualityFilterParams);

export interface CompositeFilterResult {
    keep: boolean[];
    nSamples: number;
    nKept: number;
    nExcluded: number;
    exclusionRate: number;
}

interface NativeComposite {
    handle: number;
    children: {handle: number; destroy: string}[];
}

function destroyComposite(state: NativeComposite): void {
    const m = getModule();
    if (state.handle) {
        m.ccall("n4m_outlier_detection_composite_destroy", null, ["number"], [state.handle]);
    }
    for (const {handle, destroy} of state.children) {
        m.ccall(destroy, null, ["number"], [handle]);
    }
}

/** A fitted composition of native outlier filters. Release it with dispose(). */
export class CompositeFilter {
    private state?: NativeComposite;
    private readonly filters: CompositeFilterSpec[];

    constructor(private readonly mode: "any" | "all", filters: readonly CompositeFilterSpec[]) {
        if (mode !== "any" && mode !== "all") throw new Error("Unknown composite exclusion mode");
        this.filters = filters.map(filter => ({...filter}));
    }

    /** Fit the leverage filters on calibration rows and replace the old state on success. */
    fit(train: Matrix): this {
        const m = getModule();
        const state: NativeComposite = {handle: 0, children: []};
        let trainView: ReturnType<typeof makeMatrixView> | undefined;
        const leverage = (name: string) => omittedValue("filters.high_leverage", name);
        const quality = (name: string) => omittedValue("filters.spectral_quality", name);
        const slot = m._malloc(4);
        if (!slot) throw new Error("Composite handle allocation failed");
        const call = (name: string, args: number[]) =>
            checkStatus(m.ccall<number>(name, "number", args.map(() => "number"), args));
        const create = (name: string, args: number[]) => {
            call(name, [slot, ...args]);
            return m.HEAP32[slot / 4]!;
        };
        try {
            state.handle = create("n4m_outlier_detection_composite_create", [Number(this.mode === "all")]);
            for (const filter of this.filters) {
                if (filter.kind === "leverage") {
                    const method = filter.method ?? (leverage("method") === 1 ? "pca" : "hat");
                    const components = filter.n_components ?? leverage("n_components");
                    if ((method !== "hat" && method !== "pca") || !Number.isInteger(components) ||
                        components < -0x80000000 || components > 0x7fffffff) {
                        throw new Error("Invalid leverage method or component count");
                    }
                    const threshold = filter.absolute_threshold;
                    const handle = create("n4m_outlier_detection_high_leverage_create", [
                        Number(method === "pca"), filter.threshold_multiplier ?? leverage("threshold_multiplier"),
                        Number(threshold !== undefined), threshold ?? 0, components,
                        Number(filter.center ?? leverage("center")),
                    ]);
                    state.children.push({handle, destroy: "n4m_outlier_detection_high_leverage_destroy"});
                    trainView ??= makeMatrixView(train.data, train.rows, train.cols);
                    call("n4m_outlier_detection_high_leverage_fit", [handle, trainView.viewPtr]);
                    call("n4m_outlier_detection_composite_add_leverage", [state.handle, handle]);
                } else if (filter.kind === "quality") {
                    const max = filter.max_value, min = filter.min_value;
                    const handle = create("n4m_outlier_detection_spectral_quality_create", [
                        filter.max_nan_ratio ?? quality("max_nan_ratio"),
                        filter.max_zero_ratio ?? quality("max_zero_ratio"),
                        filter.min_variance ?? quality("min_variance"),
                        Number(max !== undefined), max ?? 0, Number(min !== undefined), min ?? 0,
                        Number(filter.check_inf ?? quality("check_inf")),
                    ]);
                    state.children.push({handle, destroy: "n4m_outlier_detection_spectral_quality_destroy"});
                    call("n4m_outlier_detection_composite_add_quality", [state.handle, handle]);
                } else {
                    throw new Error("Unknown composite member filter");
                }
            }
        } catch (error) {
            destroyComposite(state);
            throw error;
        } finally {
            trainView?.free();
            m._free(slot);
        }
        this.dispose();
        this.state = state;
        return this;
    }

    apply(input: Matrix): CompositeFilterResult {
        if (!this.state) throw new Error("Composite filter must be fitted before apply");
        const m = getModule();
        const view = makeMatrixView(input.data, input.rows, input.cols);
        let mask = 0, stats = 0;
        try {
            mask = m._malloc(Math.max(1, input.rows));
            stats = m._malloc(32);
            if (!mask || !stats) throw new Error("Composite output allocation failed");
            checkStatus(m.ccall<number>("n4m_outlier_detection_composite_apply", "number",
                ["number", "number", "number", "number"], [this.state.handle, view.viewPtr, mask, stats]));
            const data = new DataView(m.HEAPU8.buffer);
            return {
                keep: Array.from(m.HEAPU8.subarray(mask, mask + input.rows), value => value !== 0),
                nSamples: Number(data.getBigInt64(stats, true)),
                nKept: Number(data.getBigInt64(stats + 8, true)),
                nExcluded: Number(data.getBigInt64(stats + 16, true)),
                exclusionRate: data.getFloat64(stats + 24, true),
            };
        } finally {
            if (mask) m._free(mask);
            if (stats) m._free(stats);
            view.free();
        }
    }

    dispose(): void {
        if (this.state) {
            destroyComposite(this.state);
            this.state = undefined;
        }
    }
}
