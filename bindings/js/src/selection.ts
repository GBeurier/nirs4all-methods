// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import { methodClass, NativeEstimator, type ParamValue } from "./estimatorRoles.js";
import "./estimatorRolesGenerated.js";
import { LEGACY_SELECTORS, type LegacySelectorSpec } from "./legacySelectorsGenerated.js";
import { Matrix } from "./types.js";

/**
 * Portable `*_select` names of the historical selector C entry points. Each
 * fits its catalog selector role (legacySelectorsGenerated.ts, generated from
 * the catalog and the public header).
 */
export const selectorMethods = Object.freeze(Object.keys(LEGACY_SELECTORS));

/**
 * A portable argument as the role parameter value: integers, booleans (0/1
 * accepted), finite numbers and numeric arrays keep their type; an enum takes
 * its label or the integer code of the entry point (position in its choices).
 */
function portableValue(name: string, type: string, choices: readonly string[] | undefined,
                       value: unknown): ParamValue {
    if (type === "bool") {
        if (typeof value === "boolean") return value;
        if (value === 0 || value === 1) return value === 1;
        throw new TypeError(`${name} must be boolean.`);
    }
    if (type === "enum") {
        if (typeof value === "number" && Number.isInteger(value) && value >= 0 &&
            value < choices!.length) {
            return choices![value]!;
        }
        if (typeof value === "string" && choices!.includes(value)) return value;
        throw new RangeError(`${name} must be one of ${choices!.join(", ")} or its integer code.`);
    }
    if (type === "int") {
        if (typeof value !== "number" || !Number.isSafeInteger(value)) {
            throw new TypeError(`${name} must be an integer.`);
        }
        return value;
    }
    if (type === "double") {
        if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError(`${name} must be finite numeric.`);
        }
        return value;
    }
    if (!Array.isArray(value) || value.length === 0 ||
        !value.every((v) => typeof v === "number" && Number.isFinite(v))) {
        throw new TypeError(`${name} must be a non-empty finite numeric array.`);
    }
    return value as number[];
}

/** Catalog role id and parameters of a portable selector call. */
function roleParams(method: string, spec: LegacySelectorSpec, X: Matrix, nComponents: number,
                    methodParams: Record<string, unknown>,
                    paramTypes: Readonly<Record<string, string>>): Record<string, ParamValue> {
    for (const key of Object.keys(methodParams)) {
        if (!Object.prototype.hasOwnProperty.call(spec.arguments, key)) {
            throw new TypeError(`Unsupported ${method} parameter '${key}'.`);
        }
    }
    const missing = spec.required.filter((name) => methodParams[name] === undefined);
    if (missing.length) throw new TypeError(`${method} requires explicit ${missing.join(", ")}.`);
    const params: Record<string, ParamValue> = {};
    for (const [name, value] of Object.entries(methodParams)) {
        if (value === undefined) continue;
        const param = spec.arguments[name]!;
        params[param] = portableValue(name, paramTypes[param]!, spec.choices[param], value);
    }
    if (spec.components) params.n_components = nComponents;
    if (spec.plan) {
        if (X.rows < 4) throw new RangeError("Selector validation plan requires at least 4 training rows.");
        params.cv = Math.min(3, Math.floor(X.rows / 2));
    }
    return params;
}

/**
 * Fit the catalog selector role of a portable `*_select` name and return its
 * ranked zero-based selected columns. `methodParams` holds the entry point's
 * arguments; omitted ones take the role defaults, except those without a
 * published default (top-k, some stochastic seeds), which are required.
 * `nComponents` sets the role's component count where the entry point took
 * one. Entry points with an internal-CV plan use min(3, rows / 2) folds.
 */
export function selectVariables(method: string, X: Matrix, Y: Matrix,
                                nComponents: number = 2,
                                methodParams: Record<string, unknown> = {}): BigInt64Array {
    if (!Object.prototype.hasOwnProperty.call(LEGACY_SELECTORS, method)) {
        throw new RangeError(`Unsupported selector '${method}'.`);
    }
    if (!methodParams || typeof methodParams !== "object" || Array.isArray(methodParams)) {
        throw new TypeError("Selector methodParams must be a mapping.");
    }
    if (!Number.isInteger(nComponents) || nComponents < 1) {
        throw new RangeError("Selector nComponents must be a positive integer.");
    }
    const spec = LEGACY_SELECTORS[method]!;
    const estimator = new (methodClass(spec.methodId))() as NativeEstimator & {
        selectedIndices(): number[];
    };
    estimator.params = roleParams(method, spec, X, nComponents, methodParams,
        estimator.paramTypes);
    try {
        return BigInt64Array.from(estimator.fit(X, Y).selectedIndices(), (i) => BigInt(i));
    } finally {
        estimator.dispose();
    }
}

/** Native SPA (the authors' spa.m with the elimination of Galvao et al. 2008)
 * scored by leave-one-out cross-validation; mMax 0 selects min(N - 2, K). */
export function selectSpa(X: Matrix, Y: Matrix, mMin: number = 1, mMax: number = 0,
                          autoscaling: boolean = false, elimination: boolean = true): BigInt64Array {
    return selectVariables("spa_select", X, Y, 1,
        { m_min: mMin, m_max: mMax, autoscaling, elimination });
}
