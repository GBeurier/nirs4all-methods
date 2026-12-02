#!/usr/bin/env python3
"""Per-method parity tester for nirs4all-methods.

Runs a single method's pls4all implementation against its registry-declared
external reference(s) and prints the RMSE divergence at multiple dataset sizes.

Usage:
    PLS4ALL_LIB_PATH=/path/to/libn4m.so python per_method_parity.py <method_name> [--sizes NxP,...]

Examples:
    python per_method_parity.py pls
    python per_method_parity.py ridge_pls --sizes 100x50,500x500,500x2500
    python per_method_parity.py di_pls --reference ref_python_diplslib
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bindings/python/src"))

if "PLS4ALL_LIB_PATH" not in os.environ:
    default_lib = REPO / "build/dev-release/cpp/src/libn4m.so"
    if default_lib.exists():
        os.environ["PLS4ALL_LIB_PATH"] = str(default_lib)

from benchmarks.cross_binding.scripts.bench_registry_common import (  # noqa: E402
    adapted_params,
    benchmark_inputs,
)
from benchmarks.parity_timing._comparator import (  # noqa: E402
    reference_parity,
    selection_jaccard,
)
from benchmarks.parity_timing.registry import (  # noqa: E402
    get_method,
    iter_reference_factories,
    reference_id,
)


def _resolved_references_with_factories(method):
    """Like resolved_references_for_method, but keeps the factory callable."""
    out = []
    seen = set()
    for role, factory in iter_reference_factories(method):
        try:
            probe = factory(**method.cell_params)
        except Exception as exc:  # noqa: BLE001
            out.append({"id": f"<factory-error:{role}>", "factory": None,
                        "library": role, "language": role, "error": str(exc)})
            continue
        if probe is None:
            continue
        rid = reference_id(probe.library_name, probe.language)
        if rid in seen:
            continue
        seen.add(rid)
        out.append({
            "id": rid,
            "role": role,
            "factory": factory,
            "library": probe.library_name,
            "language": probe.language,
            "version": probe.library_version,
        })
    return out


def scenario_inputs(method, n: int, p: int, seed: int):
    """Use the benchmark input/sidecar conventions for the registry cell."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    y = (2.0 * x[:, min(2, p - 1)] - x[:, min(5, p - 1)]
         + 0.5 * x[:, min(8, p - 1)] + 0.05 * rng.standard_normal(n))
    params = adapted_params(method, n, p, int(method.cell_params.get("n_components", 3)),
                            registry_cell=True)
    y, extras = benchmark_inputs(method, x, y, params, seed)
    x_eval = rng.standard_normal((max(2, n // 4), p))
    return x, y, x_eval, params, extras


def call_pls4all(method, x, y, x_eval, params, extras) -> tuple[np.ndarray, bool]:
    import pls4all

    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        cfg.center_x = cfg.center_y = True
        cfg.scale_x = cfg.scale_y = False
        held_out = method.name in {"pls", "pcr"}
        params = dict(params, X_eval=x_eval) if held_out else params
        result = method.pls4all_fn(ctx, cfg, x, y, **params, **extras)
        try:
            if hasattr(result, "matrix"):
                return np.asarray(result.matrix(method.prediction_key),
                                  dtype=np.float64).copy(), held_out
            if isinstance(result, pls4all.Model):
                return np.asarray(result.predict(ctx, x_eval), dtype=np.float64), True
            if hasattr(result, "predict"):
                return np.asarray(result.predict(x_eval), dtype=np.float64), True
            if hasattr(result, "predictions") and method.prediction_key == "predictions":
                return np.asarray(result.predictions, dtype=np.float64), False
            return np.asarray(result, dtype=np.float64), False
        finally:
            if hasattr(result, "close"):
                result.close()


def call_reference(ref_factory, x, y, x_output, params, extras) -> np.ndarray:
    ref = ref_factory(**params)
    if ref is None:
        raise RuntimeError("reference factory returned no implementation")
    ref.fit(x, y, **extras)
    return np.asarray(ref.predict(x_output), dtype=np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("method", help="Method name as in registry")
    ap.add_argument("--sizes", default="100x50,500x500,500x2500",
                    help="Comma list of NxP pairs (default: 100x50,500x500,500x2500)")
    ap.add_argument("--seed", type=int, default=1_234_567_890,
                    help="Dataset seed (default matches orchestrator)")
    ap.add_argument("--reference", default=None,
                    help="If set, only run this reference id (e.g. ref_python_scikit_learn)")
    ap.add_argument("--tol", type=float,
                    help="Relative RMSE threshold (default: registry declaration)")
    ap.add_argument("--min-overlap", type=float, default=1.0,
                    help="Minimum Jaccard overlap for binary selector masks")
    args = ap.parse_args(argv)

    try:
        method = get_method(args.method)
    except KeyError:
        print(f"ERROR: unknown method '{args.method}'", file=sys.stderr)
        return 2

    refs = _resolved_references_with_factories(method)
    if args.reference:
        wanted = args.reference.removeprefix("ref_")
        refs = [r for r in refs if r["id"] == wanted]
    if not refs:
        all_refs = _resolved_references_with_factories(method)
        print(f"ERROR: no references resolved for '{args.method}' (try one of: "
              f"{[r['id'] for r in all_refs]})", file=sys.stderr)
        return 2

    tol = method.rmse_rel_tol if args.tol is None else args.tol
    if not np.isfinite(tol) or tol < 0:
        ap.error("--tol must be finite and nonnegative")
    if not 0 <= args.min_overlap <= 1:
        ap.error("--min-overlap must be within [0, 1]")
    try:
        sizes = [tuple(map(int, cell.lower().strip().split("x")))
                 for cell in args.sizes.split(",")]
        if any(n < 2 or p < 1 for n, p in sizes):
            raise ValueError
        if args.seed < 0:
            raise ValueError
    except ValueError:
        ap.error("sizes must be NxP pairs with N >= 2 and P >= 1, and seed must be nonnegative")

    print(f"\n=== {args.method} parity: seed={args.seed} tol={tol:.1e} ===")
    overall_pass = True
    for n, p in sizes:
        print(f"--- {n}x{p} ---")
        try:
            x, y, x_eval, params, extras = scenario_inputs(method, n, p, args.seed)
            preds, held_out = call_pls4all(method, x, y, x_eval, params, extras)
            print(f"  output={method.prediction_key} scope="
                  f"{'held-out' if held_out else 'fit output'} shape={preds.shape}")
        except Exception as exc:  # noqa: BLE001
            for ref in refs:
                print(f"  {ref['id']:32s} NATIVE_ERROR: {type(exc).__name__}: {exc}")
            overall_pass = False
            continue

        for ref in refs:
            ref_id = ref["id"]
            try:
                if ref["factory"] is None:
                    raise RuntimeError(ref["error"])
                started = time.perf_counter()
                expected = call_reference(ref["factory"], x, y, x_eval if held_out else x,
                                          params, extras)
                if method.prediction_key == "mask":
                    try:
                        overlap = selection_jaccard(preds, expected)
                    except ValueError as exc:
                        print(f"  {ref_id:32s} INVALID_OUTPUT: {exc}")
                        overall_pass = False
                        continue
                    passed = overlap >= args.min_overlap
                    status = "PASS" if passed else "DIVERGENCE"
                    print(f"  {ref_id:32s} {status} jaccard={overlap:.3f} "
                          f"minimum={args.min_overlap:.3f}")
                else:
                    compared = reference_parity(preds, expected, tolerance=tol)
                    passed = compared.ok
                    status = ("PASS" if passed else "INVALID_OUTPUT" if compared.note
                              else "DIVERGENCE")
                    print(f"  {ref_id:32s} {status} rmse_rel={compared.rmse_rel:.3e} "
                          f"rmse_abs={compared.rmse_abs:.3e} "
                          f"({time.perf_counter() - started:.2f}s) {compared.note}")
                overall_pass &= passed
            except Exception as exc:  # noqa: BLE001
                overall_pass = False
                status = "REQUIRED_RUNTIME_MISSING" if isinstance(exc, ImportError) else "ORACLE_ERROR"
                print(f"  {ref['id']:32s} {status}: {type(exc).__name__}: {exc}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
