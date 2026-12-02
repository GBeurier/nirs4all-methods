#!/usr/bin/env python3
"""Check each requested binding/cell against the native public C ABI runner.

Missing optional runtimes are reported explicitly. A missing required runtime,
invalid output, missing evidence, or diverging comparison fails the gate.
The separate holdout suite compares native and installed Python results to
an independent sklearn reference.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# (backend, driver script, language label, tier). Raw tier per language: the
# most fundamental "does this binding call the ABI correctly" check. Python's
# idiomatic tier is already gated bit-exact against raw by
# test_donor_binding_specs.py (raw <-> idiomatic), so it is not duplicated here.
BINDINGS = [
    ("python_tier1", "bench_python_tier1.py", "Python", "raw"),
    ("r_tier1", "bench_r_tier1.R", "R", "raw"),
    ("matlab_tier1", "bench_matlab_tier1.m", "Octave", "raw"),
]

# Bindings that exist but have no parity driver in this harness yet. They are
# reported, not gated here, and must point to their real external coverage.
UNWIRED = {
    "js-wasm": (
        "covered by cross-binding-parity.yml::js-wasm; this harness still needs "
        "a scripts/bench_js.* driver + a BINDINGS entry"
    )
}

# Tiny, cross-language-safe cell set. `pls` and `pcr` are the two methods the
# R `r_pls` reference path also covers, need no x_target/labels sidecars, and
# run in milliseconds. Small n/p keeps cold R/Octave startup the dominant cost.
CELLS = [
    ("pls", 60, 30, 3),
    ("pcr", 60, 30, 3),
]

SEED_BASE = 20240517
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def select_bindings(languages: list[str] | None = None) -> list[tuple[str, str, str, str]]:
    """Return the wired bindings selected for this gate invocation."""
    if languages is None:
        return BINDINGS
    wanted = {lang.lower() for lang in languages}
    return [binding for binding in BINDINGS if binding[2].lower() in wanted]


@dataclass
class Verdict:
    backend: str
    language: str
    tier: str
    cell: str
    status: str
    rmse_rel: float | None
    note: str


def _absent(reason: str) -> bool:
    """A driver/toolchain-absence reason (→ SKIP) vs a real failure (→ FAIL).

    Only the two exact `run_backend` absence reasons qualify: the bench script
    file is missing, or the interpreter (Rscript/Octave) is not on PATH. Any
    other non-OK reason (package not installed, fit error, timeout, non-JSON
    output) is a real FAIL — it must not be silently skipped.
    """
    r = reason.lower()
    return "script not found" in r or "command not found" in r


def evaluate_binding(rec: dict, cpp_pred: np.ndarray, tol: float):
    """Classify one binding record against the C++ baseline predictions.

    Returns (status, rmse_rel, note). Strictly enforces `rmse_rel <= tol`
    (no absolute-rmse escape — bindings calling the same libn4m must match
    relatively). Pure: no subprocess, no I/O beyond the predictions .npy the
    driver already wrote — so it is unit-testable.
    """
    from benchmarks.parity_timing._comparator import align_outputs, rms, rmse

    if not rec.get("ok"):
        reason = str(rec.get("reason", "unknown error"))
        return (SKIP if _absent(reason) else FAIL), None, reason
    pred_path = rec.get("predictions_path")
    if not pred_path or not Path(pred_path).exists():
        return FAIL, None, "ran but emitted no predictions"
    try:
        pred, ref = align_outputs(np.load(pred_path, allow_pickle=False), cpp_pred)
    except (OSError, ValueError) as exc:
        return FAIL, None, str(exc)
    abs_rmse = rmse(pred, ref)
    ref_rms = rms(ref)
    # Relative when the baseline has scale; fall back to absolute (still strict
    # against the same tol) only when the baseline is essentially zero.
    rmse_rel = abs_rmse / ref_rms if ref_rms > 0 else abs_rmse
    note = f"rmse_rel={rmse_rel:.2e} (tol {tol:.0e})"
    return (PASS if rmse_rel <= tol else FAIL), rmse_rel, note


def gate_exit_code(verdicts: list[Verdict], required_langs: list[str]) -> int:
    """0 iff no binding diverged AND every required language ran with all-PASS.

    A required language must appear in the verdicts and have *every* one of its
    cells PASS — a single SKIP or FAIL (or total absence) of a required
    language fails the gate. Non-required languages may SKIP freely.
    """
    if not verdicts or any(v.status == FAIL for v in verdicts):
        return 1
    by_lang: dict[str, list[str]] = {}
    for v in verdicts:
        by_lang.setdefault(v.language.lower(), []).append(v.status)
    for lang in {x.lower() for x in required_langs}:
        statuses = by_lang.get(lang, [])
        if not statuses or any(s != PASS for s in statuses):
            return 1
    return 0


def run_gate(lib_dir: str, build_key: str, native_binary: Path, tol: float, threads: int,
             timeout: int, required_langs: list[str],
             languages: list[str] | None = None) -> tuple[list[Verdict], int]:
    from benchmarks.cross_binding import orchestrator
    from benchmarks.cross_binding.qualify_predict import Scenario, native_run

    os.environ.setdefault("N4M_R_ENV_NOWARN", "1")
    orchestrator.LIBP4A_BUILDS[build_key] = lib_dir

    verdicts: list[Verdict] = []
    for algo, n, p, nc in CELLS:
        cell = f"{algo} {n}x{p}"
        csv = orchestrator.gen_dataset_csv(n, p, SEED_BASE)
        data = np.loadtxt(csv, skiprows=1, delimiter=",")
        x, y = data[:, :p], data[:, p:]
        scenario = Scenario(cell, algo, n, p, y.shape[1], nc, "normal", SEED_BASE)
        cpp_pred, info = native_run(native_binary, scenario,
                                    {"x_train": x, "y_train": y, "x_eval": x}, 1)
        for name, script, lang, tier in select_bindings(languages):
            if cpp_pred is None:
                verdicts.append(Verdict(name, lang, tier, cell, FAIL, None,
                                        f"native baseline failed: {info['reason']}"))
                continue
            rec = orchestrator.run_backend(
                name, script, lang, tier, "pls4all_binding", algo, n, p, nc,
                1, threads, build_key, SEED_BASE, timeout)
            status, rmse_rel, note = evaluate_binding(rec, cpp_pred, tol)
            verdicts.append(Verdict(name, lang, tier, cell, status, rmse_rel, note))

    return verdicts, gate_exit_code(verdicts, required_langs)


def render(verdicts: list[Verdict], required_langs: list[str], code: int) -> str:
    icon = {PASS: "✅", FAIL: "❌", SKIP: "⚠️ "}
    lines = ["", "Cross-binding parity gate (binding vs C++ raw)", "=" * 60]
    for v in verdicts:
        rel = f"{v.rmse_rel:.2e}" if isinstance(v.rmse_rel, float) else "—"
        lines.append(f"{icon.get(v.status, '?')} {v.status:4} "
                     f"{v.backend:14} {v.cell:12} rmse_rel={rel:>9}  {v.note}")
    for lang, why in UNWIRED.items():
        lines.append(f"·   UNWIRED {lang:11} {why}")
    if required_langs:
        lines.append(f"required languages: {', '.join(required_langs)}")
    lines.append("=" * 60)
    lines.append("GATE PASS" if code == 0 else "GATE FAIL")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True,
                    help="directory containing the libn4m.so under test")
    ap.add_argument("--native", required=True, type=Path,
                    help="n4m_qualify_predict executable for the build under test")
    ap.add_argument("--build-key", default="ci",
                    help="orchestrator build label to bind --lib-dir to")
    ap.add_argument("--tol", type=float, default=1e-12,
                    help="rmse_rel tolerance (default 1e-12)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=300,
                    help="per-cell subprocess timeout (s)")
    ap.add_argument("--require", nargs="*", default=[],
                    help="languages that MUST run+pass (else gate fails)")
    ap.add_argument("--languages", nargs="+",
                    choices=sorted({binding[2].lower() for binding in BINDINGS}),
                    help="wired binding languages to run (default: all)")
    args = ap.parse_args(argv)

    lib_dir = str(Path(args.lib_dir).resolve())
    verdicts, code = run_gate(lib_dir, args.build_key, args.native.resolve(), args.tol, args.threads,
                              args.timeout, args.require, args.languages)
    print(render(verdicts, args.require, code))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
