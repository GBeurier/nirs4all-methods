"""Compare multiple-testing adjustments with the published R implementation."""

from __future__ import annotations

import ctypes as ct
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.cross_binding.qualification_scenarios import geometric_scales
from benchmarks.cross_binding.qualify_predict import digest, store_array, timing
from benchmarks.cross_binding.replay_evidence import read_output, replay

ADJUSTMENTS = {
    "diagnostics.bh_adjust": ("adjust_pvalues", "BH", "n4m_stats_bh_adjust"),
    "diagnostics.holm_adjust": ("adjust", "holm", "n4m_preflight_holm_adjust"),
}
PROFILE = "r_p_adjust_v1"
R_VERSION = "4.3.3"
RTOL = 4 * np.finfo(np.float64).eps
REFERENCE = {
    "symbol": "stats::p.adjust",
    "language": "R",
    "version": R_VERSION,
    "versions": {"R": R_VERSION, "stats": R_VERSION},
}


def probabilities() -> dict[str, np.ndarray]:
    """Cases cover FDR order restoration, tied ranks and a broad normal range."""
    rng = np.random.Generator(np.random.PCG64(490103))
    return {
        "singleton": np.array([0.75]),
        "unordered-ties": np.array([0.04, 0.01, 0.03, 0.01, 1.0, 0.0, 0.04]),
        "shuffled-uniform-127": rng.uniform(size=127),
        "shuffled-log-128": rng.permutation(geometric_scales("p-adjust", 128)),
    }


def observe_adjustment(pvalues, mode, rscript="Rscript"):
    """Execute the stock R adjustment and return versions, timing samples and values."""
    completed = subprocess.run(
        [rscript, "--vanilla", "-e", _R_P_ADJUST, mode],
        input="\n".join(format(value, ".17g") for value in pvalues),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    versions, samples, *values = completed.stdout.splitlines()
    return versions, list(map(float, samples.split())), np.asarray(values, dtype=np.float64)


def adjustment_results(out: Path) -> list[dict]:
    """Measure fit-free native calls and R stats::p.adjust on the exact same vectors."""
    from n4m import Context, version
    from n4m._ffi import lib
    from n4m._types import Status

    revision = ct.string_at(lib.n4m_get_git_revision()).decode()
    binary = digest(Path(lib._name).read_bytes())
    rows = []
    for method, (operation, mode, symbol) in ADJUSTMENTS.items():
        native_fn = getattr(lib, symbol)
        for name, pvalues in probabilities().items():
            identifier = f"{PROFILE}/{mode}/{name}"
            result = {
                "method": method,
                "operation": operation,
                "profile_id": PROFILE,
                "source_kind": "independent_reference",
                "scenario": {
                    "id": identifier,
                    "parameters": {"method": mode},
                    "inputs": {"pvalues": store_array(out, pvalues)},
                },
                "operands": {},
                "comparisons": [],
            }
            rows.append(result)
            try:
                versions, sample_ms, expected = observe_adjustment(pvalues, mode)
                if versions != f"{R_VERSION} {R_VERSION}":
                    raise ValueError(
                        f"Expected R and stats {R_VERSION}, got {versions}"
                    )
                result["operands"]["r_stats"] = {
                    **REFERENCE,
                    "status": "measured",
                    "output": store_array(out, expected),
                    "timing": timing(
                        sample_ms,
                        "R stats::p.adjust; batches of 2000 calls, reported per call",
                    ),
                }

                output = np.empty_like(pvalues)
                c_input = pvalues.ctypes.data_as(ct.POINTER(ct.c_double))
                c_output = output.ctypes.data_as(ct.POINTER(ct.c_double))
                elapsed = []
                with Context() as context:
                    for _ in range(6):
                        started = perf_counter_ns()
                        status = native_fn(
                            context.handle, c_input, pvalues.size, c_output
                        )
                        elapsed.append((perf_counter_ns() - started) / 1e6)
                        if status != Status.OK:
                            raise ValueError(f"{symbol} returned {Status(status).name}")
                result["operands"]["python_c_abi"] = {
                    "symbol": symbol,
                    "language": "Python",
                    "version": version(),
                    "runtime_version": platform.python_version(),
                    "status": "measured",
                    "library_revision": revision,
                    "native_library_sha256": binary,
                    "timing": timing(
                        elapsed, "Python C ABI adjustment call; output buffer reused"
                    ),
                    "output": store_array(out, output),
                }
                edge = {
                    "left": "python_c_abi",
                    "right": "r_stats",
                    "metric": "elementwise_allclose",
                    "atol": 0.0,
                    "rtol": float(RTOL),
                    "status": "unverified",
                }
                measured = replay(out, result, edge)
                result["status"] = measured["status"]
                result["comparisons"].append(
                    {
                        **edge,
                        "status": measured["status"],
                        "max_absolute_delta": measured["max_absolute_delta"],
                    }
                )
            except subprocess.CalledProcessError as exc:
                result.update(
                    status="execution_error", reason=exc.stderr.strip() or str(exc)
                )
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                result.update(status="execution_error", reason=str(exc))
    return rows


def adjustment_issues(
    root: Path, rows: list[dict], revision: str, portable_sha: str | None
) -> list[str]:
    """Recompute results and require each declared mode and input family once."""
    expected_cases = {
        (method, f"{PROFILE}/{mode}/{name}"): p
        for method, (_, mode, _) in ADJUSTMENTS.items()
        for name, p in probabilities().items()
    }
    errors = []
    seen = set()
    for row in rows:
        if row.get("profile_id") != PROFILE:
            continue
        key = (row["method"], row["scenario"]["id"])
        try:
            if key in seen or key not in expected_cases:
                raise ValueError("unexpected or duplicate adjustment scenario")
            seen.add(key)
            operation, mode, symbol = ADJUSTMENTS[row["method"]]
            native = row["operands"]["python_c_abi"]
            reference = row["operands"]["r_stats"]
            if (
                row["operation"] != operation
                or row["scenario"]["parameters"] != {"method": mode}
                or not portable_sha
                or native["native_library_sha256"] != portable_sha
                or native["library_revision"] != revision
                or native["symbol"] != symbol
                or native["status"] != "measured"
                or reference["status"] != "measured"
                or any(reference[k] != v for k, v in REFERENCE.items())
            ):
                raise ValueError(
                    "adjustment configuration, endpoint, or release build mismatch"
                )
            actual_inputs = read_output(root, row["scenario"]["inputs"]["pvalues"])
            if not np.array_equal(actual_inputs, expected_cases[key]):
                raise ValueError(
                    "adjustment probabilities differ from the declared generator"
                )
            (edge,) = row["comparisons"]
            if (
                edge["left"] != "python_c_abi"
                or edge["right"] != "r_stats"
                or edge["metric"] != "elementwise_allclose"
                or edge["atol"] != 0.0
                or edge["rtol"] != RTOL
                or replay(root, row, edge)["status"] != "pass"
                or row["status"] != "pass"
            ):
                raise ValueError("adjustment comparison failed")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{key[0]}/{key[1]}: {exc}")
    errors.extend(
        f"{method}/{scenario}: missing adjustment scenario"
        for method, scenario in sorted(expected_cases.keys() - seen)
    )
    return errors


_R_P_ADJUST = """
args <- commandArgs(trailingOnly = TRUE)
cat(paste(getRversion(), packageVersion("stats")), "\\n", sep="")
p <- scan(file("stdin"), quiet=TRUE)
adjust <- function() stats::p.adjust(p, method=args[1])
samples <- replicate(6, {
    t <- proc.time()[["elapsed"]]
    for (i in seq_len(2000L)) adjust()
    (proc.time()[["elapsed"]] - t) / 2
})
cat(paste(samples, collapse=" "), "\\n", sep="")
writeLines(format(adjust(), digits=17, scientific=TRUE))
"""
