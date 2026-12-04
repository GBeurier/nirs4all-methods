# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run a diagnostic cluster through standalone C++, a live reference and every host binding.

Every scenario executes, in this run and on the same inputs:

- the standalone C++ operand: the frozen ``n4m_spectral_estimator_probe`` for
  the live diagnostic procedures and ``n4m_standalone_role_runner`` for
  ``model_selection.normalize_loss``, both linked to the candidate libn4m;
- the live independent reference declared by ``diagnostic_live_cases`` or,
  for supplementary scenarios, scikit-learn (none for the original
  normalize-loss ratio, which keeps a closed-form fixture witness);
- the six default host bindings: Python (in process), R (installed package),
  Octave (``n4m`` package MEX built against the candidate), npm / WASM, and
  the Rust crate linked and dynamically loaded. The npm route stages the WASM of
  the default ``emscripten`` preset, as ``npm run stage:wasm`` does.

The live-spectral scenarios are regenerated from ``diagnostic_live_cases`` and
their input digests are checked against the frozen live-spectral archive, so
the host results attach to the published C++ scenarios. Hosts receive one
case file with binary64 values and int64 labels as hexadecimal bit patterns
(R receives labels in decimal and holds them as binary64, as an R caller
does) and print their outputs as bit patterns. A host that refuses an input is
recorded with its message; it is never counted as agreement.

    python -m benchmarks.cross_binding.run_matched_diagnostic_hosts \
        --out DIR --methods-source TREE --library LIB --probe PROBE --runner RUNNER \
        --archive LIVE_SPECTRAL_DIR --r-library DIR --reference-r ENV --node NODE

    python -m benchmarks.cross_binding.run_matched_diagnostic_hosts --verify DIR
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).with_name("qualification_drivers")
ARTIFACT = "matched-diagnostic-hosts-v1.json"
SCHEMA = "nirs4all-methods.matched-diagnostic-hosts.v1"
NORMALIZE = "model_selection.normalize_loss"
ARI = "diagnostics.adjusted_rand_index"
METHODS = (
    ARI,
    "diagnostics.bh_adjust",
    "diagnostics.holm_adjust",
    "diagnostics.cluster_jaccard_matrix",
    "diagnostics.group_means",
    NORMALIZE,
    "diagnostics.linear_sum_assignment",
    "diagnostics.regression_scores",
    "diagnostics.factor_association_exact",
    "diagnostics.correlation_test",
    "diagnostics.energy_distance",
    "diagnostics.permdisp",
    "diagnostics.permanova",
    "diagnostics.pca_monitor",
    "diagnostics.variance_components",
    "diagnostics.explain.linear_shap",
)
ROUTES = ("python", "r", "octave", "js_wasm", "rust_linked", "rust_dynamic")
NATIVE = "native_c_abi"
REFERENCE = "live_reference"
SUPPLEMENT_SEED = 20261204


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(out: Path, array: np.ndarray) -> dict:
    stream = io.BytesIO()
    np.save(stream, np.ascontiguousarray(array, dtype="<f8"), allow_pickle=False)
    raw = stream.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    path = out / "arrays" / f"{digest}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(raw)
    return {"sha256": digest, "path": f"arrays/{digest}.npy", "shape": list(array.shape)}


def load(root: Path, ref: dict) -> np.ndarray:
    raw = (root / ref["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"Array digest mismatch: {ref['path']}")
    return np.load(root / ref["path"], allow_pickle=False)


def hex_f64(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


def hex_i64(value: int) -> str:
    return struct.pack(">q", int(value)).hex()


def from_hex(values: list[str]) -> np.ndarray:
    return np.array([struct.unpack(">d", bytes.fromhex(v))[0] for v in values], dtype=float)


def git(tree: Path, *command: str) -> str:
    return subprocess.check_output(["git", "-C", str(tree), *command], text=True).strip()


def run_logged(out: Path, name: str, command: list[str], env: dict, cwd: Path | None = None,
               timeout: int = 900) -> dict:
    """Run one command, keep stdout/stderr, and return its receipt."""
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    started = time.time()
    result = subprocess.run(command, cwd=cwd or REPO, env=env, capture_output=True, text=True,
                            timeout=timeout, check=False)
    (logs / f"{name}.log").write_text(result.stdout)
    (logs / f"{name}.stderr.log").write_text(result.stderr)
    return {
        "name": name, "command": command, "cwd": str(cwd or REPO), "exit": result.returncode,
        "seconds": round(time.time() - started, 3),
        "stdout": {"path": f"logs/{name}.log", "sha256": sha256(logs / f"{name}.log")},
        "stderr": {"path": f"logs/{name}.stderr.log", "sha256": sha256(logs / f"{name}.stderr.log")},
    }


def compare(left: np.ndarray, right: np.ndarray, rtol: float, atol: float) -> dict:
    """Elementwise |left - right| <= atol + rtol * |right|, with matching NaN positions."""
    if left.shape != right.shape:
        return {"shape_match": False, "pass": False, "left_shape": list(left.shape),
                "right_shape": list(right.shape)}
    a, b = left.astype(float), right.astype(float)
    nan_match = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    finite = ~(np.isnan(a) | np.isnan(b))
    delta = np.abs(a[finite] - b[finite])
    max_abs = float(delta.max()) if delta.size else 0.0
    scale = np.abs(b[finite])
    rel = delta / np.where(scale > 0, scale, 1.0)
    return {
        "shape_match": True, "nan_positions_match": nan_match,
        "bitwise_identical": bool(nan_match and np.array_equal(a.view("<u8")[finite], b.view("<u8")[finite])),
        "max_abs": max_abs, "max_rel": float(rel.max()) if rel.size else 0.0,
        "values": int(a.size), "rtol": rtol, "atol": atol,
        "pass": bool(nan_match and np.all(delta <= atol + rtol * scale)),
    }


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def live_scenarios() -> list[dict]:
    """Regenerate the selected live-spectral scenarios.

    The case generator rebinds local names after each ``yield``, so each
    reference is evaluated before the generator advances, as the live-spectral
    collector does.
    """
    from benchmarks.cross_binding import diagnostic_live_cases
    from benchmarks.cross_binding.spectral_live_evidence import Case

    return [scenario_from_live(case) for case in diagnostic_live_cases.cases(Case) if case.method in METHODS]


def supplementary_cases() -> list[dict]:
    """Scenarios the live-spectral cohort lacks: R-representable ARI labels and normalize-loss."""
    from sklearn.metrics import adjusted_rand_score

    fixture = json.loads((REPO / "parity/fixtures/diagnostic_statistics_v1.json").read_text())
    rng = np.random.default_rng(SUPPLEMENT_SEED)
    partitions = [(p["a"], p["b"]) for p in fixture["partitions"]]
    pool = np.array([-(2**53), -7, 0, 11, 2**53])
    partitions.append((rng.choice(pool, 37).tolist(), rng.choice(pool[:4], 37).tolist()))
    cases = []
    for index, (a, b) in enumerate(partitions):
        cases.append({
            "id": f"matched-hosts/{ARI}/binary64-labels-{index}", "method": ARI,
            "x": np.arange(len(a), dtype=float)[:, None], "params": {"labels_a": a, "labels_b": b},
            "reference": lambda a=a, b=b: np.array([[adjusted_rand_score(a, b)]]),
            "reference_symbol": "sklearn.metrics.adjusted_rand_score", "packages": ("scikit-learn",),
            "rtol": 0.0, "atol": 1e-15,
            "description": "Labels within [-2^53, 2^53], representable in every host",
        })
    loss = fixture["normalize_loss"]
    magnitudes = 10.0 ** rng.uniform(-30, 30, 23)
    vectors = [
        ("fixture", np.array(loss["losses"], float), np.array(loss["baselines"], float),
         np.array(loss["expected"], float)[:, None]),
        ("wide-magnitude", np.abs(rng.standard_t(3, 23)) * magnitudes,
         (0.5 + rng.uniform(size=23)) * magnitudes[::-1], None),
        ("overflow-refusal", np.array([1e308]), np.array([1e-308]), None),
    ]
    for name, values, baselines, witness in vectors:
        cases.append({
            "id": f"matched-hosts/{NORMALIZE}/{name}", "method": NORMALIZE,
            "values": values, "baselines": baselines, "witness": witness,
            "expected_refusal": name == "overflow-refusal", "rtol": 0.0, "atol": 0.0,
            "description": {
                "fixture": "diagnostic_statistics_v1 closed-form ratios",
                "wide-magnitude": f"Seed {SUPPLEMENT_SEED}: Student-t losses over 60 decades",
                "overflow-refusal": "Ratio overflows binary64; every route must refuse",
            }[name],
        })
    return cases


def scenario_from_live(case) -> dict:
    expected = np.atleast_2d(np.asarray(case.reference(), float))
    return {
        "id": f"live-spectral/{case.method}/diagnostic/{case.variant}", "method": case.method,
        "x": case.x, "params": dict(case.params), "target": case.target, "target_domain": case.target_domain,
        "reference": lambda expected=expected: expected, "reference_symbol": case.symbol, "packages": case.packages,
        "rtol": case.rtol, "atol": case.atol, "seed": case.seed, "live_spectral": case,
    }


def host_case(s: dict) -> dict:
    """Wire form shared by R, Octave, npm / WASM and Rust."""
    entry = {"id": s["id"], "method": s["method"]}
    if "x" in s:
        x = np.asarray(s["x"], float)
        entry["x"] = {"rows": x.shape[0], "cols": x.shape[1], "data": [hex_f64(v) for v in x.ravel()]}
    params = s.get("params", {})
    for key in ("labels_a", "labels_b"):
        if key in params:
            entry[key] = [hex_i64(v) for v in params[key]]
            entry[f"{key}_decimal"] = [str(int(v)) for v in params[key]]
    for key in ("clusters_a", "clusters_b", "n_groups", "max_arrangements", "permutations",
                "max_components", "n_folds"):
        if key in params:
            entry[key] = int(params[key])
    for key in ("maximize", "categorical"):
        if key in params:
            entry[key] = bool(params[key])
    if "scheme" in params:
        entry["scheme"] = params["scheme"]
    for key in ("codes", "groups", "strata", "feature_group"):
        if key in params:
            entry[key] = [hex_i64(v) for v in params[key]]
            entry[f"{key}_decimal"] = [str(int(v)) for v in params[key]]
    if "seed" in params:  # unsigned 64-bit permutation seed
        entry["seed_hex"] = struct.pack(">Q", int(params["seed"])).hex()
        entry["seed_decimal"] = str(int(params["seed"]))
    if s["method"] == "diagnostics.correlation_test":
        entry["correlation"] = params["method"]
    if s["method"] == "diagnostics.explain.linear_shap":
        # The Python binding receives the background column means; every host receives the same vector.
        coefficients = np.asarray(s["target"], float)
        entry["coefficients"] = {"rows": coefficients.shape[0], "cols": coefficients.shape[1],
                                 "data": [hex_f64(v) for v in coefficients.ravel()]}
        entry["reference"] = [hex_f64(v) for v in np.asarray(s["target_domain"], float).mean(axis=0)]
        entry["intercept"] = [hex_f64(v) for v in params["intercept"]]
    if "alpha" in params:
        entry["alpha"] = [hex_f64(params["alpha"])]
    if s.get("target_domain") is not None:
        monitored = np.asarray(s["target_domain"], float)
        entry["monitored"] = {"rows": monitored.shape[0], "cols": monitored.shape[1],
                              "data": [hex_f64(v) for v in monitored.ravel()]}
    if s.get("target") is not None:
        entry["target"] = [hex_f64(v) for v in np.asarray(s["target"], float).ravel()]
    for key in ("values", "baselines"):
        if key in s:
            entry[key] = [hex_f64(v) for v in s[key]]
    return entry


# ---------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------
def run_native(s: dict, probe: Path, library: Path, identity: dict, env: dict,
               runner_responses: dict) -> dict:
    if s["method"] == NORMALIZE:
        response = runner_responses[s["id"]]
        if response["status"] == "ok":
            return {"status": "ok", "output": np.asarray(response["outputs"]["normalized"], float)[:, None],
                    "symbol": "n4m_component_normalize_loss_v1", "executable": "n4m_standalone_role_runner"}
        return {"status": "refused", "message": response.get("message"),
                "abi_status": response.get("abi_status"), "symbol": "n4m_component_normalize_loss_v1",
                "executable": "n4m_standalone_role_runner"}
    from benchmarks.cross_binding import spectral_estimator_probe as native_probe

    values, _ = native_probe.probe_transform(
        probe, library, identity["git_revision"], identity["version"], s["method"], s["params"],
        s["x"], s["x"], s.get("target"), None, False, None, target_domain=s.get("target_domain"), env=env)
    return {"status": "ok", "output": np.asarray(values, float),
            "symbol": native_probe.DIAGNOSTIC_SYMBOLS[s["method"]],
            "executable": "n4m_spectral_estimator_probe"}


def run_python(s: dict) -> dict:
    try:
        if s["method"] == NORMALIZE:
            from n4m.component_analysis import normalize_loss

            return {"status": "ok", "output": np.asarray(normalize_loss(s["values"], s["baselines"]))[:, None]}
        from benchmarks.cross_binding import diagnostic_live_cases

        output = diagnostic_live_cases.binding(s["method"], s["x"], s.get("target"), s["params"],
                                              s.get("target_domain"), s["x"])
        return {"status": "ok", "output": np.atleast_2d(np.asarray(output, float))}
    except Exception as error:  # noqa: BLE001 - a refusal is a recorded outcome
        return {"status": "refused", "message": f"{type(error).__name__}: {error}"}


def parse_host(stdout: str) -> tuple[dict, list[str]]:
    results, runtime = {}, []
    for line in stdout.splitlines():
        fields = line.split("\t")
        if fields[0] == "N4M_MATCHED":
            _, case_id, rows, cols, data = fields
            values = from_hex(data.split(",")) if data else np.empty(0)
            results[case_id] = {"status": "ok", "output": values.reshape(int(rows), int(cols))}
        elif fields[0] == "N4M_REFUSED":
            results[fields[1]] = {"status": "refused", "message": fields[2] if len(fields) > 2 else ""}
        elif fields[0] == "N4M_MATCHED_RUNTIME":
            runtime = fields[2:]  # after the marker and the route name
    return results, runtime


# ---------------------------------------------------------------------------
# Host builds
# ---------------------------------------------------------------------------
def build_octave(out: Path, args, env: dict, commands: list) -> Path:
    package = out / "octave-package"
    package.mkdir()
    archive = subprocess.run(["git", "-C", str(args.methods_source), "archive",
                              f"{args.revision}:bindings/matlab"], capture_output=True, check=True)
    subprocess.run(["tar", "-xf", "-", "-C", str(package)], input=archive.stdout, check=True)
    commands.append(run_logged(out, "build-octave-mex", [
        "octave-cli", "--no-gui", "--quiet", "--norc", "--eval",
        "build_mex({'n4m_diagnostic_statistics_mex'});"], env, cwd=package))
    if commands[-1]["exit"]:
        raise SystemExit("Octave MEX build failed; see logs/build-octave-mex.stderr.log")
    return package


def stage_wasm(out: Path, args) -> Path:
    """Stage the compiled JS API with the WASM of the requested preset, as ``npm run stage:wasm`` does."""
    dist = out / "js-dist"
    shutil.copytree(args.methods_source / "bindings/js/dist", dist,
                    ignore=shutil.ignore_patterns("n4m.js", "n4m.wasm"))
    for name in ("n4m.js", "n4m.wasm"):
        shutil.copyfile(args.methods_source / "build" / args.wasm_preset / "bindings/js" / name, dist / name)
    return dist


def build_rust(out: Path, args, env: dict, commands: list) -> dict[str, Path]:
    crate = out / "rust-driver"
    crate.mkdir()
    template = (DRIVERS / "matched_diagnostics_rust/Cargo.toml.in").read_text()
    (crate / "Cargo.toml").write_text(template.replace(
        "@METHODS_RUST@", json.dumps(str(args.methods_source / "bindings/rust/n4m"))))
    shutil.copyfile(DRIVERS / "matched_diagnostics_rust/main.rs", crate / "main.rs")
    binaries = {}
    for route, feature in (("rust_linked", "linked"), ("rust_dynamic", "dynamic")):
        target = out / f"rust-target-{feature}"
        build_env = {**env, "CARGO_TARGET_DIR": str(target), "CARGO_BUILD_JOBS": "2"}
        commands.append(run_logged(out, f"build-{route}", [
            args.cargo, "build", "--offline", "--release", "--features", feature], build_env, cwd=crate))
        if commands[-1]["exit"]:
            raise SystemExit(f"Rust {feature} build failed; see logs/build-{route}.stderr.log")
        binaries[route] = target / "release/qualify-matched-diagnostics-rust"
    return binaries


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def library_identity(library: Path) -> dict:
    handle = ctypes.CDLL(str(library))
    for name in ("n4m_get_git_revision", "n4m_get_version_string"):
        getattr(handle, name).restype = ctypes.c_char_p
    return {"path": str(library), "sha256": sha256(library),
            "git_revision": handle.n4m_get_git_revision().decode(),
            "version": handle.n4m_get_version_string().decode()}


def archive_index(archive: Path) -> tuple[dict, dict]:
    data = json.loads((archive / "live-spectral-v1.json").read_text())
    header = {k: v for k, v in data.items() if not isinstance(v, (list, dict))}
    return header, {cell["scenario"]["id"]: cell for cell in data["cells"]}


def run(args) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    library = args.library.resolve()
    identity = library_identity(library)
    if args.revision and identity["git_revision"] != args.revision:
        raise SystemExit(f"{library} reports revision {identity['git_revision']}")
    if args.library_sha256 and identity["sha256"] != args.library_sha256:
        raise SystemExit(f"{library} has digest {identity['sha256']}")
    source_head = git(args.methods_source, "rev-parse", "HEAD")
    source_dirty = git(args.methods_source, "status", "--porcelain")
    if source_head != identity["git_revision"] or source_dirty:
        raise SystemExit("Host build source must be the clean candidate revision")
    lib_dir = str(library.parent)
    reference_r = args.reference_r.resolve()
    env = {
        **os.environ,
        "N4M_LIB_PATH": str(library), "N4M_LIBRARY_PATH": str(library), "N4M_LIB_DIR": lib_dir,
        "N4M_RUNTIME_RPATH": lib_dir, "N4M_INCLUDE_DIR": str(args.methods_source / "cpp/include"),
        "N4M_GENERATED_DIR": str(library.parents[2] / "generated"),
        "LD_LIBRARY_PATH": f"{lib_dir}:{reference_r / 'lib'}", "R_LIBS": str(args.r_library.resolve()),
        "OCTAVE_HOME": str(reference_r), "CC": "/usr/bin/gcc", "CXX": "/usr/bin/g++",
        "PATH": f"{reference_r / 'bin'}:{Path(args.node).parent}:{Path(args.cargo).parent}:{os.environ['PATH']}",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    # The in-process Python binding loads the candidate through the same variable.
    os.environ["N4M_LIB_PATH"] = str(library)
    commands: list[dict] = []
    octave_package = build_octave(out, args, env, commands)
    rust = build_rust(out, args, env, commands)
    js_dist = stage_wasm(out, args)
    env["OCTAVE_PATH"] = str(octave_package)

    header, archived = archive_index(args.archive)
    scenarios = live_scenarios() + supplementary_cases()

    # Standalone C++ normalize-loss requests go through the role runner in one process.
    requests = [{"id": s["id"], "op": "normalize_loss", "values": s["values"].tolist(),
                 "baselines": s["baselines"].tolist()} for s in scenarios if s["method"] == NORMALIZE]
    (out / "runner-requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
    with open(out / "runner-requests.jsonl") as stdin:
        result = subprocess.run([str(args.runner)], stdin=stdin, capture_output=True, text=True, env=env, check=False)
    (out / "logs").mkdir(exist_ok=True)
    (out / "logs/standalone-runner.log").write_text(result.stdout)
    commands.append({"name": "standalone-runner", "command": [str(args.runner)], "stdin": "runner-requests.jsonl",
                     "exit": result.returncode, "stdout": {"path": "logs/standalone-runner.log",
                                                           "sha256": sha256(out / "logs/standalone-runner.log")}})
    runner_lines = [json.loads(line) for line in result.stdout.splitlines()]
    runner_identity = runner_lines[0]["identity"]
    runner_responses = {line["id"]: line for line in runner_lines[1:]}

    (out / "host-cases.json").write_text(json.dumps({"cases": [host_case(s) for s in scenarios]}, indent=1))
    cases_path = str(out / "host-cases.json")
    host_commands = {
        "r": ["Rscript", "--vanilla", str(DRIVERS / "matched_diagnostics.R"), cases_path],
        "octave": ["octave-cli", "--quiet", "--norc", "--eval",
                   f"addpath('{DRIVERS}'); matched_diagnostics('{cases_path}');"],
        "js_wasm": [args.node, str(DRIVERS / "matched_diagnostics.mjs"),
                    str(js_dist / "index.js"), cases_path],
        "rust_linked": [str(rust["rust_linked"]), cases_path],
        "rust_dynamic": [str(rust["rust_dynamic"]), cases_path],
    }
    host_results, host_runtime = {}, {}
    for route, command in host_commands.items():
        receipt = run_logged(out, f"host-{route}", command, env)
        commands.append(receipt)
        stdout = (out / receipt["stdout"]["path"]).read_text()
        host_results[route], host_runtime[route] = parse_host(stdout)
        if receipt["exit"]:
            host_runtime[route] = ["exit", receipt["exit"]]

    cells, scenario_rows = [], []
    for s in scenarios:
        native = run_native(s, args.probe, library, identity, env, runner_responses)
        python = run_python(s)
        expected_refusal = s.get("expected_refusal", False)
        row = {"id": s["id"], "method": s["method"], "description": s.get("description"),
               "tolerance": {"rtol": s["rtol"], "atol": s["atol"]}, "expected_refusal": expected_refusal,
               "native": {k: v for k, v in native.items() if k != "output"}}
        inputs = {}
        if "x" in s:
            inputs["X"] = store(out, np.asarray(s["x"], float))
            row["parameters"] = s["params"]
        if s.get("target") is not None:
            inputs["y"] = store(out, np.asarray(s["target"], float))
        if s.get("target_domain") is not None:
            inputs["X_target"] = store(out, np.asarray(s["target_domain"], float))
        for key in ("values", "baselines"):
            if key in s:
                inputs[key] = store(out, s[key])
        row["inputs"] = inputs
        if "live_spectral" in s:
            published = archived.get(s["id"])
            row["live_spectral_archive"] = {
                "scenario_present": published is not None,
                # Every archived operand input (X, y, X_target) has the same bytes here.
                "input_sha256_match": bool(published) and all(
                    key in inputs and ref["sha256"] == inputs[key]["sha256"]
                    for key, ref in published["scenario"]["inputs"].items()),
                "parameters_match": bool(published and published["scenario"]["parameters"] == s["params"]),
            }
        if native["status"] == "ok":
            row["native"]["output"] = store(out, native["output"])
            if "live_spectral" in s:
                row["live_spectral_archive"]["fresh_native_output_identical"] = bool(
                    published and published["operands"]["native_c_abi"]["output"]["sha256"] == row["native"]["output"]["sha256"])
        reference = None
        if s.get("reference") is not None:
            reference = np.atleast_2d(np.asarray(s["reference"](), float))
            row["reference"] = {"symbol": s["reference_symbol"], "packages": {
                p: package_version(p) for p in s["packages"]},
                "language": "Python", "version": platform.python_version(), "output": store(out, reference)}
        elif s.get("witness") is not None:
            reference = s["witness"]
            row["reference"] = {"symbol": "closed-form fixture witness (original method)", "kind": "analytic_witness",
                                "output": store(out, reference)}
        if reference is not None and native["status"] == "ok":
            row["native_vs_reference"] = compare(native["output"], reference, s["rtol"], s["atol"])
        scenario_rows.append(row)
        results = {"python": python, **{route: host_results[route].get(s["id"], {"status": "missing"})
                                         for route in host_commands}}
        for route in ROUTES:
            result = results[route]
            cell = {"scenario_id": s["id"], "method": s["method"], "route": route, "status": result["status"]}
            if result["status"] == "ok":
                cell["output"] = store(out, result["output"])
                if native["status"] == "ok":
                    cell["vs_native"] = compare(result["output"], native["output"], s["rtol"], s["atol"])
                if reference is not None:
                    cell["vs_reference"] = compare(result["output"], reference, s["rtol"], s["atol"])
            else:
                cell["message"] = result.get("message")
            cell["outcome"] = outcome(cell, native, expected_refusal)
            cells.append(cell)

    tools = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "r": subprocess.run(["Rscript", "--version"], env=env, capture_output=True, text=True, check=False).stderr.strip(),
        "octave": subprocess.run(["octave-cli", "--version"], env=env, capture_output=True, text=True, check=False).stdout.splitlines()[0],
        "node": subprocess.run([args.node, "--version"], capture_output=True, text=True, check=False).stdout.strip(),
        "cargo": subprocess.run([args.cargo, "--version"], capture_output=True, text=True, check=False).stdout.strip(),
    }
    receipt = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate": identity,
        "host_source": {"path": str(args.methods_source), "revision": source_head, "clean": not source_dirty},
        "driver_source": {"revision": git(REPO, "rev-parse", "HEAD"),
                          "dirty": bool(git(REPO, "status", "--porcelain", "--", "benchmarks/cross_binding")),
                          "files": {str(p.relative_to(REPO)): sha256(p) for p in (
                              Path(__file__), DRIVERS / "matched_diagnostics.R", DRIVERS / "matched_diagnostics.m",
                              DRIVERS / "matched_diagnostics.mjs", DRIVERS / "matched_diagnostics_rust/main.rs",
                              REPO / "benchmarks/cross_binding/diagnostic_live_cases.py")}},
        "standalone_cpp": {
            "probe": {"path": str(args.probe), "sha256": sha256(args.probe),
                      "source": "benchmarks/cross_binding/spectral_estimator_probe.cpp"},
            "runner": {"path": str(args.runner), "sha256": sha256(args.runner), "identity": runner_identity,
                       "source": "benchmarks/cross_binding/standalone_role_runner.cpp"},
        },
        "live_spectral_archive": {"path": str(args.archive / "live-spectral-v1.json"),
                                  "sha256": sha256(args.archive / "live-spectral-v1.json"), **header},
        "host_runtimes": {route: values for route, values in host_runtime.items()},
        "host_artifacts": {
            "r_package": {"library": str(args.r_library)},
            "octave_mex": {"path": str(octave_package / "+n4m/n4m_diagnostic_statistics_mex.mex"),
                           "sha256": sha256(octave_package / "+n4m/n4m_diagnostic_statistics_mex.mex")},
            "js_wasm": {"preset": args.wasm_preset, "path": str(js_dist / "n4m.wasm"),
                        "sha256": sha256(js_dist / "n4m.wasm"),
                        "source": str(args.methods_source / "build" / args.wasm_preset / "bindings/js/n4m.wasm")},
            **{route: {"path": str(path), "sha256": sha256(path)} for route, path in rust.items()},
        },
        "tools": tools,
        "python_binding": {"module": __import__("n4m").__file__},
        "commands": commands,
        "scenarios": scenario_rows,
        "cells": cells,
    }
    receipt["identity_checks"] = identity_checks(receipt, library)
    receipt["summary"] = summarize(receipt)
    (out / ARTIFACT).write_text(json.dumps(receipt, indent=1, allow_nan=True) + "\n")
    print(json.dumps(receipt["summary"], indent=1))
    return 0 if receipt["summary"]["errors"] == [] else 1


def outcome(cell: dict, native: dict, expected_refusal: bool) -> str:
    if expected_refusal:
        return "refusal_matched" if cell["status"] == "refused" and native["status"] == "refused" else "fail"
    if cell["status"] == "refused":
        return "route_refused"
    if cell["status"] != "ok" or native["status"] != "ok":
        return "fail"
    checks = [cell["vs_native"]["pass"]] + ([cell["vs_reference"]["pass"]] if "vs_reference" in cell else [])
    return "pass" if all(checks) else "fail"


def identity_checks(receipt: dict, library: Path) -> dict:
    """Each host must have loaded the candidate library image (WASM: same revision)."""
    expected = receipt["candidate"]["sha256"]
    checks = {}
    runtimes = receipt["host_runtimes"]

    def same(path: str) -> bool:
        return bool(path) and Path(path).exists() and sha256(Path(path).resolve()) == expected

    r_so = runtimes.get("r", [""])[0]
    if r_so:
        ldd = subprocess.run(["ldd", r_so], capture_output=True, text=True, check=False,
                             env={**os.environ, "LD_LIBRARY_PATH": str(library.parent)}).stdout
        linked = [line.split("=>")[1].split("(")[0].strip() for line in ldd.splitlines() if "libn4m" in line]
        checks["r"] = bool(linked) and all(same(p) for p in linked)
    mex = runtimes.get("octave", [""])[0]
    if mex:
        ldd = subprocess.run(["ldd", mex], capture_output=True, text=True, check=False,
                             env={**os.environ, "LD_LIBRARY_PATH": str(library.parent)}).stdout
        linked = [line.split("=>")[1].split("(")[0].strip() for line in ldd.splitlines() if "libn4m" in line]
        checks["octave"] = bool(linked) and all(same(p) for p in linked)
    for route in ("rust_linked", "rust_dynamic"):
        mapped = [p for p in runtimes.get(route, [""])[0].split(",") if p]
        checks[route] = bool(mapped) and all(same(p) for p in mapped)
    js = runtimes.get("js_wasm", [])
    checks["js_wasm"] = len(js) > 1 and js[1] == receipt["candidate"]["git_revision"]
    maps = Path("/proc/self/maps").read_text()
    mapped = sorted({line.split()[-1] for line in maps.splitlines() if "libn4m" in line})
    checks["python"] = bool(mapped) and all(same(p) for p in mapped)
    return checks


def summarize(receipt: dict) -> dict:
    errors = []
    for route, ok in receipt["identity_checks"].items():
        if not ok:
            errors.append(f"{route}: host did not load the candidate runtime")
    for command in receipt["commands"]:
        if command["exit"]:
            errors.append(f"{command['name']}: exit {command['exit']}")
    for row in receipt["scenarios"]:
        if "live_spectral_archive" in row and not all(row["live_spectral_archive"].values()):
            errors.append(f"{row['id']}: differs from the frozen live-spectral scenario")
        if row["expected_refusal"]:
            if row["native"]["status"] != "refused":
                errors.append(f"{row['id']}: standalone C++ accepted an input that must be refused")
        elif row["native"]["status"] != "ok":
            errors.append(f"{row['id']}: standalone C++ failed")
        elif "native_vs_reference" in row and not row["native_vs_reference"]["pass"]:
            errors.append(f"{row['id']}: standalone C++ outside reference tolerance")
    by_method: dict = {}
    for cell in receipt["cells"]:
        if cell["outcome"] == "fail":
            errors.append(f"{cell['scenario_id']} {cell['route']}: {cell['status']}")
        entry = by_method.setdefault(cell["method"], {}).setdefault(cell["route"], {
            "pass": 0, "refusal_matched": 0, "route_refused": 0, "fail": 0, "max_abs_vs_native": 0.0,
            "max_abs_vs_reference": None, "all_bitwise_identical_to_native": True})
        entry[cell["outcome"]] += 1
        if "vs_native" in cell:
            entry["max_abs_vs_native"] = max(entry["max_abs_vs_native"], cell["vs_native"].get("max_abs", np.inf))
            entry["all_bitwise_identical_to_native"] &= cell["vs_native"].get("bitwise_identical", False)
        if "vs_reference" in cell:
            entry["max_abs_vs_reference"] = max(entry["max_abs_vs_reference"] or 0.0, cell["vs_reference"].get("max_abs", np.inf))
    for routes in by_method.values():
        for entry in routes.values():
            entry["status"] = ("fail" if entry["fail"] else "pass" if entry["pass"] else "route_limit")
    return {"scenarios": len(receipt["scenarios"]), "cells": len(receipt["cells"]),
            "methods": by_method, "errors": errors}


# ---------------------------------------------------------------------------
# Verification from the sealed arrays alone
# ---------------------------------------------------------------------------
def verification_errors(root: Path, receipt: dict) -> list[str]:
    if receipt["schema"] != SCHEMA:
        raise ValueError("Unexpected diagnostic evidence schema")
    errors = []
    for command in receipt["commands"]:
        for key in ("stdout", "stderr"):
            if key in command and sha256(root / command[key]["path"]) != command[key]["sha256"]:
                errors.append(f"{command['name']}: {key} log digest differs")
    rows = {row["id"]: row for row in receipt["scenarios"]}
    expected_cells = {(identifier, route) for identifier in rows for route in ROUTES}
    actual_cells = {(cell["scenario_id"], cell["route"]) for cell in receipt["cells"]}
    if len(rows) != len(receipt["scenarios"]) or len(actual_cells) != len(receipt["cells"]) or actual_cells != expected_cells:
        errors.append("Diagnostic cases and binding routes are incomplete or duplicated")
    for row in receipt["scenarios"]:
        for ref in row["inputs"].values():
            load(root, ref)
        if "native_vs_reference" in row:
            again = compare(load(root, row["native"]["output"]), load(root, row["reference"]["output"]),
                            row["tolerance"]["rtol"], row["tolerance"]["atol"])
            if again != row["native_vs_reference"]:
                errors.append(f"{row['id']}: native-vs-reference recomputation differs")
    for cell in receipt["cells"]:
        row = rows[cell["scenario_id"]]
        tol = row["tolerance"]
        if "vs_native" in cell:
            again = compare(load(root, cell["output"]), load(root, row["native"]["output"]), tol["rtol"], tol["atol"])
            if again != cell["vs_native"]:
                errors.append(f"{cell['scenario_id']} {cell['route']}: vs-native recomputation differs")
        if "vs_reference" in cell:
            again = compare(load(root, cell["output"]), load(root, row["reference"]["output"]), tol["rtol"], tol["atol"])
            if again != cell["vs_reference"]:
                errors.append(f"{cell['scenario_id']} {cell['route']}: vs-reference recomputation differs")
        native = row["native"]
        if outcome(cell, native, row["expected_refusal"]) != cell["outcome"]:
            errors.append(f"{cell['scenario_id']} {cell['route']}: outcome differs")
    errors += receipt["summary"]["errors"]
    return errors


def verify(root: Path) -> int:
    receipt = json.loads((root / ARTIFACT).read_text())
    errors = verification_errors(root, receipt)
    print(json.dumps({"verified": not errors, "errors": errors[:20], "cells": len(receipt["cells"])}, indent=1))
    return 0 if not errors else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--methods-source", type=Path, help="clean candidate source tree for host builds")
    parser.add_argument("--library", type=Path, help="candidate libn4m.so")
    parser.add_argument("--revision")
    parser.add_argument("--library-sha256")
    parser.add_argument("--probe", type=Path, help="n4m_spectral_estimator_probe linked to the candidate")
    parser.add_argument("--runner", type=Path, help="n4m_standalone_role_runner linked to the candidate")
    parser.add_argument("--archive", type=Path, help="directory of the frozen live-spectral-v1.json")
    parser.add_argument("--r-library", type=Path, help="R library holding the installed n4m package")
    parser.add_argument("--reference-r", type=Path, help="conda prefix providing R and octave-cli")
    parser.add_argument("--wasm-preset", default="emscripten",
                        help="CMake preset whose WASM is staged for npm (the package default is emscripten)")
    parser.add_argument("--node", default="node")
    parser.add_argument("--cargo", default="cargo")
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify.resolve())
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
