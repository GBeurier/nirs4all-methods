# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Plan and run real Octave replays of a staged preview's own archived Python SDK spectra, without a matrix.

``plan`` selects the preview's cases exactly as the Rust, Core WASM and R archived routes do
(``run_archived_r_transforms.preview_sources``): the ``python-binding`` archive of each case holds one
``spectra`` output, is listed by ``index.json`` and by its method's comparison index at the same path,
and its SHA-256 equals the container digest of the receipt staged beside it. Indexed cases with another
output are withheld with their output names. It pins the Octave and DAG-ML environment by content and
writes one typed Octave cohort manifest per method, every case expecting ``observed``: the owner planner
and the Octave controller decide, the runner reports why, and only a sealed exact comparison counts.

``run`` executes the shards through the unchanged ``run_octave_dag_transform_cohort`` runner. The preview
is only read. A rerun keeps a shard only when its plan, manifest, command, harness sources, interpreter,
result-selecting environment variables and every result file still have the recorded digests; otherwise
it deletes the shard result and redoes it. Niceness, concurrency and the timeout only schedule the
runner (``nice -n``) and are not part of that identity. A refused, failed or unproduced case is never
counted as measured. ``report`` aggregates the shard summaries, with the ``--spectral-host-replays``
arguments of the stager for the verified shards.

The interpreter needs the environment of the runner: ``dag_ml`` from the pinned wheel, the Methods Python
sources and ``N4M_LIB_PATH`` naming the pinned library.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from benchmarks.cross_binding.run_archived_r_transforms import preview_sources
from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
    OWNER_ADAPTER,
    OWNER_DRIVER,
)
from benchmarks.cross_binding.run_octave_dag_transform_cohort import (
    ENVIRONMENT_KEYS,
    MANIFEST_SCHEMA,
    OBSERVED,
    PIN_KEYS,
    PROFILE,
    TABLE,
    load_manifest,
    methods_library,
)
from benchmarks.cross_binding.run_sdk_gap_campaign import (
    REPO,
    dump,
    read_json,
    sha256_bytes,
    sha256_file,
    tree_sha256,
    write_json,
)

RUNNER = "benchmarks.cross_binding.run_octave_dag_transform_cohort"
SCHEMA = "nirs4all-methods.octave-preview-spectra.v1"
PORT = "x_transformed"
MEX = Path("+n4m") / "n4m_role_pipeline_mex.mex"
PATH_KEYS = ("octave", "octave_home", "methods_octave", "native_library", "core_sdk", "node", "dag_python",
             "dag_wheel", "dag_source")
# The variables that select which sources, library and numeric threading the runner process uses.
RESULT_ENVIRONMENT = ("PYTHONPATH", "N4M_LIB_PATH", "OCTAVE_HOME", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "MKL_NUM_THREADS")


def harness_sha256() -> str:
    """The sources the runner executes: every harness module, never the tests."""
    root = REPO / "benchmarks" / "cross_binding"
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*.py") if "tests" not in item.relative_to(root).parts):
        digest.update(f"{path.relative_to(root).as_posix()}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


@functools.cache
def interpreter(python: str) -> dict:
    """The interpreter that runs the shards, by resolved path and content."""
    path = Path(shutil.which(python) or python).resolve(strict=True)
    return {"path": str(path), "sha256": sha256_file(path)}


def git(root: Path, *argv: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *argv], text=True).strip()


# --- plan ------------------------------------------------------------------------------------


def select_cases(preview: Path, revision: str, methods: list[str] | None,
                 positional: bool = False) -> tuple[dict[str, list[str]], list[dict]]:
    """The preview's admitted spectra cases by method, in index order, and the withheld indexed cases.

    With ``positional`` the archived positional outputs of the Python SDK (component scores, coefficients,
    features) are admitted beside the spectra.
    """
    withheld: list[dict] = []
    selected: dict[str, list[str]] = {}
    for method, case, _ in preview_sources(
        SimpleNamespace(preview=preview, revision=revision, method=methods, positional=positional), withheld
    ):
        selected.setdefault(method, []).append(case["id"])
    return selected, withheld


def pins_of(environment: dict, revision: str) -> dict:
    """Content pins of the environment as it is on disk, with the owner source required to be clean."""
    dag_source, dag_python = Path(environment["dag_source"]), Path(environment["dag_python"])
    if dirty := git(dag_source, "status", "--porcelain"):
        raise ValueError(f"The DAG-ML owner source is not clean:\n{dirty}")
    built, _ = methods_library(Path(environment["native_library"]))
    if built != revision:
        raise ValueError(f"The Methods library is revision {built}, not {revision}")
    (extension,) = sorted((dag_python / "dag_ml").glob("_dag_ml*.so"))
    return {
        "native_library_sha256": sha256_file(Path(environment["native_library"])),
        "native_library_revision": built,
        "methods_octave_mex_sha256": sha256_file(Path(environment["methods_octave"]) / MEX),
        "dag_wheel_sha256": sha256_file(Path(environment["dag_wheel"])),
        "dag_extension_sha256": sha256_file(extension),
        "dag_source_base_revision": git(dag_source, "rev-parse", "HEAD"),
        "dag_octave_adapter_sha256": sha256_file(dag_source / OWNER_ADAPTER),
        "dag_octave_driver_sha256": sha256_file(dag_source / OWNER_DRIVER),
    }


def manifest_of(preview: Path, index_sha256: str, revision: str, environment: dict, pins: dict,
                method: str, cases: list[str], positional: bool = False, *, named_axis: bool = False) -> dict:
    return {**({"output_profiles": ["positional"]} if positional else {}),
        **({"fit_input_profiles": ["axis"]} if named_axis else {}),
        "schema_version": MANIFEST_SCHEMA, "profile": PROFILE,
        "source": {"preview": str(preview), "index_sha256": index_sha256, "methods_revision": revision},
        "environment": environment, "pins": pins,
        "typed_port": {"name": PORT, "representation": TABLE},
        "cases": [{"method": method, "case": case, "expect": OBSERVED} for case in cases],
    }


def build_plan(args) -> tuple[dict, dict[str, dict]]:
    preview = args.preview.resolve(strict=True)
    index_bytes = (preview / "index.json").read_bytes()
    index = json.loads(index_bytes)
    environment = {key: str(getattr(args, key).absolute()) for key in PATH_KEYS}
    for key, path in environment.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"--{key.replace('_', '-')} {path}")
    if set(environment) != ENVIRONMENT_KEYS:
        raise ValueError("The environment keys differ from the typed Octave profile")
    pins = pins_of(environment, args.revision)
    if set(pins) != PIN_KEYS:
        raise ValueError("The pin keys differ from the typed Octave profile")
    for item in args.expect or []:
        name, _, value = item.partition("=")
        if pins.get(name) != value:
            raise ValueError(f"pin {name} is {pins.get(name)!r}, not the expected {value!r}")
    selected, withheld = select_cases(preview, args.revision, args.method, args.positional_outputs)
    manifests = {method: manifest_of(preview, sha256_bytes(index_bytes), args.revision, environment, pins, method, cases,
                                     args.positional_outputs, named_axis=args.named_axis)
                 for method, cases in selected.items()}
    body = {
        "revision": args.revision,
        "preview": {"path": str(preview), "index_sha256": sha256_bytes(index_bytes),
                    "indexed_methods": len(index), "indexed_cases": sum(len(entry["cases"]) for entry in index.values()),
                    "selected_cases": sum(map(len, selected.values()))},
        "environment": environment, "pins": pins,
        **({"output_profiles": ["positional"]} if args.positional_outputs else {}),
        **({"fit_input_profiles": ["axis"]} if args.named_axis else {}),
        "withheld": withheld,
        "shards": [{"id": f"octave_spectra/{method}", "method": method, "cases": cases}
                   for method, cases in sorted(selected.items())],
    }
    return {"schema": SCHEMA, "plan_sha256": sha256_bytes(dump(body).encode()), **body}, manifests


def command_of(folder: Path) -> list[str]:
    return ["-m", RUNNER, "--manifest", str(folder / "manifest.json"), "--out", str(folder / "result")]


def init_root(root: Path, plan: dict, manifests: dict[str, dict]) -> None:
    recorded = root / "plan.json"
    if recorded.is_file():
        if read_json(recorded)["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError(f"{root} holds another plan; use a new --out")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty and holds no plan")
    for method, manifest in manifests.items():
        path = root / "shards" / method / "manifest.json"
        if not path.is_file() or read_json(path) != manifest:
            if (root / "shards" / method / "outcome.json").is_file():
                raise ValueError(f"{method}: the manifest changed under a recorded shard outcome")
            write_json(path, manifest)
        load_manifest(path)
    write_json(recorded, plan)


# --- run -------------------------------------------------------------------------------------


def identity_of(plan: dict, shard: dict, folder: Path, args, environment: dict) -> dict:
    """What the shard result depends on. Niceness, concurrency and the timeout only schedule the runner."""
    return {"plan_sha256": plan["plan_sha256"], "shard": shard["id"],
            "manifest_sha256": sha256_file(folder / "manifest.json"),
            "command_sha256": sha256_bytes(json.dumps(command_of(folder)).encode()),
            "harness_sha256": harness_sha256(), "pins": plan["pins"], "python": interpreter(args.python),
            "environment": {name: environment.get(name) for name in RESULT_ENVIRONMENT}}


def launch_of(args, folder: Path) -> list[str]:
    """The runner process, started under ``nice`` so that no callback runs between fork and exec."""
    return ["nice", "-n", str(args.nice), args.python, *command_of(folder)]


def counts_of(summary: dict) -> dict:
    counts = summary.get("counts") or {}
    return {key: counts.get(key, 0) for key in ("cases", "measured", "refused_by_octave_controller", "failed", "not_run")}


def run_shard(plan: dict, shard: dict, root: Path, args) -> dict:
    folder = root / "shards" / shard["method"]
    result, marker = folder / "result", folder / "outcome.json"
    environment = os.environ.copy()
    expected = identity_of(plan, shard, folder, args, environment)
    if marker.is_file():
        recorded = read_json(marker)
        intact = (recorded.get("identity") == expected
                  and recorded.get("result_tree_sha256") == (tree_sha256(result) if result.is_dir() else None))
        if intact and (recorded["status"] == "done" or not args.retry_failed):
            return {**recorded, "reused": True}
    for stale in (result, marker):
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink(missing_ok=True)
    started = time.monotonic()
    try:
        with (folder / "stdout.log").open("w") as out, (folder / "stderr.log").open("w") as err:
            process = subprocess.run(launch_of(args, folder), cwd=REPO, env=environment, stdout=out, stderr=err,
                                     timeout=args.timeout, check=False)
        status, code = ("done" if process.returncode == 0 else "failed"), process.returncode
    except subprocess.TimeoutExpired:
        status, code = "timeout", None
    summary_path = result / "summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    tail = (folder / "stderr.log").read_text(errors="replace").strip().splitlines()[-1:] or [""]
    outcome = {"shard": shard["id"], "method": shard["method"], "status": status, "returncode": code,
               "elapsed_s": round(time.monotonic() - started, 1),
               "error": None if status == "done" else (f"timeout after {args.timeout}s" if status == "timeout"
                                                       else tail[0][:300] or f"runner exited with status {code}"),
               "command": launch_of(args, folder), "identity": expected,
               "result_tree_sha256": tree_sha256(result) if result.is_dir() else None,
               "paths": {"shard": str(folder), "result": str(result), "stdout": str(folder / "stdout.log"),
                         "stderr": str(folder / "stderr.log"), "summary": str(summary_path)},
               "counts": counts_of(summary), "summary_written": bool(summary)}
    write_json(marker, outcome)
    return {**outcome, "reused": False}


def run(plan: dict, root: Path, args) -> dict[str, dict]:
    chosen = [shard for shard in plan["shards"] if not args.shard or shard["method"] in args.shard
              or shard["id"] in args.shard]
    unknown = set(args.shard or ()) - {name for shard in chosen for name in (shard["method"], shard["id"])}
    if unknown:
        raise ValueError(f"not in the plan: {sorted(unknown)}")

    def one(shard):
        outcome = run_shard(plan, shard, root, args)
        counts = outcome["counts"]
        print(f"{shard['method']}: {outcome['status']}{' (kept)' if outcome.get('reused') else ''} "
              f"{counts['measured']}/{counts['cases']} measured, {counts['refused_by_octave_controller']} refused, "
              f"{counts['not_run']} not run, {counts['failed']} failed", flush=True)
        return shard["method"], outcome

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        return dict(pool.map(one, chosen))


# --- report ----------------------------------------------------------------------------------


def report(plan: dict, root: Path) -> dict:
    """Aggregate every shard outcome on disk, measured or not, into one honest account."""
    rows, totals, comparisons = {}, Counter(), Counter()
    refused, not_run, failed, errors = {}, {}, [], []
    stage, worst = [], []
    for shard in plan["shards"]:
        folder = root / "shards" / shard["method"]
        marker = folder / "outcome.json"
        if not marker.is_file():
            rows[shard["method"]] = {"status": "pending", "cases": len(shard["cases"])}
            totals["pending_cases"] += len(shard["cases"])
            continue
        outcome = read_json(marker)
        summary_path = folder / "result" / "summary.json"
        summary = read_json(summary_path) if summary_path.is_file() else {}
        counts = counts_of(summary)
        rows[shard["method"]] = {"status": outcome["status"], "elapsed_s": outcome["elapsed_s"], **counts,
                                 "max_abs_error": summary.get("max_abs_error"),
                                 "seal_failure": summary.get("seal_failure"),
                                 "unexpected_outcomes": summary.get("unexpected_outcomes") or []}
        if not summary:
            errors.append({"method": shard["method"], "status": outcome["status"], "error": outcome["error"],
                           "cases": len(shard["cases"])})
            totals["unproduced_cases"] += len(shard["cases"])
        for key, value in counts.items():
            totals[key] += value
        comparisons.update((summary.get("counts") or {}).get("comparisons") or {})
        worst += [summary[key] for key in ("max_abs_error",) if summary.get(key) is not None]
        groups = summary.get("groups") or {}
        for entry in groups.get("refused_by_octave_controller", []):
            refused.setdefault(entry["reason"], []).extend(entry["cases"])
        for entry in groups.get("not_run", []):
            not_run.setdefault(entry["gap"], {"reason": entry["reason"], "cases": []})["cases"].extend(
                case["case"] for case in entry["cases"])
        failed += groups.get("failed", [])
        if outcome["status"] == "done" and summary and not summary.get("seal_failure"):
            stage.append(outcome["paths"]["result"])
    withheld = Counter(tuple(entry["outputs"]) for entry in plan["withheld"])
    data = {"schema": SCHEMA, "plan_sha256": plan["plan_sha256"], "revision": plan["revision"],
            "preview": plan["preview"], "totals": dict(totals), "comparisons": dict(comparisons),
            "max_abs_error": max(worst, default=None),
            "withheld_not_spectra": {"cases": len(plan["withheld"]),
                                     "by_outputs": [{"outputs": list(key), "cases": count}
                                                    for key, count in sorted(withheld.items())]},
            "refused_by_octave_controller": [{"reason": reason, "cases": sorted(cases)}
                                             for reason, cases in sorted(refused.items())],
            "not_run": [{"gap": gap, "reason": entry["reason"], "cases": sorted(entry["cases"])}
                        for gap, entry in sorted(not_run.items())],
            "failed": failed, "unproduced_shards": errors, "shards": rows,
            "stage_spectral_host_replays": [item for path in sorted(stage) for item in ("--spectral-host-replays", path)]}
    write_json(root / "report.json", data)
    return data


# --- command line ----------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("command", choices=("plan", "run", "report"))
    cli.add_argument("--out", type=Path, required=True, help="campaign root (never inside the preview)")
    cli.add_argument("--preview", type=Path, help="staged preview root holding index.json (plan)")
    cli.add_argument("--revision", help="full 40-hex Methods revision of the archives and the library (plan)")
    for key in PATH_KEYS:
        cli.add_argument(f"--{key.replace('_', '-')}", type=Path, help="plan: pinned environment path")
    cli.add_argument("--method", action="append", help="plan: restrict to a method")
    cli.add_argument("--expect", action="append", metavar="PIN=SHA", help="plan: refuse unless the computed pin equals it")
    cli.add_argument("--positional-outputs", action="store_true",
                     help="plan: also admit archived positional outputs (component scores, coefficients, features)")
    cli.add_argument("--named-axis", action="store_true",
                     help="plan: pass the archived fit axis and compare the axis reported by Methods")
    cli.add_argument("--shard", action="append", help="run: restrict to a method or shard id")
    cli.add_argument("--jobs", type=int, default=2, help="run: shards executed concurrently")
    cli.add_argument("--timeout", type=int, default=7200, help="run: seconds allowed per shard")
    cli.add_argument("--nice", type=int, default=5, help="run: niceness increment, applied with nice(1)")
    cli.add_argument("--retry-failed", action="store_true", help="run: redo intact shards whose runner failed")
    cli.add_argument("--python", default=sys.executable)
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    root = args.out.resolve()
    if args.command == "plan":
        missing = [name for name in ("preview", "revision", *PATH_KEYS) if getattr(args, name) is None]
        if missing:
            parser().error(f"plan needs {', '.join('--' + name.replace('_', '-') for name in missing)}")
        if root == args.preview.resolve() or args.preview.resolve() in root.parents or root in args.preview.resolve().parents:
            parser().error("--out overlaps the preview")
        plan, manifests = build_plan(args)
        init_root(root, plan, manifests)
        print(dump({"plan_sha256": plan["plan_sha256"], "preview": plan["preview"], "shards": len(plan["shards"]),
                    "withheld": len(plan["withheld"])}), end="")
        return 0
    plan = read_json(root / "plan.json")
    if args.command == "run":
        outcomes = run(plan, root, args)
        failing = [name for name, outcome in outcomes.items() if outcome["status"] != "done"]
        print(dump({"shards": len(outcomes), "not_done": failing}), end="")
        report(plan, root)
        return 1 if failing else 0
    summary = report(plan, root)
    print(dump({key: summary[key] for key in ("totals", "withheld_not_spectra")}), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
