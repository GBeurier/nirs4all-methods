"""Measure one native or published call at a time in a fresh Linux process."""

from __future__ import annotations

import argparse
import ctypes
import getpass
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "bindings/python/src"), str(ROOT), str(ROOT / "parity")]
for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "OMP_THREAD_LIMIT",
    "R_DATATABLE_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "UV_THREADPOOL_SIZE",
    "OPENBLAS_DEFAULT_NUM_THREADS",
):
    os.environ[key] = "1"

from benchmarks.campaign.large_data import cases

SCHEMA = "nirs4all-methods.large-data.v1"
ARMS = ("native", "reference")
MIXED = "aom_pop.aom_pls_da"
PYTHONS = {
    "augmentation.mixup.mixup": "CAMPAIGN_KERAS_PYTHON",
    "augmentation.random.random_x_op": "CAMPAIGN_IMGAUG_PYTHON",
    "models.transfer.di_pls": "CAMPAIGN_DIPLS_PYTHON",
    "model_selection.fanova": "CAMPAIGN_FANOVA_PYTHON",
    "models.multiblock.on_pls": "CAMPAIGN_NUMPY126_PYTHON",
    "filters.correlation": "CAMPAIGN_BACKEND_PYTHON",
    "diagnostics.genomic.panel_stability": "CAMPAIGN_PARTIAL_PYTHON",
    "utilities.genomic.candidate_rank": "CAMPAIGN_PARTIAL_PYTHON",
}


def identity() -> dict:
    import n4m

    lib = Path(n4m.library_path()).resolve()
    os.environ["N4M_LIB_PATH"] = str(lib)
    revision = n4m.lib.n4m_get_git_revision
    revision.restype = ctypes.c_char_p
    commit = (revision() or b"").decode()
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {
        "version": n4m.version(),
        "sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
        "commit": commit
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "commit_source": "library" if commit else "checkout",
        "processor": cpu,
    }


def result(status: str, reason: str | None = None, cpu_s: float | None = None) -> dict:
    return {"status": status, "reason": reason, "cpu_s": cpu_s}


def new_row(method: str, n: int, p: int) -> dict:
    ref = cases.reference_spec(method)
    pending = result("pending", "not selected or not yet measured")
    reference = dict(
        id=ref["id"] if ref else None,
        package=cases.PACKAGES.get(method),
        version=None,
        **pending,
    )
    if not ref:
        reference.update(result("unavailable", "no published implementation"))
    elif method == "diagnostics.explain.model_agnostic" and p > 5:
        reference.update(
            result(
                "unavailable",
                "the published exact explainer does not use grouped permutations",
            )
        )
    return {
        "n": n,
        "p": cases.WIDTHS.get(method, p),
        "native": pending,
        "reference": reference,
        "note": cases.note(method, n, p),
    }


def document(out: Path, sizes: list[str], limit: float) -> dict:
    header = dict(schema=SCHEMA, **identity(), limit_s=limit)
    if out.exists():
        doc = json.loads(out.read_bytes())
        if any(doc.get(k) != v for k, v in header.items()):
            raise ValueError(
                "Use a new output for a different build, processor, schema or CPU limit"
            )
    else:
        doc = dict(**header, date=datetime.now(UTC).isoformat(), sizes=[], methods={})
    for size in sizes:
        if size not in doc["sizes"]:
            doc["sizes"].append(size)
        n, p = map(int, size.split("x"))
        for method in cases.MODEL:
            rows = doc["methods"].setdefault(method, {})
            if size not in rows:
                rows[size] = new_row(method, n, p)
            elif rows[size]["reference"]["id"] != (
                cases.reference_spec(method) or {}
            ).get("id"):
                raise ValueError(
                    f"{method} has a different reference. Use a new output"
                )
    return doc


def save(doc: dict, out: Path) -> None:
    temp = out.with_suffix(out.suffix + ".tmp")
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    temp.replace(out)


def python_case(method: str, arm: str, n: int, p: int, limit: float) -> None:
    data = cases.prepare(method, n, p)
    version = ""
    if arm == "native":
        call = cases.native(method, data)
    else:
        from benchmarks.campaign.large_data.references import package_version, reference

        call = reference(method, data)
        version = package_version(method)
    Path("ready").write_text(version)

    def cpu() -> float:
        seconds = time.process_time()
        if arm == "reference" and method == MIXED and Path("r_cpu").exists():
            seconds += sum(map(float, Path("r_cpu").read_text().split()))
        return seconds

    start = cpu()
    count = 1
    best = math.inf
    for _batch in range(5):
        before = cpu()
        for _ in range(count):
            value = call()
        elapsed = cpu() - before
        if isinstance(value, dict) and value.get("state") == "unavailable":
            raise ValueError(value["reason"].replace("_", " "))
        used = cpu() - start
        if used > limit:
            Path("expired").touch()
            break
        if elapsed >= 0.002:
            best = min(best, elapsed / count)
            Path("cpu").write_text(str(best))
        if used + max(0.01, elapsed * 1.5) > limit or (elapsed > 0.11 and _batch >= 1):
            break
        count = min(30000, max(1, int(0.009 * count / max(elapsed, 1e-6))))


def reference_python(method: str, env: dict) -> str:
    default = (
        str(Path(env["CAMPAIGN_ARCHIVE"]) / "python/.venv/bin/python")
        if "CAMPAIGN_ARCHIVE" in env
        else sys.executable
    )
    key = PYTHONS.get(method, "CAMPAIGN_PYTHON")
    if cases.reference_spec(method).get("version") == "1.26.4":
        key = "CAMPAIGN_NUMPY126_PYTHON"
    python = env.get(
        key,
        env.get("CAMPAIGN_PYTHON", default),
    )
    if cases.PACKAGES[method] == "umap-learn":
        from benchmarks.cross_binding.exploration_references import umap_python

        return str(umap_python())
    if cases.PACKAGES[method] == "auswahl":
        from benchmarks.cross_binding.published_references.runtime import (
            qualification_root,
        )

        dedicated = qualification_root() / "auswahl/bin/python"
        python = env.get(
            "N4M_AUSWAHL_PYTHON",
            str(dedicated) if dedicated.exists() else python,
        )
    return python


def command(
    method: str, arm: str, n: int, p: int, limit: float, env: dict, work: Path
) -> list[str]:
    spec = cases.reference_spec(method)
    host = "Python" if arm == "native" else spec["language"]
    args = [method, str(n), str(p), str(limit)]
    conda = Path(env.get("CAMPAIGN_CONDA", ""))
    if host == "Python":
        python = sys.executable
        if arm == "reference":
            python = reference_python(method, env)
            env["PYTHONPATH"] = env.get("CAMPAIGN_REFERENCE_PYTHONPATH", "")
            env["N4M_RSCRIPT"] = str(conda / "bin/Rscript")
        return [python, str(HERE / "measure.py"), "--worker", arm, *args]
    data = cases.prepare(method, n, p)
    for name, array in data._asdict().items():
        if array is not None:
            array.astype("float64", copy=False).tofile(work / name)
    if host == "R":
        libs = (
            "CAMPAIGN_R_MDAT016_LIBS"
            if spec.get("version") in {"0.16.0", "7.0-1"}
            else "CAMPAIGN_R_MDAT015_LIBS"
        )
        if ".genomic." in method or method == "models.mixed.mixed_model":
            libs = "CAMPAIGN_REFERENCE_R_LIBS"
        env["R_LIBS"] = env.get(
            libs, env.get("CAMPAIGN_REFERENCE_R_LIBS", env.get("R_LIBS", ""))
        )
        return [
            str(conda / "bin/Rscript"),
            "--vanilla",
            str(HERE / "references.R"),
            *args,
            cases.PACKAGES[method],
            str(ROOT),
        ]
    if host == "JavaScript":
        return [
            env["CAMPAIGN_NODE"],
            "--v8-pool-size=1",
            "--single-threaded",
            str(HERE / "references.mjs"),
            *args,
        ]
    version = octave_sources(method, conda, env, work)
    return [
        str(conda / "bin/octave-cli"),
        "-qf",
        str(HERE / "references.m"),
        *args,
        str(ROOT),
        version,
    ]


def octave_sources(method: str, conda: Path, env: dict, work: Path) -> str:
    version = cases.reference_spec(method).get("version", "")
    if cases.PACKAGES[method] == "libPLS":
        version = "1.95"
    env.update(
        OCTAVE_HOME=str(conda), OCTAVE_EXEC_HOME=str(conda), OCTAVE_HISTFILE=os.devnull
    )
    if method == "selection.spa":
        from benchmarks.cross_binding.qualify_selector_published import (
            octave_graphics_shims,
        )
        from benchmarks.cross_binding.selector_references.spa import DISPLAY, PINNED

        version = PINNED["gui_spa/spa.m"]
        for name, digest in PINNED.items():
            source = Path(env["N4M_SELECTOR_REFERENCES"]) / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError("the SPA source differs from the published version")
        octave_graphics_shims(work, DISPLAY)
    from benchmarks.cross_binding.published_references import sources

    archive = {
        "preprocessing.alignment.cow_align": "warping/WarpingTB.zip",
        "preprocessing.alignment.icoshift_align": "icoshift/icoshift3.zip",
        "preprocessing.baselines.airpls": "airpls/airPLS.m",
        "splitters.spxy": "ios/spxy.m",
    }.get(method)

    if archive:
        path = sources.locate(archive)
        version = version or sources.SOURCES[archive].sha256
        env["N4M_PUBLISHED_SOURCES"] = str(sources.directory())
        if path.suffix == ".zip":
            with ZipFile(path) as source:
                source.extractall(
                    work, [name for name in source.namelist() if name.endswith(".m")]
                )
    return version


def clean(message: str) -> str:
    message = re.sub(r"(?<!\w)/(?:[^\s'\"]+)", "[path]", message)
    return " ".join(message.replace(getpass.getuser(), "[user]").split())[:400]


def run(method: str, arm: str, n: int, p: int, limit: float) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            KERAS_BACKEND="torch",
            NO_ALBUMENTATIONS_UPDATE="1",
            MPLBACKEND="Agg",
            MPLCONFIGDIR=folder,
            KERAS_HOME=folder,
        )
        try:
            cmd = command(method, arm, n, p, limit, env, work)
            with (
                (work / "log").open("w") as log,
                subprocess.Popen(
                    cmd,
                    cwd=work,
                    env=env,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                ) as proc,
            ):
                expired = monitor(proc, work, limit)
        except (OSError, KeyError, ValueError, BadZipFile) as e:
            return result(
                "unavailable",
                clean(f"reference environment or source unavailable ({e})"),
            )
        return read_result(work, arm, proc.returncode, expired, limit)


def read_result(work: Path, arm: str, code: int, expired: bool, limit: float) -> dict:
    version = (
        (work / "ready").read_text().strip() if (work / "ready").exists() else None
    )
    info = {"version": version or None} if arm == "reference" else {}
    if code and not expired:
        lines = (work / "log").read_text(errors="replace").strip().splitlines()
        error = next(
            (
                line
                for line in reversed(lines)
                if "Error" in line
                or "error:" in line
                or "SkipCell" in line
                or "Exception" in line
            ),
            None,
        )
        if (work / "failure").exists():
            error = (work / "failure").read_text().strip()
        if error and ("ModuleNotFoundError" in error or "there is no package" in error):
            return (
                result("unavailable", clean(f"the package is not installed ({error})"))
                | info
            )
        return (
            result(
                "error",
                clean(error or f"process exited with code {code}"),
            )
            | info
        )
    if (work / "cpu").exists():
        seconds = float((work / "cpu").read_text() or 0.0)
        if 0 < seconds <= limit:
            return result("ok", cpu_s=seconds) | info
    if expired or (work / "expired").exists():
        return result("timeout", f"above the limit of {limit:g} s of CPU") | info
    return result("error", "the CPU clock did not resolve the call") | info


def child_cpu(work: Path, ticks: int) -> float:
    """Count completed R fits and the current SIMPLS call, excluding R startup."""
    log = work / "r_cpu"
    total = sum(map(float, log.read_text().split())) if log.exists() else 0.0
    fields = (work / "child").read_text().split()
    if len(fields) == 2:
        pid, start = fields
        try:
            stat = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
            total += max(0, sum(map(int, stat[11:13])) / ticks - float(start))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total


def monitor(proc: subprocess.Popen, work: Path, limit: float) -> bool:
    """Stop long compiled calls even when the host cannot handle interrupts."""
    ticks = os.sysconf("SC_CLK_TCK")
    stat = Path(f"/proc/{proc.pid}/stat")
    start = None
    while proc.poll() is None:
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            break
        cpu = sum(map(int, fields[11:13])) / ticks
        if (work / "child").exists():
            cpu += child_cpu(work, ticks)
        if start is None and (work / "ready").exists():
            start = cpu
        if start is not None and cpu - start > limit:
            os.killpg(proc.pid, signal.SIGKILL)
            return True
        time.sleep(0.01)
    return False


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", default=["5000x200", "200x2000"])
    parser.add_argument("--methods", nargs="+", default=list(cases.MODEL))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--retry-errors", action="store_true", help="Repeat failed calls when resuming"
    )
    parser.add_argument("--limit", type=float, default=20)
    args = parser.parse_args()
    if args.jobs < 1 or not math.isfinite(args.limit) or args.limit <= 0:
        parser.error("jobs and limit must be positive")
    if any(not re.fullmatch("[1-9][0-9]*x[1-9][0-9]*", s) for s in args.sizes):
        parser.error("expected a size such as 5000x200")
    unknown = set(args.methods) - cases.MODEL.keys()
    if unknown:
        parser.error(f"unknown methods {sorted(unknown)}")
    return args


def main() -> None:
    args = arguments()
    doc = document(args.out, args.sizes, args.limit)
    save(doc, args.out)
    mixed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = {}
        for method in dict.fromkeys(args.methods):
            for size in dict.fromkeys(args.sizes):
                row = doc["methods"][method][size]
                for arm in dict.fromkeys(args.arms):
                    status = row[arm]["status"]
                    if status == "pending" or (args.retry_errors and status == "error"):
                        if method == MIXED and arm == "reference":
                            mixed.append(row)
                            continue
                        future = pool.submit(
                            run, method, arm, row["n"], row["p"], args.limit
                        )
                        tasks[future] = row[arm]
        for task in as_completed(tasks):
            tasks[task].update(task.result())
            save(doc, args.out)

    # Reserve both worker slots for the Python reference that launches R.
    for row in mixed:
        if args.jobs < 2:
            row["reference"]["reason"] = (
                "the Python and R reference needs two worker slots"
            )
        else:
            row["reference"].update(
                run(MIXED, "reference", row["n"], row["p"], args.limit)
            )
        save(doc, args.out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, arm, method, n, p, limit = sys.argv
        python_case(method, arm, int(n), int(p), float(limit))
    else:
        main()
