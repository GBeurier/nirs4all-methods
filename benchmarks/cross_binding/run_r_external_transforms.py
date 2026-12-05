"""Run stock R package transforms through the public R SDK on the exact datasets of Methods scopes.

``owner``    verify the owner's sealed archives (wire ``nirs4all-r.external-transform-qualification``) against the
             lane checksums and their own direct-process records, and report which Methods scope datasets they equal.
``measure``  for each scope of SNV and MSC in a preview, run the stock callable in a fresh process and the same
             callable through the R SDK entry point on the scope's exact ``dataset.json``. A scope the callable can
             stand for is sealed as a Methods ``third_party`` archive; one it cannot gets a refusal receipt.
``stage``    splice the sealed archives into a copy of the preview through the production stager's own verification.

Nothing here edits an archive, widens a tolerance or touches a numerical kernel. R, the SDK library and the native
library are named on the command line; the evidence module pins what they must be.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)

DRIVER = Path(__file__).with_name("qualification_drivers") / "r_external_transform.R"
SCOPE_METHODS = ("preprocessing.scatter.snv", "preprocessing.scatter.msc")
THREAD_LIMITS = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_paths(preview: Path) -> tuple[Path, Path]:
    return preview / "runtime" / "core" / "src" / "index.js", preview / "runtime" / "yaml" / "index.js"


def read_records(archives: list[Path], preview: Path, node: str, wire: list[str] | None = None) -> list[dict]:
    core, yaml = runtime_paths(preview)
    return read_archives(archives, core, node, packaged_yaml=yaml, wires=wire)


@contextmanager
def packaged_yaml(preview: Path):
    """Let the Core SDK of a preview resolve its ``yaml`` import from the preview's packaged copy in Node child processes."""
    with tempfile.TemporaryDirectory(prefix="packaged-yaml-") as directory:
        resolve, register = Path(directory) / "resolve.mjs", Path(directory) / "register.mjs"
        target = runtime_paths(preview)[1].resolve(strict=True).as_uri()
        resolve.write_text(f"export function resolve(name, context, next) {{ return next(name === 'yaml' ? "
                           f"{json.dumps(target)} : name, context); }}\n", encoding="utf-8")
        register.write_text(f"import {{ register }} from 'node:module'; register({json.dumps(resolve.as_uri())});\n",
                            encoding="utf-8")
        previous = os.environ.get("NODE_OPTIONS")
        os.environ["NODE_OPTIONS"] = f"--import {register.as_uri()}"
        try:
            yield
        finally:
            if previous is None:
                del os.environ["NODE_OPTIONS"]
            else:
                os.environ["NODE_OPTIONS"] = previous


def checksums(lane: Path) -> dict[str, str]:
    table = {}
    for line in (lane / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        table[name.removeprefix("./")] = digest
    return table


def scopes_of(preview: Path, node: str) -> list[dict]:
    """The SNV and MSC scopes of a preview, each with the exact bytes of its dataset member and its reference run."""
    jobs = []
    for method in SCOPE_METHODS:
        receipt = json.loads((preview / method / "comparison-index.json").read_bytes())
        for case in receipt["cases"]:
            (comparison,) = (row for row in case["comparisons"] if "left" not in row)
            jobs.append((method, case["id"], comparison["atol"]))
    archives = [preview / method / scope / "python-reference.n4a" for method, scope, _ in jobs]
    records = read_records(archives, preview, node)
    scopes = []
    for (method, scope, atol), archive, record in zip(jobs, archives, records, strict=True):
        with zipfile.ZipFile(archive) as container:
            raw = container.read("dataset.json")
        if hashlib.sha256(raw).hexdigest() != record["datasetSha256"]:
            raise ValueError(f"{method}/{scope}: the dataset member differs from its verified digest")
        (step,) = (node for node in record["recipe"]["pipeline"] if node["id"] == "transform")
        # The Core reader returns JSON through JavaScript, which turns 4100.0 into 4100: the sealed dataset must be
        # parsed from the exact member bytes, or its digest would differ from the scope's.
        scopes.append({"method": method, "id": scope, "atol": atol, "dataset": json.loads(raw),
                       "dataset_bytes": raw, "dataset_sha256": record["datasetSha256"], "params": step["params"],
                       "reference": record["result"]["outputs"][0], "reference_operator": step["operator"]})
    return scopes


def owner(args: argparse.Namespace) -> None:
    """Verify every owner archive and report its relation to the Methods scope datasets."""
    lane, preview = args.lane.resolve(strict=True), args.preview.resolve(strict=True)
    archives = sorted((lane / "runs").glob("*/*/r-sdk.n4a"))
    sums = checksums(lane)
    for archive in archives:
        name = archive.relative_to(lane).as_posix()
        if sums.get(name) != sha256_file(archive):
            raise ValueError(f"{name}: the archive differs from the lane checksum")
    records = read_records(archives, preview, args.node, [ev.WIRE] * len(archives))
    scopes = scopes_of(preview, args.node)
    cases = []
    for archive, record in zip(archives, records, strict=True):
        summary = ev.verify_owner_record(record)
        direct = json.loads((archive.parent / "direct.json").read_bytes())
        outputs = {item["partition"]: item for item in record["result"]["outputs"]}
        for part in outputs:
            if direct[part]["raw_f64le_sha256"] != outputs[part]["raw_f64le_sha256"]:
                raise ValueError(f"{archive}: the {part} rows differ from the direct-process record")
        method = ev.PROFILES[summary["method"]]["method"]
        summary["equal_scopes"] = []
        summary["differs_from_scopes"] = {}
        for scope in scopes:
            if scope["method"] != method:
                continue
            join = ev.dataset_join(record["dataset"], scope["dataset"])
            if join["identical"]:
                summary["equal_scopes"].append(scope["id"])
            else:
                summary["differs_from_scopes"][scope["id"]] = {
                    "blocks": join["blocks"], "equal_rows": join["equal_rows"], "rows": join["rows"]}
        cases.append(summary)
    report = {"wire": ev.WIRE, "lane": str(lane), "archives": len(archives), "pins": ev.PINS.__dict__, "cases": cases,
              "joined_scopes": sorted({s for case in cases for s in case["equal_scopes"]})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps({"archives": len(archives), "joined_scopes": report["joined_scopes"]}))


def r_run(args: argparse.Namespace, mode: str, libraries: str, *words: str) -> dict:
    """One fresh R process of the driver; its JSON output is returned, and a failure is an error."""
    out = args.scratch / f"{mode}-{len(list(args.scratch.glob('*.json')))}.json"
    env = {key: value for key, value in os.environ.items()
           if key not in {"LD_PRELOAD", "LD_LIBRARY_PATH", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE"}}
    env.update(R_LIBS=libraries, TMPDIR=str(args.scratch), N4M_LIB_PATH=str(args.native_library),
               N4M_QUALIFICATION_R_NATIVE_LIBRARY=str(args.native_library), PYTHONHASHSEED="0", **THREAD_LIMITS)
    subprocess.run([str(args.rscript), "--vanilla", str(DRIVER), mode, *words, str(out)],
                   check=True, env=env, cwd=args.scratch, stdout=subprocess.DEVNULL)
    return json.loads(out.read_bytes())


def r_measurement(args: argparse.Namespace, profile: str, scope: dict) -> dict:
    dataset_file = args.scratch / f"{scope['id']}.dataset.json"
    if not dataset_file.exists():
        dataset_file.write_bytes(scope["dataset_bytes"])
    if sha256_file(dataset_file) != scope["dataset_sha256"]:
        raise ValueError(f"{scope['id']}: the dataset file differs from the sealed member")
    return {"dataset_file_sha256": scope["dataset_sha256"],
            "direct": r_run(args, "direct", args.direct_libraries, str(dataset_file), profile),
            "sdk": r_run(args, "sdk", args.sdk_libraries, str(dataset_file), profile)}


def measure(args: argparse.Namespace) -> None:
    lane, preview = args.lane.resolve(strict=True), args.preview.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    if sha256_file(args.native_library) != ev.PINS.library_sha256:
        raise ValueError("The native library is not the pinned Methods library")
    tarball = sha256_file(lane / "build" / "nirs4all_0.8.0.tar.gz")
    if tarball != checksums(lane)["build/nirs4all_0.8.0.tar.gz"]:
        raise ValueError("The R SDK tarball differs from the lane checksum")
    owner_report = json.loads(args.owner_report.read_bytes())
    owner_proof = {"wire": ev.WIRE, "lane": lane.name, "archives_verified": owner_report["archives"],
                   "report_sha256": sha256_file(args.owner_report), "sdk_commit": ev.PINS.sdk_commit,
                   "note": "the owner ran its own scenarios; this run repeats the entry point on the scope's rows"}
    args.scratch.mkdir(parents=True, exist_ok=True)
    scopes = scopes_of(preview, args.node)
    signatures = {profile: r_run(args, "signature", args.direct_libraries, profile) for profile in ev.PROFILES}
    receipts, sealed_cases, measurements = [], [], {}
    for scope in scopes:
        profile = ev.BY_METHOD[scope["method"]]
        refusal = ev.scope_refusal(profile, scope["params"], scope["dataset"])
        if refusal is None:
            measurement = r_measurement(args, profile, scope)
            run = ev.third_party_run(measurement, scope["dataset"], profile, owner_proof=owner_proof,
                                     sdk_tarball_sha256=tarball)
            comparison = ev.scope_comparison(profile, run["outputs"][0]["values"], scope["reference"],
                                             atol=scope["atol"], label=scope["reference_operator"])
            comparison |= {"left": ev.ROUTE, "right": "python-reference"}
            sealed_cases.append({"id": scope["id"], "inputs": scope["dataset"], "runs": [run],
                                 "comparisons": [comparison]})
            measurements[scope["id"]] = {"verified": ev.verify_measurement(measurement, scope["dataset"], profile),
                                         "comparison": comparison}
            continue
        live = r_measurement(args, profile, scope) if refusal["kind"] == "domain" else None
        receipts.append(ev.refusal_receipt(profile, scope["id"], scope["params"], refusal, live, signatures[profile]))
    scratch_out = args.scratch / "sealed"
    if sealed_cases:
        collect({"method_id": ev.PROFILES["prospectr.msc"]["method"], "cases": sealed_cases}, "transform",
                scratch_out, runtime_paths(preview)[0], args.node)
    args.out.mkdir(parents=True)
    if sealed_cases:
        shutil.copytree(scratch_out, args.out / "sealed")
    blockers = ev.snv_adoption_blockers([
        {"id": s["id"], "params": s["params"], "dataset": s["dataset"], "measured": False}
        for s in scopes if s["method"] == "preprocessing.scatter.snv"])
    write_json(args.out / "measurements.json", {
        "pins": ev.PINS.__dict__, "owner_proof": owner_proof, "signatures": signatures, "measured": measurements,
        "refusals": receipts, "snv_adoption_blockers": blockers})
    print(json.dumps({"sealed_cases": len(sealed_cases), "refusals": len(receipts), "blockers": [b["code"] for b in blockers]}))


def stage(args: argparse.Namespace) -> None:
    """Attach sealed third-party archives to a copy of the preview, verified by the production stager."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import spectral_pair

    preview, sealed = args.preview.resolve(strict=True), args.sealed.resolve(strict=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    core = runtime_paths(preview)[0]
    args.out.mkdir(parents=True)
    shutil.copytree(preview / "runtime", args.out / "runtime")
    catalog = json.loads((preview / "index.json").read_bytes())
    staged = {method: catalog[method] for method in SCOPE_METHODS}
    for method in SCOPE_METHODS:
        shutil.copytree(preview / method, args.out / method)
    receipt = json.loads((sealed / "comparison-index.json").read_bytes())
    method = receipt["method_id"]
    entry = staged[method]
    index_path = args.out / method / "comparison-index.json"
    recorded = json.loads(index_path.read_bytes())
    attached = []
    if args.attach:
        for case in receipt["cases"]:
            target = next(item for item in recorded["cases"] if item["id"] == case["id"])
            if any(run["id"] == ev.ROUTE for run in target["runs"]):
                raise ValueError(f"{method}/{case['id']}: the third-party run is already attached")
            for suffix in (".n4a", ".receipt.json"):
                shutil.copy2(sealed / case["id"] / f"{ev.ROUTE}{suffix}", args.out / method / case["id"] / f"{ev.ROUTE}{suffix}")
            # With a second comparison, the pair's own row must name its operands, as the stager requires.
            (pair,) = target["comparisons"]
            pair.setdefault("left", "python-binding")
            pair.setdefault("right", "python-reference")
            target["runs"] += case["runs"]
            target["comparisons"] += case["comparisons"]
            attached.append(case["id"])
        write_json(index_path, recorded)
    for case in recorded["cases"]:
        scenario = next(item for item in entry["scenarios"] if item["id"] == case["id"])
        item = next(item for item in entry["cases"] if item["id"] == case["id"])
        verified, verified_case = spectral_pair(args.out / method, method, case, core, args.node)
        if (verified_case["comparison"] != item["comparison"]
                or verified["native"]["referenceDelta"] != scenario["native"]["referenceDelta"]):
            raise ValueError(f"{method}/{case['id']}: the staged comparison differs from its archives")
        scenario["libraries"] = verified["libraries"]
        if verified_case.get("libraryArchives"):
            item["libraryArchives"] = verified_case["libraryArchives"]
    write_json(args.out / "index.json", staged)
    print(json.dumps({"attached": attached}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("owner", owner), ("measure", measure), ("stage", stage)):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--preview", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name != "stage":
            sub.add_argument("--lane", type=Path, required=True, help="the owner's evidence directory")
        if name == "measure":
            sub.add_argument("--owner-report", type=Path, required=True)
            sub.add_argument("--rscript", type=Path, required=True)
            sub.add_argument("--direct-libraries", required=True, help="R_LIBS of the package-only process")
            sub.add_argument("--sdk-libraries", required=True, help="R_LIBS of the SDK process, SDK library first")
            sub.add_argument("--native-library", type=Path, required=True)
            sub.add_argument("--scratch", type=Path, required=True)
        if name == "stage":
            sub.add_argument("--sealed", type=Path, required=True)
            sub.add_argument("--attach", action="store_true", help="attach the sealed runs; without it, copy only")
    args = parser.parse_args()
    with packaged_yaml(args.preview):
        args.handler(args)


if __name__ == "__main__":
    main()
