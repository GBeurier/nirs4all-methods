"""Run stock R package transforms through the public R SDK on the exact datasets of Methods scopes.

``owner``    verify the owner's sealed archives (wire ``nirs4all-r.external-transform-qualification``) against the
             lane checksums and their own direct-process records, and report which Methods scope datasets they equal.
``measure``  for each scope of a family in a preview (``--family scatter``: SNV and MSC; ``--family kubelka``: the
             Kubelka-Munk forward and inverse), run the stock callable in a fresh process and the same callable through
             the R SDK entry point on the scope's exact ``dataset.json``. A scope the callable can stand for is sealed as
             a Methods ``third_party`` archive. The Kubelka-Munk forward runs under the named adapter ``epsilon_clip``
             (the n4m role's own clamp, a recorded pipeline step before the external node); where that clamp changes the
             held-out rows, the raw stock default is also sealed, as a separate external behaviour variant with its
             documented difference. A scope the callable cannot stand for gets a refusal receipt.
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
FAMILIES = {
    "scatter": ("preprocessing.scatter.snv", "preprocessing.scatter.msc"),
    "kubelka": ("preprocessing.signal_conversion.kubelka_munk", "preprocessing.signal_conversion.from_kubelka_munk"),
}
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


def scopes_of(preview: Path, node: str, methods: tuple[str, ...]) -> list[dict]:
    """The scopes of some methods of a preview, each with the exact bytes of its dataset member and its reference run."""
    jobs = []
    for method in methods:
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
                       "reference": record["result"]["outputs"][0], "reference_operator": step["operator"],
                       "reference_archive_sha256": sha256_file(archive)})
    return scopes


def family_pins(family: str) -> ev.Pins:
    return ev.KM_PINS if family == "kubelka" else ev.PINS


def owner_direct_digests(archive: Path, outputs: dict, family: str) -> None:
    """The owner's direct-process record must hold the rows its archive holds, digest for digest."""
    direct = json.loads((archive.parent / "direct.json").read_bytes())
    for part in outputs:
        digest = outputs[part]["raw_f64le_sha256"]
        if family == "scatter":
            recorded = [direct[part]["raw_f64le_sha256"]]
        else:  # the Methods reference script (both methods) and the documented whole-matrix call (forward)
            recorded = [direct["methods_reference"][part]["raw_f64le_sha256"]]
            if direct.get("documented"):
                recorded.append(direct["documented"][part]["raw_f64le_sha256"])
        if any(item != digest for item in recorded):
            raise ValueError(f"{archive}: the {part} rows differ from the direct-process record")


def owner(args: argparse.Namespace) -> None:
    """Verify every owner archive and report its relation to the Methods scope datasets.

    An owner archive joins a scope only when its blocks are bit-identical to the scope's (sample ids, axis, unit and
    binary32 rows) and, where it names its source, the source is that scope's dataset member and reference archive.
    """
    lane, preview = args.lane.resolve(strict=True), args.preview.resolve(strict=True)
    methods = FAMILIES[args.family]
    archives = sorted((lane / "runs").glob("*/*/r-sdk.n4a"))
    sums = checksums(lane)
    for archive in archives:
        name = archive.relative_to(lane).as_posix()
        if sums.get(name) != sha256_file(archive):
            raise ValueError(f"{name}: the archive differs from the lane checksum")
    records = read_records(archives, preview, args.node, [ev.WIRE] * len(archives))
    scopes = scopes_of(preview, args.node, methods)
    cases = []
    for archive, record in zip(archives, records, strict=True):
        summary = ev.verify_owner_record(record, family_pins(args.family))
        outputs = {item["partition"]: item for item in record["result"]["outputs"]}
        owner_direct_digests(archive, outputs, args.family)
        method = ev.PROFILES[summary["method"]]["method"]
        summary["archive"] = archive.relative_to(lane).as_posix()
        summary["equal_scopes"] = []
        summary["differs_from_scopes"] = {}
        for scope in scopes:
            if scope["method"] != method:
                continue
            join = ev.dataset_join(record["dataset"], scope["dataset"])
            source = summary.get("source") or {}
            linked = (source.get("dataset_member_sha256") in {None, scope["dataset_sha256"]}
                      and source.get("python_reference_archive_sha256") in {None, scope["reference_archive_sha256"]})
            if join["identical"] and linked:
                summary["equal_scopes"].append(scope["id"])
            else:
                summary["differs_from_scopes"][scope["id"]] = {
                    "blocks": join["blocks"], "equal_rows": join["equal_rows"], "rows": join["rows"]}
        cases.append(summary)
    report = {"wire": ev.WIRE, "lane": str(lane), "family": args.family, "archives": len(archives),
              "pins": family_pins(args.family).__dict__, "cases": cases,
              "joined_scopes": sorted({s for case in cases for s in case["equal_scopes"]})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps({"archives": len(archives), "joined_scopes": report["joined_scopes"]}))


def r_run(args: argparse.Namespace, mode: str, libraries: str, *words: str, params: dict | None = None,
          protocol: str | None = None) -> dict:
    """One fresh R process of the driver; its JSON output is returned, and a failure is an error."""
    out = args.scratch / f"{mode}-{len(list(args.scratch.glob('*.json')))}.json"
    env = {key: value for key, value in os.environ.items()
           if key not in {"LD_PRELOAD", "LD_LIBRARY_PATH", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE"}}
    env.update(R_LIBS=libraries, TMPDIR=str(args.scratch), N4M_LIB_PATH=str(args.native_library),
               N4M_QUALIFICATION_R_NATIVE_LIBRARY=str(args.native_library), PYTHONHASHSEED="0", **THREAD_LIMITS)
    extra = [json.dumps(params)] if params is not None else []
    extra += [protocol] if protocol is not None else []
    subprocess.run([str(args.rscript), "--vanilla", str(DRIVER), mode, *words, str(out), *extra],
                   check=True, env=env, cwd=args.scratch, stdout=subprocess.DEVNULL)
    return json.loads(out.read_bytes())


def r_measurement(args: argparse.Namespace, profile: str, scope: dict, protocol: str | None = None) -> dict:
    # One file per method and scope: two methods can carry the same scope id with different rows.
    dataset_file = args.scratch / f"{scope['method']}.{scope['id']}.dataset.json"
    if not dataset_file.exists():
        dataset_file.write_bytes(scope["dataset_bytes"])
    if sha256_file(dataset_file) != scope["dataset_sha256"]:
        raise ValueError(f"{scope['id']}: the dataset file differs from the sealed member")
    km = ev.PROFILES[profile]["family"] == ev.KM_FAMILY
    params = scope["params"] if km else None
    protocol = protocol or (ev.km_protocols(profile)[-1] if km else None)
    return {"dataset_file_sha256": scope["dataset_sha256"], "params": params, **({"protocol": protocol} if km else {}),
            "direct": r_run(args, "direct", args.direct_libraries, str(dataset_file), profile, params=params, protocol=protocol),
            "sdk": r_run(args, "sdk", args.sdk_libraries, str(dataset_file), profile, params=params, protocol=protocol)}


def seal_run(measurement: dict, scope: dict, profile: str, proof: dict, tarball: str, note: str | None) -> tuple[dict, dict]:
    """The third-party run of one measured protocol and its comparison with the scope's reference."""
    run = ev.third_party_run(measurement, scope["dataset"], profile, owner_proof=proof, sdk_tarball_sha256=tarball)
    protocol = ev.km_protocol(profile, measurement) if ev.PROFILES[profile]["family"] == ev.KM_FAMILY else None
    comparison = ev.scope_comparison(profile, run["outputs"][0]["values"], scope["reference"], atol=scope["atol"],
                                     label=scope["reference_operator"], note=note, protocol=protocol)
    comparison |= {"left": run["id"], "right": "python-reference"}
    return run, comparison


def measure(args: argparse.Namespace) -> None:
    lane, preview = args.lane.resolve(strict=True), args.preview.resolve(strict=True)
    methods, pins = FAMILIES[args.family], family_pins(args.family)
    if args.out.exists():
        raise FileExistsError(args.out)
    if sha256_file(args.native_library) != pins.library_sha256:
        raise ValueError("The native library is not the pinned Methods library")
    tarball = sha256_file(lane / "build" / "nirs4all_0.8.0.tar.gz")
    if tarball != checksums(lane)["build/nirs4all_0.8.0.tar.gz"]:
        raise ValueError("The R SDK tarball differs from the lane checksum")
    commit_file = lane / "logs" / "sdk-commit.txt"
    if commit_file.exists() and commit_file.read_text(encoding="utf-8").strip() != pins.sdk_commit:
        raise ValueError("The lane's SDK commit is not the pinned one")
    owner_report = json.loads(args.owner_report.read_bytes())
    owner_proof = {"wire": ev.WIRE, "lane": lane.name, "archives_verified": owner_report["archives"],
                   "report_sha256": sha256_file(args.owner_report), "sdk_commit": pins.sdk_commit,
                   "note": "the owner ran its own cases; this run repeats the entry point on the scope's exact dataset"}
    args.scratch.mkdir(parents=True, exist_ok=True)
    scopes = [scope for scope in scopes_of(preview, args.node, methods) if not args.only or scope["id"] in args.only]
    profiles = [name for name, spec in ev.PROFILES.items() if spec["method"] in methods]
    signatures = {profile: r_run(args, "signature", args.direct_libraries, profile) for profile in profiles}
    receipts, measurements = [], {}
    # The adapted run is the scope's third-party run. The raw stock default is another graph (no adapter step, another unit),
    # so it is sealed in a second collection: one collection holds one graph per language.
    sealed_cases, variant_cases = ({method: [] for method in methods} for _ in range(2))
    for scope in scopes:
        profile = ev.BY_METHOD[scope["method"]]
        refusal = ev.scope_refusal(profile, scope["params"], scope["dataset"])
        if refusal is None:
            km = ev.PROFILES[profile]["family"] == ev.KM_FAMILY
            forward = profile == "mdatools.prep.ref2km"
            difference = ev.scope_difference(profile, scope["params"], scope["dataset"])
            owners = [case for case in owner_report["cases"] if scope["id"] in case["equal_scopes"] and case["profile"] == profile] \
                if args.family == "kubelka" else []
            proof = owner_proof | ({"archive": owners[0]["archive"], "archive_sha256": owners[0]["archive_sha256"],
                                    "dataset_blocks_identical": True} if owners else {})

            # The forward runs under the named adapter; the stock default is a second run only where it differs.
            measurement = r_measurement(args, profile, scope, ev.PROTOCOL_CLIP if forward else None)
            run, comparison = seal_run(measurement, scope, profile, proof, tarball, None)
            sealed_cases[scope["method"]].append({"id": scope["id"], "inputs": scope["dataset"], "runs": [run],
                                                  "comparisons": [comparison]})
            record = {"protocol": ev.km_protocol(profile, measurement) if km else None,
                      "verified": ev.verify_measurement(measurement, scope["dataset"], profile),
                      "comparison": comparison, "difference": None, "owner_archive": proof.get("archive")}
            if forward and difference:
                raw = r_measurement(args, profile, scope, ev.PROTOCOL_RAW)
                raw_run, raw_comparison = seal_run(raw, scope, profile, proof, tarball, difference["reason"])
                variant_cases[scope["method"]].append({"id": scope["id"], "inputs": scope["dataset"], "runs": [raw_run],
                                                       "comparisons": [raw_comparison]})
                record["raw_default"] = {
                    "verified": ev.verify_measurement(raw, scope["dataset"], profile), "comparison": raw_comparison,
                    "difference": difference, "pair": ev.verify_variant_pair(measurement, raw, scope["dataset"], profile)}
            # Two methods can carry the same scope id: the key names the method too.
            measurements[f"{scope['method']}/{scope['id']}"] = record
            continue
        live = r_measurement(args, profile, scope) if refusal["kind"] == "domain" else None
        receipts.append(ev.refusal_receipt(profile, scope["id"], scope["params"], refusal, live, signatures[profile]))
    args.out.mkdir(parents=True)
    for name, groups in (("sealed", sealed_cases), ("sealed-raw-default", variant_cases)):
        scratch_out = args.scratch / name
        scratch_out.mkdir(parents=True, exist_ok=True)
        for method, cases in groups.items():
            if cases:
                collect({"method_id": method, "cases": cases}, "transform", scratch_out / method, runtime_paths(preview)[0],
                        args.node)
        if any(groups.values()):
            shutil.copytree(scratch_out, args.out / name)
    report = {"pins": pins.__dict__, "family": args.family, "owner_proof": owner_proof, "signatures": signatures,
              "measured": measurements, "refusals": receipts}
    if args.family == "scatter":
        report["snv_adoption_blockers"] = ev.snv_adoption_blockers([
            {"id": s["id"], "params": s["params"], "dataset": s["dataset"], "measured": False}
            for s in scopes if s["method"] == "preprocessing.scatter.snv"])
    write_json(args.out / "measurements.json", report)
    print(json.dumps({"sealed_cases": sum(map(len, sealed_cases.values())), "refusals": len(receipts),
                      "raw_default_variants": sum(map(len, variant_cases.values()))}))


def stage(args: argparse.Namespace) -> None:
    """Attach sealed third-party archives to a copy of the preview, verified by the production stager."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import spectral_pair

    preview = args.preview.resolve(strict=True)
    sealed_dirs = [path.resolve(strict=True) for path in args.sealed]
    methods = FAMILIES[args.family]
    if args.out.exists():
        raise FileExistsError(args.out)
    core = runtime_paths(preview)[0]
    args.out.mkdir(parents=True)
    shutil.copytree(preview / "runtime", args.out / "runtime")
    catalog = json.loads((preview / "index.json").read_bytes())
    staged = {method: catalog[method] for method in methods}
    for method in methods:
        shutil.copytree(preview / method, args.out / method)
    attached = []
    for method in methods:
        index_path = args.out / method / "comparison-index.json"
        recorded = json.loads(index_path.read_bytes())
        entry = staged[method]
        route = ev.PROFILES[ev.BY_METHOD[method]]["route"]
        for sealed in sealed_dirs if args.attach else []:
            if not (sealed / method / "comparison-index.json").exists():
                continue
            receipt = json.loads((sealed / method / "comparison-index.json").read_bytes())
            if receipt["method_id"] != method:
                raise ValueError(f"{method}: the sealed receipt names another method")
            for case in receipt["cases"]:
                target = next(item for item in recorded["cases"] if item["id"] == case["id"])
                for run in case["runs"]:
                    if run["id"] != route and run["id"] != route + ev.RAW_ROUTE_SUFFIX:
                        raise ValueError(f"{method}/{case['id']}: the sealed run {run['id']} is not a route of the profile")
                    if any(item["id"] == run["id"] for item in target["runs"]):
                        raise ValueError(f"{method}/{case['id']}: the third-party run {run['id']} is already attached")
                    for suffix in (".n4a", ".receipt.json"):
                        shutil.copy2(sealed / method / case["id"] / f"{run['id']}{suffix}",
                                     args.out / method / case["id"] / f"{run['id']}{suffix}")
                # With a second comparison, the pair's own row must name its operands, as the stager requires.
                pair = target["comparisons"][0]
                pair.setdefault("left", "python-binding")
                pair.setdefault("right", "python-reference")
                target["runs"] += case["runs"]
                target["comparisons"] += case["comparisons"]
                attached.append(f"{method}/{case['id']}/{case['runs'][0]['id']}")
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
        sub.add_argument("--family", choices=sorted(FAMILIES), required=True, help="the methods to run")
        if name != "stage":
            sub.add_argument("--lane", type=Path, required=True, help="the owner's evidence directory")
        if name == "measure":
            sub.add_argument("--owner-report", type=Path, required=True)
            sub.add_argument("--rscript", type=Path, required=True)
            sub.add_argument("--direct-libraries", required=True, help="R_LIBS of the package-only process")
            sub.add_argument("--sdk-libraries", required=True, help="R_LIBS of the SDK process, SDK library first")
            sub.add_argument("--native-library", type=Path, required=True)
            sub.add_argument("--scratch", type=Path, required=True)
            sub.add_argument("--only", action="append", default=[], help="measure only these scope ids (smoke runs)")
        if name == "stage":
            sub.add_argument("--sealed", type=Path, action="append", required=True,
                             help="a sealed directory of the measure step (sealed/, sealed-raw-default/); repeatable")
            sub.add_argument("--attach", action="store_true", help="attach the sealed runs; without it, copy only")
    args = parser.parse_args()
    with packaged_yaml(args.preview):
        args.handler(args)


if __name__ == "__main__":
    main()
