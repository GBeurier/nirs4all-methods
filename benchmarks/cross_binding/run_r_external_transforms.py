"""Read the sealed runs of stock R package transforms through the R SDK on the exact datasets of Methods scopes.

``owner``    verify the owner's sealed archives (wire ``nirs4all-r.external-transform-qualification``) against the
             lane checksums and their own direct-process records, and report which Methods scope datasets they equal.
``stage``    splice the sealed archives into a copy of the preview through the production stager's own verification.

The runs come from SDK releases that had these transforms as named steps. The present SDK has none: a stock transform
is a ``nirs4all_controller``, as in ``benchmarks/campaign/host_controllers.R``.

Nothing here edits an archive, widens a tolerance or touches a numerical kernel. R, the SDK library and the native
library of a run are in its record; the evidence module pins what they must be.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding.pipeline_qualification import (
    read_archives,
    write_json,
)

FAMILIES = {
    "scatter": ("preprocessing.scatter.snv", "preprocessing.scatter.msc"),
    "kubelka": ("preprocessing.signal_conversion.kubelka_munk", "preprocessing.signal_conversion.from_kubelka_munk"),
}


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
            (comparison,) = (row for row in case["comparisons"]
                             if row.get("left") in (None, "python-binding")
                             and row.get("right") in (None, "python-reference"))
            jobs.append((method, case["id"], comparison["atol"]))
    archives = [preview / method / scope / "python-reference.n4a" for method, scope, _ in jobs]
    bindings = [archive.with_name("python-binding.n4a") for archive in archives]
    records = read_records([*archives, *bindings], preview, node)
    scopes = []
    for (method, scope, atol), archive, record, binding in zip(
        jobs, archives, records[:len(jobs)], records[len(jobs):], strict=True
    ):
        with zipfile.ZipFile(archive) as container:
            raw = container.read("dataset.json")
        if hashlib.sha256(raw).hexdigest() != record["datasetSha256"] or record["datasetSha256"] != binding["datasetSha256"]:
            raise ValueError(f"{method}/{scope}: the binding and reference must share the sealed dataset member")
        (step,) = (node for node in record["recipe"]["pipeline"] if node["id"] == "transform")
        # The Core reader returns JSON through JavaScript, which turns 4100.0 into 4100: the sealed dataset must be
        # parsed from the exact member bytes, or its digest would differ from the scope's.
        scopes.append({"method": method, "id": scope, "atol": atol, "dataset": json.loads(raw),
                       "dataset_bytes": raw, "dataset_sha256": record["datasetSha256"], "params": step["params"],
                       "reference": record["result"]["outputs"][0], "reference_operator": step["operator"],
                       "reference_archive_sha256": record["sha256"], "binding": binding})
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
    for name, handler in (("owner", owner), ("stage", stage)):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--preview", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--family", choices=sorted(FAMILIES), required=True, help="the methods to read")
        if name == "owner":
            sub.add_argument("--lane", type=Path, required=True, help="the owner's evidence directory")
        if name == "stage":
            sub.add_argument("--sealed", type=Path, action="append", required=True,
                             help="a sealed directory (sealed/, sealed-raw-default/); repeatable")
            sub.add_argument("--attach", action="store_true", help="attach the sealed runs; without it, copy only")
    args = parser.parse_args()
    with packaged_yaml(args.preview):
        args.handler(args)


if __name__ == "__main__":
    main()
