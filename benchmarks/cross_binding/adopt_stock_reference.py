"""Adopt a sealed stock R SDK run as the reference of a Methods scope, as a new derived stage.

The Kubelka-Munk scopes were sealed against an analytical NumPy reference whose output the stock callable reproduces
only as a standalone witness. The R SDK run of the stock callable (``r-mdatools-sdk``, role ``third_party``) is the
independent execution of that callable, so the maintainer authorized adopting it as the scope's reference. This tool
does it without editing any sealed archive and without bypassing the role or source identity:

* every promoted archive is a NEW archive (``r-mdatools-reference``, role ``reference``) whose dataset, recipe and
  held-out rows are the source archive's own members, byte for byte; its run record names the source archive and digest;
* the previous reference stays in the case as the analytical control, with its identity proof and its old C++ receipt
  recorded in ``reference-adoption.json`` (old -> new proof, bound to the case by digest);
* the Methods operand is compared with the stock rows at the binary32 storage of the operand, at the scope's tolerance;
* the superseded C++ receipt is removed from the derived case: the C++ campaign measures it again against the new reference.

``adopt`` writes the derived preview; ``verify`` re-checks the proofs of a derived preview byte for byte.
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from benchmarks.cross_binding import r_external_transform_evidence as ev
from benchmarks.cross_binding.pipeline_qualification import collect, write_json
from benchmarks.cross_binding.run_r_external_transforms import (
    FAMILIES,
    packaged_yaml,
    read_records,
    runtime_paths,
    sha256_file,
)

PROOF = "reference-adoption.json"
MEMBERS = ("manifest.json", "dataset.json", "recipe.json", "result.json", "run.json")


def _members(archive: Path) -> dict:
    """The members of a sealed archive as parsed from its exact bytes (the Core reader returns JSON through JavaScript)."""
    with zipfile.ZipFile(archive) as container:
        return {name: json.loads(container.read(name)) for name in ("dataset.json", "recipe.json", "result.json", "run.json")} | {
            "bytes": {name: hashlib.sha256(container.read(name)).hexdigest() for name in MEMBERS}}


def verify_promotion(source: Path, adopted: Path, derived: dict) -> dict:
    """Prove that ``adopted`` is ``source`` under the reference role: the members that must not change do not, and the run
    record differs only by its role and the derivation record. Returns the digests the proof records."""
    one, two = _members(source), _members(adopted)
    for name in ev.ADOPTION_UNCHANGED:
        if one["bytes"][name] != two["bytes"][name]:
            raise ValueError(f"{adopted.name}: {name} differs from the sealed source archive")
    old, new = one["run.json"], two["run.json"]
    runtime = {key: value for key, value in new["runtime"].items() if key != "derived_from"}
    if (new["runtime"].get("derived_from") != derived or runtime != old["runtime"]
            or {**new, "role": old["role"], "runtime": runtime} != old
            or (new["role"], old["role"]) != ("reference", "third_party")):
        raise ValueError(f"{adopted.name}: the run record is not the source's with only the role and the derivation changed")
    return {"members_unchanged": {name: one["bytes"][name] for name in ev.ADOPTION_UNCHANGED},
            "source_run": {key: old[key] for key in ("method", "scenario", "mode", "role")},
            "adopted_run": {key: new[key] for key in ("method", "scenario", "mode", "role")}}


def _case_proof(method: str, item: dict, scenario: dict, root: Path, source: Path, adopted: Path, control: Path,
                comparison: dict, identity_sha256: str | None) -> dict:
    """The old -> new proof of one case: what it was, what it became and why the two are the same scope."""
    derived = ev.derivation(source.relative_to(root).as_posix(), sha256_file(source))
    return {
        "previous": {
            "reference_archive": control.relative_to(root).as_posix(), "reference_archive_sha256": sha256_file(control),
            "reference_row": scenario["reference"], "comparison": item["comparison"],
            "reference_identity": item.get("referenceIdentity"), "reference_identity_sha256": identity_sha256,
            "cpp_native": item.get("cppNative"),
        },
        "source": {"archive": derived["source_archive"], "archive_sha256": derived["source_archive_sha256"],
                   "route": ev.KM_ROUTE, "role": "third_party"},
        "adopted": {"archive": adopted.relative_to(root).as_posix(), "archive_sha256": sha256_file(adopted),
                    "route": ev.ADOPTED_ROUTE, "role": "reference", "derived_from": derived},
        "promotion": verify_promotion(source, adopted, derived),
        "comparison": comparison,
    }


def verify_adoption(root: Path, method: str, case: dict) -> dict:
    """Re-check the proof of one adopted case against the files it names; returns the proof record of the case."""
    receipt = case["referenceAdoption"]
    document = (root / receipt["proof"]).resolve()
    if not document.is_relative_to(root) or sha256_file(document) != receipt["sha256"]:
        raise ValueError(f"{method}/{case['id']}: the reference adoption proof differs from its digest")
    proof = json.loads(document.read_bytes())["cases"][case["id"]]
    adopted = (root / case["reference"]).resolve()
    if not adopted.is_relative_to(root) or proof["adopted"]["archive"] != case["reference"] or sha256_file(adopted) != proof["adopted"]["archive_sha256"]:
        raise ValueError(f"{method}/{case['id']}: the case reference is not the adopted archive of its proof")
    for name, digest in ((proof["source"]["archive"], proof["source"]["archive_sha256"]),
                         (proof["previous"]["reference_archive"], proof["previous"]["reference_archive_sha256"])):
        if sha256_file(root / name) != digest:
            raise ValueError(f"{method}/{case['id']}: {name} differs from the digest of the proof")
    if verify_promotion(root / proof["source"]["archive"], adopted, proof["adopted"]["derived_from"]) != proof["promotion"]:
        raise ValueError(f"{method}/{case['id']}: the promotion differs from its proof")
    return proof


def adopt(args: argparse.Namespace) -> None:
    preview = args.preview.resolve(strict=True)
    out, scratch = args.out.resolve(), args.scratch.resolve()
    methods = FAMILIES[args.family]
    if out.exists() or scratch.exists():
        raise FileExistsError(out if out.exists() else scratch)
    core = runtime_paths(preview)[0]
    catalog = json.loads((preview / "index.json").read_bytes())
    staged = {method: catalog[method] for method in methods}
    out.mkdir(parents=True)
    scratch.mkdir(parents=True)
    shutil.copytree(preview / "runtime", out / "runtime")
    summary = {}
    for method in methods:
        # The superseded C++ archives stay in the source preview; the campaign seals new ones against the new reference.
        shutil.copytree(preview / method, out / method, ignore=shutil.ignore_patterns("native-cpp"))
        index_path = out / method / "comparison-index.json"
        recorded = json.loads(index_path.read_bytes())
        entry = staged[method]
        jobs, proofs = [], {}
        for case in recorded["cases"]:
            source = out / method / case["id"] / f"{ev.KM_ROUTE}.n4a"
            pair = next(row for row in case["comparisons"] if "left" not in row or row["left"] == "python-binding")
            pair.setdefault("left", "python-binding")
            pair.setdefault("right", "python-reference")
            records = read_records([source, out / method / case["id"] / "python-binding.n4a"], preview, args.node)
            members = _members(source)
            if any(members["bytes"][f"{name}.json"] != digest for name, digest in records[0]["memberSha256"].items()):
                raise ValueError(f"{method}/{case['id']}: the parsed members differ from the Core-verified ones")
            run = ev.adopted_run(members, source.relative_to(out).as_posix(), sha256_file(source))
            (third,) = (row for row in case["comparisons"] if (row.get("left"), row.get("right")) == (ev.KM_ROUTE, "python-reference"))
            promoted = {**third, "left": ev.ADOPTED_ROUTE}
            stock = records[0]["result"]["outputs"][0]["values"]
            symbol = next(node["operator"] for node in members["recipe.json"]["pipeline"] if node["id"] == "transform")
            comparison = ev.reference_comparison(records[1]["result"]["outputs"][0]["values"], stock, atol=pair["atol"], symbol=symbol)
            jobs.append({"id": case["id"], "inputs": members["dataset.json"], "runs": [run], "comparisons": [promoted]})
            case["_comparison"] = comparison
        collect({"method_id": method, "cases": jobs}, "transform", scratch / method, core, args.node)
        sealed = json.loads((scratch / method / "comparison-index.json").read_bytes())
        for case in recorded["cases"]:
            (route,) = next(item for item in sealed["cases"] if item["id"] == case["id"])["runs"]
            for suffix in (".n4a", ".receipt.json"):
                shutil.copy2(scratch / method / case["id"] / f"{ev.ADOPTED_ROUTE}{suffix}",
                             out / method / case["id"] / f"{ev.ADOPTED_ROUTE}{suffix}")
            case["runs"].append(route)
            comparison = case.pop("_comparison")
            third = next(row for row in case["comparisons"] if (row.get("left"), row.get("right")) == (ev.KM_ROUTE, "python-reference"))
            case["comparisons"] += [comparison, {**third, "left": ev.ADOPTED_ROUTE}]
        write_json(index_path, recorded)
        identity = out / method / "reference-identity.json"
        for case in recorded["cases"]:
            scenario = next(item for item in entry["scenarios"] if item["id"] == case["id"])
            item = next(item for item in entry["cases"] if item["id"] == case["id"])
            from benchmarks.cross_binding.stage_spectral_sdk_preview import (
                spectral_pair,
            )

            verified, verified_case = spectral_pair(out / method, method, case, core, args.node)
            comparison = next(row for row in case["comparisons"] if (row.get("left"), row.get("right")) == ("python-binding", ev.ADOPTED_ROUTE))
            directory = out / method / case["id"]
            proofs[case["id"]] = _case_proof(
                method, item, scenario, out, directory / f"{ev.KM_ROUTE}.n4a", directory / f"{ev.ADOPTED_ROUTE}.n4a",
                directory / "python-reference.n4a", comparison, sha256_file(identity) if identity.exists() else None)
            scenario.update(reference=verified["reference"], libraries=verified["libraries"], status=verified["status"])
            scenario["native"].update(referenceCheck=verified["native"]["referenceCheck"], referenceDelta=verified["native"]["referenceDelta"])
            control = {"archive": item["reference"], "comparison": item["comparison"]}
            for key in ("cppNative", "referenceIdentity"):
                item.pop(key, None)
            item.update(reference=verified_case["reference"], comparison=verified_case["comparison"],
                        libraryArchives=verified_case["libraryArchives"], scientificControl=control)
        write_json(out / method / PROOF, {"schema": ev.ADOPTION_SCHEMA, "method": method, "cases": proofs})
        digest = sha256_file(out / method / PROOF)
        for item in entry["cases"]:
            item["referenceAdoption"] = {"proof": f"{method}/{PROOF}", "sha256": digest}
            verify_adoption(out, method, item)
        summary[method] = sorted(proofs)
    write_json(out / "index.json", staged)
    print(json.dumps({"adopted": {method: len(cases) for method, cases in summary.items()}}))


def verify(args: argparse.Namespace) -> None:
    root = args.preview.resolve(strict=True)
    catalog = json.loads((root / "index.json").read_bytes())
    checked = 0
    for method in FAMILIES[args.family]:
        for case in catalog[method]["cases"]:
            verify_adoption(root, method, case)
            checked += 1
    print(json.dumps({"verified": checked}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("adopt", adopt), ("verify", verify)):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--preview", type=Path, required=True,
                         help="adopt: a preview carrying the sealed third-party runs (run_r_external_transforms stage --attach)")
        sub.add_argument("--family", choices=("kubelka",), default="kubelka")
        if name == "adopt":
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with packaged_yaml(args.preview):
        args.handler(args)


if __name__ == "__main__":
    main()
