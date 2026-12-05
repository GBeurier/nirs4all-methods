# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Write host receipts for sealed R SDK sample-augmentation archives.

The R SDK seals each run itself (owner ``nirs4all-r``; see ``r_augmentation_evidence``). This tool
pairs every sealed run with the Python SDK binding archive of the same method and scenario in a
staged preview, opens both through Core (each under its own wire), computes the shared elementwise
comparison of their generated rows by origin lineage, and writes one ``comparison-index.json`` per
scope beside a byte copy of the archive. ``stage_spectral_sdk_preview --spectral-host-replays`` then
verifies and attaches the receipts. Nothing is re-sealed, rewritten or computed again: the R rows
are the R SDK's and the comparator is the shared one.

Before a receipt is written, the collector also checks facts that need the whole scope, not one
archive: the exact R SDK commit and n4m build it was told to expect, the declared axis forwarding
against the Methods catalog, the scenario's partition and tolerance, and that the same rows equal the
independent reference (scenario tolerance) and the C++ pipeline reference (exactly), by origin.
A scope that fails any check gets no receipt and is listed as refused.
"""

from __future__ import annotations

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

import yaml

from benchmarks.cross_binding.matched_route_evidence import GENERATED_ROWS_KIND, edge
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    R_AUGMENTATION_WIRE,
    path_key,
    read_archives,
    write_json,
)

ARCHIVE = "r-sdk-binding.n4a"
RUN_ID = "r-sdk-binding"
FOLDER = "r-sdk"
PROTOCOL = "python-sdk-generated-calibration-v1"
CATALOG = Path(__file__).resolve().parents[2] / "catalog" / "methods"


def declared_axis(method: str) -> str:
    """The owner's axis input of an augmenter: ``required``, ``optional`` or ``none``."""
    entry = yaml.safe_load((CATALOG / f"{method}.yaml").read_text(encoding="utf-8"))
    return ((entry.get("estimator") or {}).get("inputs") or {}).get("axis", "none")


def r_archives(runs: list[Path]) -> dict[tuple[str, str], Path]:
    """Sealed R runs by (method, scenario), from ``<run dir>/<method>/<scenario>/r-sdk-binding.n4a``."""
    found: dict[tuple[str, str], Path] = {}
    for root in runs:
        for archive in sorted(root.glob(f"*/*/{ARCHIVE}")):
            key = (path_key(archive.parent.parent.name), path_key(archive.parent.name))
            if key in found:
                raise ValueError(f"{key[0]}/{key[1]}: sealed twice ({found[key]} and {archive})")
            found[key] = archive
    return found


def _outputs(record: dict) -> dict:
    return {"outputs": record["result"]["outputs"]}


def collect(preview: Path, runs: list[Path], out: Path, sdk: Path, node: str, *, sdk_commit: str,
            library_sha256: str, revision: str, only: set[tuple[str, str]] | None = None) -> dict:
    """Write the receipts and return the report: attached scopes, refusals and the audit of each."""
    index = json.loads((preview / "index.json").read_bytes())
    sealed = r_archives(runs)
    indexed = {(method, case["id"]): case for method, entry in index.items() for case in entry["cases"]
               if case.get("kind") == "spectra" and str(method).startswith("augmentation.")}
    selected = sorted(only) if only is not None else sorted(indexed)
    if only is None and set(sealed) != set(indexed):
        raise ValueError(f"R runs and indexed scopes differ: only R {sorted(set(sealed) - set(indexed))[:3]}, "
                         f"only indexed {sorted(set(indexed) - set(sealed))[:3]}")
    report = {"attached": [], "refused": []}
    for method, scenario in selected:
        refusal = _collect_scope(preview, out, sdk, node, index, indexed[method, scenario], method, scenario,
                                 sealed.get((method, scenario)), sdk_commit, library_sha256, revision)
        if isinstance(refusal, str):
            report["refused"].append({"method": method, "scenario": scenario, "reason": refusal})
        else:
            report["attached"].append(refusal)
    return report


def _collect_scope(preview, out, sdk, node, index, case, method, scenario, source, sdk_commit, library_sha256, revision):
    if source is None:
        return "no sealed R run"
    scenario_row = next(row for row in index[method]["scenarios"] if row["id"] == scenario)
    native_path = preview / case["native"]
    reference_path = preview / case["reference"]
    cpp = case.get("cppReference")
    paths = [native_path, reference_path, *([preview / cpp["archive"]] if cpp else []), source]
    wires = [METHODS_WIRE] * (len(paths) - 1) + [R_AUGMENTATION_WIRE]
    records = read_archives(paths, sdk, node, wires=wires)
    native, reference, archived = records[0], records[1], records[-1]
    cpp_record = records[2] if cpp else None
    runtime = archived["run"]["runtime"]
    route = native["run"].get("id", native_path.stem)
    problems = []
    if runtime.get("sdk_git_commit") != sdk_commit or runtime.get("sdk_source_dirty") != "0":
        problems.append("R SDK commit differs from the expected clean commit")
    if (runtime.get("native_library_sha256") != library_sha256 or runtime.get("library_revision") != revision
            or native["run"]["runtime"].get("native_library_sha256") != library_sha256):
        problems.append("Methods build or revision differs from the expected candidate")
    if (case.get("partition") != "generated_calibration" or case.get("language") != "Python"
            or case["comparison"]["status"] != "pass" or scenario_row.get("comparisonProtocol") != PROTOCOL):
        problems.append("the indexed scope is not a passing Python generated-calibration scope")
    if scenario_row["native"]["referenceDelta"].get("tolerance") != case.get("tolerance"):
        problems.append("the scenario and the case record different tolerances")
    forwarded = archived["recipe"]["pipeline"][0]["axis"] is not None
    declared = declared_axis(method)
    if (declared == "required" and not forwarded) or (declared == "none" and forwarded):
        problems.append(f"axis forwarding contradicts the catalog ({declared})")
    if problems:
        return "; ".join(problems)
    comparison = edge({route: _outputs(native), RUN_ID: _outputs(archived)}, route, RUN_ID, GENERATED_ROWS_KIND,
                      {"atol": 0.0, "rtol": 0.0}, binary32_right=True)
    comparison["left_archive_sha256"] = native["sha256"]
    audit = {"reference_max_abs": None, "cpp_max_abs": None}
    tolerance = case["tolerance"]
    reference_check = edge({"python-reference": _outputs(reference), RUN_ID: _outputs(archived)}, "python-reference",
                           RUN_ID, GENERATED_ROWS_KIND, {"atol": tolerance, "rtol": 0.0}, binary32_right=True)
    audit["reference_max_abs"] = reference_check["max_abs_error"]
    checks = [comparison, reference_check]
    if cpp_record is not None:
        cpp_check = edge({"cpp": _outputs(cpp_record), RUN_ID: _outputs(archived)}, "cpp", RUN_ID,
                         GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)
        audit["cpp_max_abs"] = cpp_check["max_abs_error"]
        checks.append(cpp_check)
    if any(check["status"] != "pass" for check in checks):
        return "generated rows differ: " + ", ".join(f"{c['left']}={c['max_abs_error']:.3g}" for c in checks
                                                     if c["status"] != "pass")
    directory = out / method / scenario
    if directory.exists():
        raise FileExistsError(directory)
    (directory / FOLDER).mkdir(parents=True)
    target = directory / FOLDER / ARCHIVE
    shutil.copyfile(source, target)
    if sha256(target.read_bytes()).hexdigest() != archived["sha256"]:
        raise ValueError(f"{method}/{scenario}: the archive copy differs from the sealed run")
    host = {"id": scenario,
            "runs": [{"id": RUN_ID, "mode": "in-n4a", "role": "binding", "wire": R_AUGMENTATION_WIRE,
                      "runtime": runtime, "archive": f"{FOLDER}/{ARCHIVE}"}],
            "comparisons": [comparison]}
    write_json(directory / "comparison-index.json", {"method_id": method, "cases": [host]})
    return {"method": method, "scenario": scenario, "seed": runtime["seed"], "archive_sha256": archived["sha256"],
            "python_binding_sha256": native["sha256"], "forwarded_axis": forwarded, "declared_axis": declared,
            "binding_max_abs": comparison["max_abs_error"], "tolerance": tolerance, **audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True, help="staged preview that holds the Python scopes")
    parser.add_argument("--r-runs", type=Path, action="append", required=True,
                        help="run directory of <method>/<scenario>/r-sdk-binding.n4a (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--sdk-commit", required=True, help="the exact clean R SDK commit")
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--revision", required=True, help="the Methods revision of the library")
    parser.add_argument("--scope", action="append", default=[], metavar="METHOD/SCENARIO",
                        help="restrict to these scopes (otherwise every indexed augmentation scope must have a run)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.report.exists():
        raise FileExistsError(args.out if args.out.exists() else args.report)
    only = {tuple(item.split("/", 1)) for item in args.scope} or None
    args.out.mkdir(parents=True)
    report = collect(args.preview, args.r_runs, args.out, args.core_sdk, args.node, sdk_commit=args.sdk_commit,
                     library_sha256=args.library_sha256, revision=args.revision, only=only)
    write_json(args.report, report)
    print(json.dumps({"attached": len(report["attached"]), "refused": len(report["refused"])}))
    raise SystemExit(1 if report["refused"] else 0)


if __name__ == "__main__":
    main()
