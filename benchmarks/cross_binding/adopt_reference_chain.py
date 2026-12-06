# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Adopt a verified independent reference chain as the reference of the PLS-logistic classifier cases of a staged preview.

The staged preview is read only. The tool writes a new preview in which, for each listed case of the method, the sealed
reference chain archive of ``run_classification_reference_chain`` replaces the previous live reference and the n4m C++
pipeline operand. The previous reference stays in the case as a measured third-party row, the scikit-learn composition
keeps its numeric row against the new reference as an external warning, and the C++ comparison with the chain is
measured afterwards by ``run_cpp_pipeline_reference --kind classification`` (the same reference for the direct CLI
receipts of ``run_matched_classification_cpp --reference-chain`` and for the SDK archives).

Nothing is adopted automatically. A case is converted only when the chain archive of that very case, read through Core,
is a ``reference`` run of the same method, scenario, dataset and graph, reproduces its own direct run (digest), satisfies
its score equations, and agrees with the portable pipeline, the previous reference and the C++ pipeline run at the declared
tolerance of the case. The adopted reference is stated for the evaluated scopes only (the ``composition.scope`` text of the
row); it is not a claim that two packages are interchangeable in general.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path

from benchmarks.cross_binding.classification_third_party import (
    KKT_LIMIT,
    LOGISTIC,
    SLOPE_PENALTY,
    match_output_fields,
    outputs_sha256,
)
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import _project_external, _rebase_third_party
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    graph_shape,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_classification_reference_chain import (
    PROFILE,
    RUN_ID,
    shared_fields,
)
from benchmarks.cross_binding.run_classification_third_party import (
    cpp_archive,
    declared_tolerance,
)

LABELS = "Different predicted class labels"
CHAIN_NAME = "R pls and mgcv"
CHAIN_SHORT = "pls::simpls.fit then mgcv::gam(family = multinom)"
AGAINST = f"the {CHAIN_NAME} reference"
CLI_RECEIPT = "direct-receipt-r-reference.json"
SCOPE_TEXT = (
    "Stated for the PLS-logistic scopes evaluated with it only: SIMPLS scores of a one-hot response, a baseline-class "
    f"multinomial with free intercepts and a ridge penalty of {SLOPE_PENALTY:g} on the slopes. It is not a claim that "
    "R and any other implementation are interchangeable in general."
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(check: dict) -> str:
    """The labels and the declared field of a classification check, as the case rows describe them."""
    parts = []
    for field in check["fields"]:
        if "different_labels" in field:
            parts.append(f"{field['different_labels']} different labels")
        else:
            parts.append(f"{field['field'].replace('_', ' ')} max |Δ| {field['maximum_absolute_difference']:.3g}")
    text = ", ".join(parts)
    return text + (f" (tolerance {check['tolerance']:g})" if len(check["fields"]) > 1 else "")


def reference_row(chain: dict) -> dict:
    """The displayed reference of a case: the declared composition, with the versions its own process recorded."""
    versions = chain["run"]["runtime"]["reference_versions"]
    node = chain["recipe"]["pipeline"][1]
    return {
        "name": CHAIN_NAME, "language": "R", "symbol": node["operator"], "displaySymbol": CHAIN_SHORT,
        "version": f"pls {versions['pls']} / mgcv {versions['mgcv']}", "status": "measured",
        "composition": {
            "scope": SCOPE_TEXT,
            "components": [
                {"language": "R", "package": "pls", "version": versions["pls"], "callable": "pls::simpls.fit"},
                {"language": "R", "package": "mgcv", "version": versions["mgcv"], "callable": "mgcv::gam"},
            ],
        },
        "note": (f"R {versions['R']} through Rscript, sealed by the same Python SDK graph as the portable pipeline "
                 f"(nirs4all {chain['run']['runtime']['sdk_version']}) · Its direct run outside the graph reproduces "
                 f"the archived outputs byte for byte (digest {chain['run']['runtime']['direct_outputs_sha256'][:12]}) · "
                 "Baseline-class score equations of the fitted state hold to "
                 f"{chain['run']['runtime']['third_party_observation']['kkt_residual']:.2g} (limit {KKT_LIMIT:g}) · "
                 + ("Class probabilities are the multinomial inverse link of the chain's own scores (softmax with the "
                    "baseline class at zero) · " if chain["run"]["runtime"].get("derived_outputs") else "")
                 + SCOPE_TEXT),
    }


def verify_chain(label: str, case: dict, primary: dict, chain: dict, previous: dict, cpp: dict) -> dict:
    """Refuse a chain archive that is not the verified reference run of its case; return the three checks."""
    run, runtime = chain["run"], chain["run"]["runtime"]
    node = chain["recipe"]["pipeline"][1]
    observation = runtime.get("third_party_observation") or {}
    if (run["role"] != "reference" or run["mode"] != "in-n4a" or run["method"] != LOGISTIC
            or run["scenario"] != primary["run"]["scenario"] or chain["datasetSha256"] != primary["datasetSha256"]
            or graph_shape(chain["recipe"], "test") != graph_shape(primary["recipe"], "test")
            or node["operator"] != PROFILE.call or node["params"] != primary["recipe"]["pipeline"][1]["params"]
            or node["observation"] != primary["recipe"]["pipeline"][1]["observation"]):
        raise ValueError(f"{label}: the chain archive is not the reference run of this case")
    versions = runtime.get("reference_versions") or {}
    if not all(versions.get(key) for key in ("R", "pls", "mgcv")):
        raise ValueError(f"{label}: the chain archive does not record its R, pls and mgcv versions")
    outputs = chain["result"]["outputs"]
    own = [block for block in outputs if block["name"] in {"prediction_labels", node["observation"]}]
    if runtime.get("direct_outputs_sha256") != outputs_sha256(own):
        raise ValueError(f"{label}: the direct run of the chain differs from its SDK outputs")
    if [block["name"] for block in outputs] != [block["name"] for block in primary["result"]["outputs"]]:
        raise ValueError(f"{label}: the chain archive does not expose the fields of the portable archive")
    if match_output_fields(own, [block["name"] for block in outputs]) != outputs:
        raise ValueError(f"{label}: a derived field of the chain archive is not the inverse link of its scores")
    if not (observation.get("kkt_residual") is not None and observation["kkt_residual"] <= KKT_LIMIT):
        raise ValueError(f"{label}: the archived mgcv fit does not satisfy its score equations")
    tolerance = declared_tolerance(case)
    checks = {
        "pipeline": classification_check(primary["result"], chain["result"], tolerance, "python-binding", RUN_ID),
        "previous": classification_check(previous["result"], shared_fields(chain["result"], previous["result"]),
                                         tolerance, "python-reference", RUN_ID),
        "cpp": classification_check(cpp["result"], chain["result"], tolerance, "n4m-cpp-pipeline", RUN_ID),
    }
    failed = [name for name, check in checks.items() if check["status"] != "pass"]
    if failed:
        raise ValueError(f"{label}: the chain differs from {failed} beyond the declared tolerance {tolerance:g}")
    return checks


def _scipy_row(previous: dict, check: dict) -> dict:
    """The previous live reference, kept as a measured third-party row compared with the adopted reference."""
    versions = previous["run"]["runtime"]["reference_versions"]
    delta = ({"metric": f"Maximum per-class output difference vs {AGAINST}", "value": check["max_absolute_difference"],
              "tolerance": check["tolerance"]} if len(check["fields"]) > 1
             else {"metric": f"{LABELS} vs {AGAINST}", "value": check["fields"][0]["different_labels"], "tolerance": 0})
    return {
        "name": "SciPy", "symbol": previous["recipe"]["pipeline"][1]["operator"], "version": versions["scipy"],
        "language": "Python", "status": "measured", "referenceCheck": check["status"], "referenceDelta": delta,
        "note": (f"The previous live reference of this scope, run in the same Python SDK graph (nirs4all "
                 f"{previous['run']['runtime']['sdk_version']}) · Compared with {AGAINST}: {_summary(check)}"),
    }


def _native_note(note: str, summary: str) -> str:
    """Replace the comparison clause of a case's native row note by the one against the adopted reference."""
    clause = " · Compared with the reference: "
    if clause in note:
        head, _, rest = note.partition(clause)
        tail = rest.partition(" · Binding fields:")[2]
        return f"{head}{clause}{summary}" + (f" · Binding fields:{tail}" if tail else "")
    head = note.rpartition(" · ")[0]
    return f"{head} · Compared with the reference: {summary}"


def project_reference_chain(case, scenario, chain, previous, records, checks):
    """Project a verified R chain and rebase the comparison rows on that reference."""
    folder = Path(LOGISTIC) / case["id"]
    check = checks["pipeline"]
    old_reference = scenario["reference"]
    scenario["reference"] = reference_row(chain)
    native = scenario["native"]
    native.update(referenceCheck=check["status"],
                  referenceDelta={"metric": LABELS, "value": check["fields"][0]["different_labels"], "tolerance": 0},
                  note=_native_note(native["note"], _summary(check)))
    scenario["status"] = check["status"]
    case["comparison"] = {"metric": LABELS, "value": check["fields"][0]["different_labels"], "status": check["status"]}
    case["classOutputs"] = check["fields"]
    case["reference"] = (folder / f"{RUN_ID}.n4a").as_posix()
    for key in ("referenceScenario", "cppReference", "scientificControl", "directControls"):
        case.pop(key, None)
    scipy = _scipy_row(previous, classification_check(chain["result"], previous["result"],
                                                      declared_tolerance(case), RUN_ID, "python-reference"))
    if scenario["libraries"] or case.get("libraryArchives"):
        mgcv_rows = [index for index, row in enumerate(scenario["libraries"])
                     if row.get("language") == "R" and row.get("name") == "mgcv"]
        for index in reversed(mgcv_rows):  # the chain is now the reference itself, not a library comparison
            del scenario["libraries"][index]
            del case["libraryArchives"][index]
            del records[index]
        for row, record in zip(scenario["libraries"], records, strict=True):
            # Its earlier comparison named the previous live reference, which is no longer the reference of the scope.
            row["note"] = row["note"].replace(" · Compared with the live reference:",
                                              f" · Compared with the previous live reference ({old_reference['name']}):")
            _rebase_third_party(LOGISTIC, case, row, record, chain, declared_tolerance(case), against=AGAINST,
                                operand=RUN_ID)
    # The previous live reference stays attached to every converted case, plain or matched, as a measured third-party row.
    scenario["libraries"].append(scipy)
    case.setdefault("libraryArchives", []).append({"label": "SciPy SDK archive (previous reference)",
                                                   "path": (folder / "python-reference.n4a").as_posix(),
                                                   "sha256": previous["sha256"]})
    scenario["basisNote"] = (f"{scenario['basisNote']} The reference of this scope is the {CHAIN_NAME} chain declared in "
                             "its reference row, run on the same dataset, folds, rows and graph as the portable pipeline. "
                             f"The previous {old_reference['name']} reference is kept as a measured third-party row; the "
                             "direct C++ CLI and the C++ pipeline are compared with the chain.")


def verified_reference_chain(root, case, scenario, chain_path, cpp_path, sdk, node, *, cpp_receipt=None):
    """Re-read the retained operands and regenerate the reference comparison of a classifier scope."""
    folder = Path(LOGISTIC) / case["id"]
    paths = [root / case["native"], chain_path, root / case["reference"], cpp_path]
    if paths[2] != root / folder / "python-reference.n4a":
        raise ValueError(f"{folder}: unexpected previous reference archive")
    primary, chain, previous, cpp, *libraries = read_archives(
        [*paths, *(root / link["path"] for link in case.get("libraryArchives", []))], sdk, node,
    )
    cpp_run, source = cpp["run"], primary["run"]["runtime"]
    runtime = cpp_run["runtime"]
    if (not (is_cpp_pipeline_method(cpp["recipe"], cpp_run) or is_cpp_pipeline_reference(cpp["recipe"], cpp_run))
            or cpp_run["method"] != LOGISTIC or cpp["datasetSha256"] != primary["datasetSha256"]
            or runtime.get("source_archive_sha256") != primary["sha256"]
            or runtime.get("native_library_sha256") != source.get("native_library_sha256")
            or runtime.get("library_revision") != source.get("library_revision")
            or graph_shape(cpp["recipe"], "test") != graph_shape(primary["recipe"], "test")
            or cpp["recipe"]["pipeline"][-1]["params"] != primary["recipe"]["pipeline"][-1]["params"]):
        raise ValueError(f"{folder}: the C++ operand does not match the archived SDK graph and inputs")
    checks = verify_chain(folder.as_posix(), case, primary, chain, previous, cpp)
    project_reference_chain(case, scenario, chain, previous, libraries, checks)
    if cpp_receipt is not None:
        _project_external(LOGISTIC, {**deepcopy(case), "cppNative": cpp_receipt}, deepcopy(scenario),
                          primary, cpp, chain, primary["run"]["runtime"]["library_revision"])
    return chain, checks


def convert_case(root: Path, out: Path, method: str, case: dict, scenario: dict, chain_dir: Path, core_sdk: Path,
                 node: str, cli: Path | None) -> dict:
    """Rewrite one staged case in place (``case`` and ``scenario`` belong to the new index)."""
    chain_path = chain_dir / method / Path(case["native"]).parent.name / f"{RUN_ID}.n4a"
    folder = Path(method) / case["id"]
    chain, checks = verified_reference_chain(root, case, scenario, chain_path, cpp_archive(root, method, case),
                                             core_sdk, node)
    target = out / folder / chain_path.name
    shutil.copyfile(chain_path, target)
    shutil.copyfile(chain_path.with_suffix(".receipt.json"), target.with_suffix(".receipt.json"))
    if cli is not None and case.get("matchedReceipt"):
        attach_direct(out, folder, case, cli, chain, node)
    return {"case": case["id"], "chain_sha256": chain["sha256"], "checks": {k: v["status"] for k, v in checks.items()}}


def attach_direct(out: Path, folder: Path, case: dict, cli: Path, chain: dict, node: str) -> None:
    """Record the direct C++ receipt measured against the chain beside its matched case."""
    scenario = case["id"].removesuffix("-matched-routes")
    summaries = [path for path in cli.glob("*/native-cpp.json")
                 if json.loads(path.read_bytes())["scenario"] == scenario]
    if len(summaries) != 1:
        raise ValueError(f"{case['id']}: expected one direct C++ measurement of {scenario}, found {len(summaries)}")
    summary = json.loads(summaries[0].read_bytes())
    if (summary["reference_run"] != "r-reference" or summary["reference_archive_sha256"] != chain["sha256"]
            or summary["dataset_sha256"] != chain["datasetSha256"] or not summary["cpp_pipeline_exact_replay"]):
        raise ValueError(f"{case['id']}: the direct C++ measurement does not use this reference chain")
    receipt = summaries[0].parent / "evidence" / "comparison-index.json"
    (source,) = json.loads(receipt.read_bytes())["cases"]
    relative = folder / "native-cpp" / CLI_RECEIPT
    (out / relative).parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("rb") as origin, (out / relative).open("xb") as target:
        shutil.copyfileobj(origin, target)
    case["directControls"] = {
        "receipt": relative.as_posix(), "sha256": _sha(out / relative),
        "comparisons": [{key: row[key] for key in ("comparison_kind", "left", "right", "status")}
                        for row in source["comparisons"] if row["left"].startswith("cli-cpp-")],
    }


def adopt(preview: Path, chain_dir: Path, cli: Path | None, out: Path, core_sdk: Path, node: str) -> list[dict]:
    index = json.loads((preview / "index.json").read_bytes())
    work = out.with_name(out.name + ".tmp")
    copy = os.link if preview.stat().st_dev == out.parent.stat().st_dev else shutil.copy2
    shutil.copytree(preview, work, copy_function=copy)
    entry = index[LOGISTIC]
    scenarios = {row["id"]: row for row in entry["scenarios"]}
    converted = []
    for case in entry["cases"]:
        if case.get("kind") != "classification" or not cpp_archive(preview, LOGISTIC, case).is_file():
            raise ValueError(f"{LOGISTIC}/{case['id']}: expected a classification case with its C++ pipeline reference")
        converted.append(convert_case(preview, work, LOGISTIC, case, scenarios[case["id"]], chain_dir, core_sdk,
                                      node, cli))
    # The copy hard-links the preview's files: rewrite the index as a new file, never through the link.
    (work / "index.json").unlink()
    write_json(work / "index.json", index)
    work.rename(out)
    return converted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--chain", required=True, type=Path, help="--out of run_classification_reference_chain")
    parser.add_argument("--cli", type=Path, help="--out of run_matched_classification_cpp --reference-chain")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    converted = adopt(args.preview.resolve(strict=True), args.chain.resolve(strict=True),
                      args.cli.resolve(strict=True) if args.cli else None, args.out.resolve(), args.core_sdk, args.node)
    print(json.dumps({"preview": str(args.out), "converted": converted}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
