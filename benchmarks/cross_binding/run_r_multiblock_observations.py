# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Seal and cold-replay multiblock observations through the installed R SDK."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.diagnostic_procedure_routes import (
    MULTIBLOCK_METHODS,
    R_MULTIBLOCK_ENGINE,
    R_MULTIBLOCK_PROFILE,
    R_MULTIBLOCK_ROUTE,
    matched_baseline,
)
from benchmarks.cross_binding.host_diagnostic_charts import (
    chart_output,
    host_comparisons,
    read_json,
)
from benchmarks.cross_binding.pipeline_qualification import collect, write_json
from benchmarks.cross_binding.run_r_diagnostic_cohort import (
    fingerprint,
    r_settings,
    read_verified,
    run_r,
)


def r_recipe(primary: dict) -> dict:
    """Keep the original named observation, block sizes and estimator options."""
    step, = primary["recipe"]["pipeline"]
    return {
        "language": "R", "engine": R_MULTIBLOCK_ENGINE, "profile": R_MULTIBLOCK_PROFILE,
        "pipeline": [{"id": "observer", "operator": f"n4m:{primary['run']['method']}",
                      **{key: step[key] for key in ("operation", "blocks", "params")}}],
    }


def expected_inputs(dataset: dict, recipe: dict) -> dict:
    """Identify both effective row operands, including the calibration target when present."""
    holdout = recipe["pipeline"][0]["operation"] == "heldout_predict"
    fit, query = dataset["fit"], dataset["evaluate" if holdout else "fit"]
    return {
        "fit_ids": fit["sample_ids"], "output_ids": query["sample_ids"],
        "fit_x_sha256": fingerprint(fit["x"]), "output_x_sha256": fingerprint(query["x"]),
        "fit_y_sha256": None if fit["y"] is None else fingerprint(fit["y"]),
        "entrypoint": "nirs4all::nirs4all_fit_role_recipe" if holdout else "nirs4all::nirs4all_fit",
    }


def _projection(report: dict, template: dict, request: dict) -> tuple[dict, dict]:
    audit = expected_inputs(request["dataset"], request["recipe"])
    if report["id"] != request["id"] or any(report[key] != value for key, value in audit.items()):
        raise ValueError(f"{request['id']}: the R SDK observed different inputs")
    values = report["result"]["values"]
    rows, cols = report["result"]["shape"]
    projected = chart_output([{"name": template["name"], "kind": "double_matrix", "rows": rows, "cols": cols,
                               "values": [values[start:start + cols] for start in range(0, len(values), cols)]}],
                             template, audit["output_ids"])
    return projected, audit


def qualify(args, out: Path) -> list[dict]:
    settings = r_settings(args)
    settings["provenance"]["scope"] = "R SDK multiblock calibration observations and held-out predictions"
    index = read_json(args.preview / "index.json")
    library = hashlib.sha256(args.native_library.read_bytes()).hexdigest()
    methods = {}
    jobs = []
    for method in MULTIBLOCK_METHODS:
        for case in index[method]["cases"]:
            primary, reference = (read_verified(args.preview / case[key], args.core_sdk, args.node)
                                  for key in ("native", "reference"))
            match = matched_baseline(primary, reference)
            if match["methods_library_sha256"] != library:
                raise ValueError(f"{case['id']}: Python and R must load the same native Methods build")
            jobs.append((method, case, primary, reference, match))
    plan = [{"id": case["id"], "dataset": primary["dataset"], "recipe": r_recipe(primary)}
            for _, case, primary, _, _ in jobs]
    original = run_r(settings, {"kind": "multiblock", "routes": plan})
    route = R_MULTIBLOCK_ROUTE
    for (method, case, primary, reference, match), request, report in zip(jobs, plan, original["runs"], strict=True):
        baseline, = primary["result"]["outputs"]
        output, audit = _projection(report, baseline, request)
        if original["runtime"]["native_sha256"] != library:
            raise ValueError("The installed R binding loaded another libn4m")
        runtime = {**original["runtime"], **settings["provenance"], "entrypoint": audit["entrypoint"],
                   "route_id": route.run_id, "methods_revision": match["methods_revision"],
                   "methods_version": primary["run"]["runtime"]["methods_version"],
                   "native_library_sha256": library, "matched_python_sdk": match,
                   "effective_inputs": audit, "field_projection": {output["name"]: output["name"]},
                   "execution_api": R_MULTIBLOCK_PROFILE, "checks": {"cold_replay": True}}
        run = {"id": route.run_id, "mode": "in-n4a", "role": "binding", "runtime": runtime,
               "recipe": request["recipe"], "outputs": [output]}
        comparisons = host_comparisons(output, primary, reference, route, case)
        if any(edge["status"] != "pass" for edge in comparisons):
            raise ValueError(f"{case['id']}: the R SDK result differs from the binding or reference")
        methods.setdefault(method, []).append({"id": case["id"], "inputs": request["dataset"],
                                               "runs": [run], "comparisons": comparisons})
    out.mkdir()
    sealed = []
    for method, cases in methods.items():
        collect({"method_id": method, "cases": cases}, "observer", out / method, args.core_sdk, args.node)
        sealed.extend(read_verified(out / method / case["id"] / f"{route.run_id}.n4a", args.core_sdk, args.node)
                      for case in cases)
    replay_plan = [{"id": archive["run"]["scenario"], "dataset": archive["dataset"], "recipe": archive["recipe"]}
                   for archive in sealed]
    replay = run_r(settings, {"kind": "multiblock", "routes": replay_plan})
    if original["runtime"] != replay["runtime"]:
        raise ValueError("The replay used another R runtime")
    proof = []
    for archive, request, report in zip(sealed, replay_plan, replay["runs"], strict=True):
        saved, = archive["result"]["outputs"]
        output, audit = _projection(report, saved, request)
        if output != saved or audit != archive["run"]["runtime"]["effective_inputs"]:
            raise ValueError(f"{request['id']}: cold R replay differs from the saved observation")
        proof.append({"case": request["id"], "archive_sha256": archive["sha256"], "cold_replay": True})
    write_json(out / "replay-verification.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "core-sdk", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("rscript", "r-libs", "r-sdk-revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(prefix="multiblock-r-", dir=args.out.parent) as temp:
        staged = Path(temp) / "observations"
        checks = qualify(args, staged)
        staged.rename(args.out)
    print(json.dumps({"executed": len(checks)}))


if __name__ == "__main__":
    main()
