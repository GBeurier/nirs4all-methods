"""Join reference and SDK receipts only on exact operand commitments."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from captured_profile_hosts import projection
from measure import case, fields, observation, project_scope
from reference_tasks import digest


def join(record, observations, revision):
    sdk = record["sdk"]
    projected = defaultdict(list)
    times = []
    ids = []
    for step in record["steps"]:
        measured = observations[step["key"]]
        if (
            measured["sdk"] != sdk
            or measured["operand_sha256"] != step["operand_sha256"]
        ):
            raise ValueError("SDK request or language differs")
        if measured["status"] != "measured":
            raise ValueError(measured["reason"])
        raw = measured["output"]
        if record["method"] == "utilities.sweep" and "candidate_scores" in raw:
            raw = dict(
                raw, ridge_heldout_rmse=np.asarray(raw["candidate_scores"])[:, 3]
            )
        if record["method"].endswith(".ranking") and "summary" in raw:
            summary = raw["summary"][0]
            raw = dict(
                raw,
                average_ranks=np.asarray(raw["candidates"])[:, 2],
                friedman_statistic=summary[4],
                friedman_p_value=summary[8],
            )
        if "r2_significand" in raw and raw["r2_significand"] != "NaN":
            raw = dict(
                raw, r_squared=np.ldexp(raw["r2_significand"], int(raw["r2_exponent"]))
            )
        if record["method"] == "preprocessing.derivatives.second_derivative" and any(
            f["name"] == "interior" for f in step["fields"]
        ):
            raw = dict(raw, transform=np.asarray(raw["transform"])[:, 2:-2])
        reports = []
        for f in step["fields"]:
            if f["source"] not in raw:
                continue
            value = np.asarray(raw[f["source"]])
            if value.size != np.prod(f["shape"]):
                # An observed cardinality mismatch belongs to the output contract.
                f = dict(f, shape=list(value.shape))
            reports.append(f)
        if not reports:
            raise ValueError("No matching named SDK output")
        for name, val in projection(raw, reports).items():
            if projected[name] and not step["concatenate"]:
                raise ValueError("duplicate SDK output")
            projected[name].append(val)
        times.append(measured)
        ids.extend(measured["ids"])
    observed = {
        k: np.concatenate(v) if len(v) > 1 else v[0] for k, v in projected.items()
    }
    reference = record["output"]
    actual = fields(observed)
    if isinstance(reference, list):
        omitted = [f["name"] for f in reference if f["name"] not in observed]
    else:
        omitted = []
    if isinstance(reference, dict) and "values" in reference:
        primary = actual[0]
        if "sample_ids" in reference and reference["sample_ids"] != ids:
            raise ValueError("reference and SDK identity order differ")
        actual = {**primary, "name": reference.get("name", "values")}
        if "sample_ids" in reference:
            actual["sample_ids"] = ids
    method = record["method"]
    entry = {
        "python": "nirs4all.run / analyze",
        "r": "nirs4all_run_pipeline / nirs4all_analyze",
        "octave": "nirs4all.runPipeline / runProcedure",
    }[sdk]
    native = observation(
        "sdk-" + sdk,
        "native",
        "n4m via " + sdk,
        sdk,
        actual,
        sum(t["operator_ns"] for t in times) / 1e6,
        sdk_execution=dict(
            recipe_format="json",
            entry_point=entry,
            recipe_sha256=digest([t["recipe_sha256"] for t in times]),
        ),
        timing_scope="Public SDK catalog call, including native execution and output capture",
    )
    if "conditioning_inputs" in record:
        native["conditioning_inputs"] = record["conditioning_inputs"]
    external = observation(
        "sdk-reference",
        "reference",
        record["implementation"],
        {"python": "Python", "r": "R", "octave": "GNU Octave"}[sdk],
        reference,
        record["operator_ns"] / 1e6,
        version=record["version"],
        reference_id=record["reference_id"],
        reference_role=record["reference_role"],
        sdk_execution=dict(
            recipe_format="json",
            entry_point=record["implementation"],
            recipe_sha256=record["key"],
        ),
        timing_scope="Stock callback including adapter overhead unless a package clock is available",
    )
    external["language"] = record.get("language", external["language"])
    row = case(
        method,
        record["scenario"],
        record["fixture_sha256"],
        revision,
        [native, external],
    )
    row["fixture_domain"] = record.get("fixture_domain", "other")
    row["runs"] = {"cli": [], "sdk": [native, external]}
    for run in (native, external):
        run["mode"] = "sdk"
    for edge in row["comparisons"]:
        edge["mode"] = "sdk"
    scope = project_scope(row, validate_outputs=True, preserve_retired_controls=True)
    scope["sdk"] = sdk
    scope["omitted_reference_fields"] = omitted
    scope["input_sha256"] = [s["operand_sha256"] for s in record["steps"]]
    scope["timings_ns"] = {
        "native": {
            "operator": sum(t["operator_ns"] for t in times),
            "pipeline": sum(t["pipeline_ns"] for t in times),
        },
        "reference": {
            "operator": record["operator_ns"],
            "pipeline": record["pipeline_ns"],
        },
    }
    return scope


def load(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def project(args):
    groups = defaultdict(list)
    failures = []
    for path in sorted((args.root / "pairs").glob("*.references")):
        observed = {}
        for sdk in ("python", "r", "octave"):
            file = args.root / "hosts" / (path.stem + "." + sdk)
            if file.is_file():
                for obs in load(file):
                    if obs["key"] in observed:
                        raise ValueError("repeated SDK receipt " + obs["key"])
                    observed[obs["key"]] = obs
        for record in load(path):
            try:
                scope = join(record, observed, args.revision)
                groups[record["sdk"]].append(scope)
            except (TypeError, KeyError, ValueError, IndexError) as err:
                failures.append(
                    dict(
                        lane=path.stem,
                        method=record["method"],
                        scenario=record["scenario"],
                        sdk=record["sdk"],
                        reference_id=record["reference_id"],
                        reason=str(err),
                    )
                )
    (args.root / "unscored.json").write_text(json.dumps(failures, indent=2) + "\n")
    for sdk, rows in groups.items():
        (args.root / (sdk + ".json.gz")).write_bytes(
            gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
        )
        print(
            sdk,
            len(rows),
            len({(r["method"], r["runs"][1]["reference_id"]) for r in rows}),
        )
    print("Unscored:", len(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    project(parser.parse_args())
