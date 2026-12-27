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


def support_reference(field, columns):
    """Match the stock support to transformed feature IDs, without claiming a ranking."""
    indices = np.asarray(field["values"])
    if any(
        v.ndim != 1
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
        or not np.equal(v, np.trunc(v)).all()
        for v in (indices, columns)
    ):
        raise ValueError("Expected integer feature IDs")
    if np.any(columns[1:] <= columns[:-1]):
        raise ValueError("SDK feature IDs must follow source column order")
    if np.unique(indices).size != indices.size:
        raise ValueError("Duplicate reference feature IDs")
    return dict(field, values=np.sort(indices).tolist())


def join(record, observations, revision, operands=None):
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
        if record["method"] == "preprocessing.baselines.beads":
            from sdk_runner import matrix

            x = matrix(operands[step["key"]]["request"]["inputs"]["X"])
            raw = dict(raw, baseline=x - np.asarray(raw["transform"]))
        if record["method"] == "model_selection.relative_gain":
            names = (
                "n",
                "mean_gain",
                "sample_sd",
                "pooled_gain",
                "standard_error",
                "tau_squared",
                "q",
                "i_squared",
            )
            raw = dict(raw, paired_gains=[raw[name] for name in names])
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
        if any(f["source"] == "unit_contrasts" for f in step["fields"]):
            y = np.asarray(raw["predict"]).ravel()
            raw = dict(raw, unit_contrasts=y[1:] - y[0])
        if any(f["source"] == "unit_direction" for f in step["fields"]):
            y = np.asarray(raw["predict"]).ravel()
            slope = y[1:] - y[0]
            raw = dict(raw, unit_direction=slope / np.linalg.norm(slope))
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
    if (
        record["method"] == "preprocessing.feature_selection.spectral_encoding"
        and "transform" in observed
    ):
        from composed import orient

        observed["transform"] = orient(observed["transform"])
    reference = record["output"]
    if isinstance(reference, dict) and "fields" in reference:
        reference = [dict(f, name=k) for k, f in reference["fields"].items()]
    support = {
        f["name"]
        for step in record["steps"]
        for f in step["fields"]
        if f["source"] == "selected_indices"
        and f["name"] in ("selected", "selected_indices")
    }
    if support and isinstance(reference, list):
        reference = [
            support_reference(f, observed[f["name"]])
            if f["name"] in support and f["name"] in observed
            else f
            for f in reference
        ]
    if record["method"] == "splitters.kennard_stone" and "test_membership" in observed:
        observed["test_membership"] = np.flatnonzero(observed["test_membership"])
    if "membership" in observed and record["method"] == "filters.x_outlier":
        observed["membership"] = observed["membership"].reshape(reference[0]["shape"])
    if record["method"] == "augmentation.random.random_x_op" and len(times) > 1:
        observed["X"] = observed["X"].reshape(reference[0]["shape"])
    # Component signs are arbitrary. Both arms are compared in the
    # orientation in which their largest absolute loading is positive.
    for name in ("joint_scores", "directions"):
        if name in observed and isinstance(reference, list):
            f = next(f for f in reference if f["name"] == name)

            def orient(x):
                x = np.asarray(x)
                return x * np.sign(x[np.argmax(abs(x), axis=0), np.arange(x.shape[1])])

            f["values"] = orient(f["values"]).tolist()
            observed[name] = orient(observed[name])
    actual = fields(observed)
    if isinstance(reference, list):
        # Archived diagnostic tensors store a flat buffer and explicit
        # dimensions. Recover the declared dimensions on both arms.
        reference = [
            dict(f, values=np.asarray(f["values"]).reshape(f["shape"]).tolist())
            if "shape" in f
            else f
            for f in reference
        ]
        omitted = [f["name"] for f in reference if f["name"] not in observed]
    else:
        omitted = []
    if isinstance(reference, dict) and "values" in reference:
        primary = actual[0]
        if reference.get("partition") == "generated_calibration":
            if reference["origin_ids"] != ids or reference[
                "origin_sample_indices"
            ] != list(range(len(ids))):
                raise ValueError("stock augmentation parents or order differ")
            # Generated sample names are local to the hosts. Compare by
            # parent ID after checking the one-child-per-parent contract.
            reference = dict(reference, sample_ids=ids)
        if "sample_ids" in reference and reference["sample_ids"] != ids:
            raise ValueError("reference and SDK identity order differ")
        actual = {**primary, "name": reference.get("name", "values")}
        if "sample_ids" in reference:
            actual["sample_ids"] = ids
    method = record["method"]
    if (
        method == "diagnostics.variance_components"
        and record["scenario"].startswith("balanced-")
        and operands
    ):
        from sdk_runner import matrix

        from benchmarks.cross_binding.published_references.variance_optimum import (
            balanced_reml_evidence,
        )

        inputs = operands[times[0]["key"]]["request"]["inputs"]
        vectors = {f["name"]: np.asarray(f["values"]).ravel() for f in reference}
        optimum = balanced_reml_evidence(
            matrix(inputs["X"]),
            inputs["groups"],
            {k: v.ravel() for k, v in observed.items()},
            vectors,
        )
        if optimum:
            actual, reference = (
                dict(
                    fields={f["name"]: f for f in collection},
                    convergence=[v[side] for v in optimum],
                )
                for side, collection in (("native", actual), ("reference", reference))
            )
    if (
        method == "model_selection.mixed_effects"
        and record["reference_role"] == "primary"
    ):
        from sdk_runner import matrix

        from benchmarks.cross_binding.diagnostics_live_evidence import mixed_convergence

        req = operands[times[0]["key"]]["request"]
        op = req["numerical"]
        data = dict(
            X=matrix(req["inputs"]["X"]),
            Y=np.asarray(op["response"]["y"]),
            group_matrix=np.column_stack([c["values"] for c in op["group_columns"]]),
        )

        def parameters(collection):
            return {f["name"]: np.asarray(f["values"]).ravel() for f in collection}

        evidence = (
            mixed_convergence(data, op, parameters(actual), parameters(reference)) or {}
        )
        actual, reference = (
            dict(
                fields={f["name"]: f for f in collection},
                convergence=evidence.get(side),
            )
            for side, collection in (("native", actual), ("reference", reference))
        )
    entry = {
        "python": "nirs4all_core.run_pipeline_json / run_procedure_json",
        "r": "nirs4all_run / nirs4all_command",
        "octave": "nirs4all.run / command",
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
        versions=record.get("versions", {}),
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
    # `mode` names the lane that the site reads. The reference of these lanes is
    # called directly in the language of the SDK, not through the SDK.
    for run, place in ((native, "sdk"), (external, "direct")):
        run.update(mode="sdk", executed_in=place)
    for edge in row["comparisons"]:
        edge["mode"] = "sdk"
        if record.get("measurement_only"):
            edge.update(status="measured", reason=record["measurement_only"])
    scope = project_scope(row, validate_outputs=True, preserve_retired_controls=True)
    scope["sdk"] = sdk
    if "kernel" in record:
        scope["kernel"] = record["kernel"]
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
        operands = {
            r["key"]: r
            for r in load(path.with_suffix(".tasks"))
            if r["method"]
            in (
                "diagnostics.variance_components",
                "preprocessing.baselines.beads",
                "model_selection.mixed_effects",
            )
        }
        controls = {}
        label = "compat-models" if path.stem == "dedicated-fit" else path.stem
        if label in (
            "compat-models",
            "reflectance-compat-models",
            "partial-outputs",
            "reflectance-partial-outputs",
        ):
            for c in json.loads((args.cli / "raw" / (label + ".json")).read_bytes())[
                "cases"
            ]:
                if c["comparisons"] and all(
                    e["status"] == "measured" for e in c["comparisons"]
                ):
                    controls[c["method"], c["scenario"], c["fixture_sha256"]] = (
                        c["comparisons"][0]["reason"] or "Out-of-domain probe"
                    )
        for record in load(path):
            record["measurement_only"] = controls.get(
                (record["method"], record["scenario"], record["fixture_sha256"])
            )
            try:
                scope = join(record, observed, args.revision, operands)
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
    extended = args.cli / "raw/extended.json"
    if extended.exists():

        def key(row):
            return (
                row["method"],
                row["scenario"],
                row["fixture_sha256"],
                row["revision"],
            )

        pending = {key(row) for row in json.loads(extended.read_bytes())["cases"]}
        for sdk in ("python", "r", "octave", "wasm"):
            for row in json.loads(
                (args.root / "extended" / f"{sdk}.json").read_bytes()
            ):
                if row["sdk"] != sdk or key(row) not in pending:
                    raise ValueError(f"Unpaired extended {sdk} fixture")
                pending.remove(key(row))
                groups[sdk].append(row)
        if pending:
            raise ValueError(f"Missing extended SDK fixtures: {pending}")
    (args.root / "unscored.json").write_text(json.dumps(failures, indent=2) + "\n")
    for sdk, rows in groups.items():
        for run in (run for row in rows for run in row["runs"]):
            run["executed_in"] = "sdk" if run["role"] == "native" else "direct"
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
    parser.add_argument("--cli", type=Path, required=True)
    project(parser.parse_args())
