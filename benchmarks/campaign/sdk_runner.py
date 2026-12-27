"""Submit fresh, language-matched reference fixtures to the Core catalog harness.

Use the actual SDK result, never the direct binding result, for scientific scoring.
A request contains only operands, parameters and identifiers, never expected arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def ids(n, prefix):
    return [f"{prefix}{7 * i + 3:06}" for i in range(n)]


def matrix(value):
    return np.array(value["data"], dtype=float).reshape(value["rows"], value["cols"])


def ordered_transport(task):
    """Preserve input order through the catalog's lexical origin ordering.

    Keep an injective map back to the exact reference IDs. Paired domains and
    fold records use the same calibration keys. Never reorder feature rows.
    """
    if "numerical" in task["request"]:
        return task, {}
    train = task.get("train_ids", [])
    query = task.get("query_ids", [])
    if train == sorted(train) and query == sorted(query):
        return task, {}
    if len(set(train)) != len(train) or len(set(query)) != len(query):
        raise ValueError("duplicate IDs")
    originals = list(dict.fromkeys(train + query))
    names = {original: f"{i:09}-{original}" for i, original in enumerate(originals)}
    encoded = dict(task, train_ids=[names[x] for x in train])
    if query:
        encoded["query_ids"] = [names[x] for x in query]
    return encoded, {value: key for key, value in names.items()}


def prepare(task, entry):
    from run import dataset

    name = task["method"]
    request = task["request"]
    inputs = request["inputs"]
    x = matrix(inputs["X"])
    n, width = x.shape
    train = task.get("train_ids", ids(n, "s"))
    if len(train) != n or len(set(train)) != n:
        raise ValueError("invalid calibration IDs")
    if "numerical" in request:
        return (
            dict(
                numerical=request["numerical"],
                sample_ids=train,
                source=dict(sample_ids=train, x=x.ravel().tolist(), cols=width),
            ),
            train,
            "numerical",
        )
    params = dict(request["params"])
    if name in ("augmentation.mixup.mixup", "augmentation.mixup.local_mixup"):
        # The DAG always owns and emits lineage for MixUp.
        params.pop("return_lineage", None)
    role = request.get("roles", ["procedure"])[0]
    role = {"transform": "transformer", "predict": "regressor"}.get(role, role)
    if role in ("predict_labels", "predict_proba"):
        role = "classifier"
    if role == "classifier" and "labels" in inputs:
        inputs = dict(inputs)
        y = np.asarray(inputs.pop("labels"), dtype=int).reshape(n, 1)
    else:
        y = matrix(inputs["Y"]) if "Y" in inputs else None
    if role == "procedure" and "augmenter" in entry.get("roles", ()):
        role = "augmenter"
    if role == "procedure":
        op = dict(method_id=name, params=params, sample_ids=train)
        if y is not None:
            op["y"] = dict(sample_ids=train, y=y.ravel().tolist(), cols=y.shape[1])
        for key in ("groups", "labels", "fold_ids"):
            if key in inputs:
                op[key] = dict(sample_ids=train, values=inputs[key])
        if "X_target" in inputs:
            t = matrix(inputs["X_target"])
            op["target_domain"] = [
                "paired" if params.get("paired") else "independent",
                dict(
                    sample_ids=train if params.get("paired") else ids(len(t), "r"),
                    x=t.ravel().tolist(),
                    cols=t.shape[1],
                ),
            ]
        if "draws" in inputs:
            op["draws"] = dict(
                node_id="chart:procedure",
                phase="REFIT",
                sample_ids=train,
                candidate=params,
                records=inputs["draws"],
            )
        extra = (
            inputs.keys()
            - {"draws"}
            - {"X", "Y", "X_target", "groups", "labels", "fold_ids"}
        )
        if extra:
            raise ValueError(f"unmapped procedure inputs {sorted(extra)}")
        return (
            {
                "source": dict(sample_ids=train, x=x.ravel().tolist(), cols=width),
                "operation": op,
                "pipeline": {"steps": [dict(method_id=name, role=role, params=params)]},
            },
            train,
            role,
        )
    query = matrix(request["eval"]["X"]) if "eval" in request else x
    same = np.array_equal(query, x)
    eval_ids = task.get("query_ids", train if same else ids(len(query), "q"))
    if len(eval_ids) != len(query) or len(set(eval_ids)) != len(query):
        raise ValueError("invalid evaluation IDs")
    same = same and train == eval_ids
    validation = role == "transformer" and not same
    if validation:
        if y is not None:
            raise ValueError("transform probe needs a target-free validation route")
        x = np.vstack([x, query])
    count = len(x)
    population = train + eval_ids if validation else train
    data = dataset(role == "classifier", count, max(width, 3))
    data["origin_ids"] = population
    if (
        name == "augmentation.mixup.local_mixup"
        and count - 1 == params["k_neighbors"] + 1
    ):
        # For this five-row stock fixture a two-fold calibration cannot
        # contain three neighbours. Each leave-one-out fit has four rows.
        data["fold_ids"] = list(population)
    if validation:
        data["fold_ids"] = ["calibration"] * n + ["probe"] * len(query)
    ds = data["dataset"]
    ds["sample_ids"] = population
    source = ds["sources"][0]
    source["sample_ids"] = population
    source["array"].update(values=x.tolist(), shape=[count, width])
    features = [f"f{j}" for j in range(width)]
    source["feature_names"] = features
    if y is None:
        if entry["inputs"].get("y") == "required" or role in (
            "regressor",
            "classifier",
        ):
            raise ValueError("supervised role without targets")
        # Catalog datasets require this column even for X-only terminal operations.
        ds["y"].update(values=[0.0] * count)
    else:
        ds["target_names"] = [f"response{j}" for j in range(y.shape[1])]
        ds["y"].update(
            values=(y.ravel() if y.shape[1] == 1 else y).tolist(),
            shape=[n] if y.shape[1] == 1 else list(y.shape),
        )
    step = dict(method_id=name, role=role, params=params)
    if "retains_training_rows" in entry.get("capabilities", []) or task.get(
        "retention"
    ):
        step["allow_training_rows_in_artifact"] = True
    if role == "augmenter":
        step["augmentation_policy"] = {
            "sample_scope": "train_only",
            "feature_scope": "none",
        }
    aux = {}
    mapping = {}
    for key, v in inputs.items():
        if key in ("X", "Y"):
            continue
        if key == "axis":
            source["axis_coordinates"] = {"wavelength": v}
            source["axis_units"] = {"wavelength": "nm"}
            mapping["axis"] = {"source": True, "unit": "nm"}
        elif key == "blocks":
            mapping[key] = v
        elif key == "feature_groups":
            aux[key] = dict(zip(features, v, strict=True))
            mapping[key] = {"source": True}
        elif key == "groups" and role == "splitter":
            mapping[key] = {"relations": True}
            ds[key] = dict(dtype="<U32", shape=[n], values=list(map(str, v)))
        elif key in ("fold_ids", "groups", "sample_weight", "external_parameter"):
            aux.setdefault("metadata", {})[key] = dict(zip(population, v, strict=True))
            mapping[key] = {"metadata": key}
        elif key == "X_target":
            t = matrix(v)
            domain = task.get("domain")
            if domain is None:
                if name in {"models.transfer.di_pls", "utilities.transfer_choice"}:
                    domain = "independent"
                elif name in {
                    "models.transfer.ds",
                    "models.transfer.pds",
                    "preprocessing.transfer.direct_standardization",
                    "preprocessing.transfer.piecewise_direct_standardization",
                    "preprocessing.transfer.slope_bias",
                }:
                    domain = "paired"
                else:
                    raise ValueError(f"{name}: undeclared domain relation")
            paired = domain == "paired"
            if paired and validation:
                raise ValueError(
                    "Held-out transformer requires paired standards for validation IDs. Calibration is measured separately."
                )
            keys = population if paired else ids(len(t), "r")
            mapping["target_domain"] = "reference"
            aux["domains"] = {
                "reference": dict(
                    mode=domain,
                    feature_ids=features,
                    rows=dict(zip(keys, t.tolist(), strict=True)),
                )
            }
        elif key == "draws":
            mapping[key] = [
                dict(
                    node_id="model:pls"
                    if role in {"regressor", "classifier"}
                    else "transform:0",
                    candidate=params,
                    phase="REFIT",
                    fold_id=None,
                    sample_ids=population,
                    records=v,
                )
            ]
            for draw in request.get("fold_draws", []):
                mapping[key].append(
                    dict(
                        mapping[key][0],
                        phase="FIT_CV",
                        fold_id="core.fold." + str(draw["fold"]),
                        sample_ids=[population[i] for i in draw["fit"]],
                        records=draw["records"],
                    )
                )
        else:
            raise ValueError(f"unmapped {key}")
    message = {"dataset": data, "pipeline": {"steps": [step], "candidates": [{}]}}
    if request.get("roles") == ["predict_proba"]:
        message["prediction_names"] = ds["target_names"]
    if name == "models.heads.pls_cox":
        message["prediction_names"] = ["risk"]
        ds["target_names"] = ["time", "event"]
    if mapping:
        step["fit_inputs"] = mapping
        message["operands"] = aux
    if role in ("classifier", "regressor") and not same:
        message["probe"] = {"x": query.tolist(), "sample_ids": eval_ids}
    return message, eval_ids, role


def extract(blocks, role, expected):
    if role == "numerical":
        block = blocks[0]
        if block["sample_ids"] != expected:
            raise ValueError("numerical result order changed")
        out = {
            k: (v["data"] if isinstance(v, dict) and "data" in v else v)
            for k, v in block["outputs"].items()
        }
        info = out.get("diagnostics", {})
        if "main_effects" in out:
            n = len(out["main_effects"])
            out.update(
                main_fractions=[v[0] for v in out["main_effects"]],
                pair_fractions=[
                    out["pair_effects"][i * n + j][0]
                    for i in range(n)
                    for j in range(i + 1, n)
                ],
                total_variance=info["mean_tree_variance"],
                remaining_fraction=info["remainder_fraction"],
            )
        return dict(out, **info)
    if role == "procedure":
        block = blocks[0]
        if block["sample_ids"] != expected:
            raise ValueError("procedure order changed")
        return {
            entry["name"]: entry.get("values", entry.get("value"))
            for entry in block["outputs"]
        }
    if role == "splitter":
        folds = []
        for fold in blocks:
            train = fold["train_sample_ids"]
            probe = fold["validation_sample_ids"]
            if sorted(train + probe) != sorted(expected):
                raise ValueError("split identity mismatch")
            folds.append([k in probe for k in expected])
        result = {"folds": folds}
        if len(folds) == 1:
            columns = {k: i for i, k in enumerate(expected)}
            result.update(
                train=[columns[k] for k in train], test=[columns[k] for k in probe]
            )
            result.update(training_order=result["train"], test_membership=folds[0])
        return result
    if role in ("regressor", "classifier"):
        block = blocks[0]
    else:
        block = blocks[-1]
        if role == "transformer" and block["sample_ids"] != expected:
            block = next(
                b["validation"]
                for b in blocks
                if b.get("validation", {}).get("sample_ids") == expected
            )
    if role == "augmenter":
        if block["parents"] != expected:
            raise ValueError("augmentation parent identities differ")
        n = len(expected)
        if block["sample_ids"][:n] != expected or len(block["values"]) != 2 * n:
            raise ValueError("augmentation originals or child count differ")
        children = block["values"][n:]
        result = {"augment": children, "X": children}
        if block.get("mixing"):
            positions = {v: i for i, v in enumerate(expected)}
            result.update(
                Y=block["targets"][n:],
                partner_indices=[positions[v["partner"]] for v in block["mixing"]],
                primary_weights=[v["primary_weight"] for v in block["mixing"]],
            )
        return result
    if role == "sample_filter":
        mask = block["mask"]
        if (
            mask["sample_ids"] != expected
            or len(mask["keep"]) != len(expected)
            or block["sample_ids"]
            not in (
                expected,
                [k for k, keep in zip(expected, mask["keep"], strict=True) if keep],
            )
        ):
            raise ValueError("filter identity mismatch")
        return {"keep": mask["keep"], "mask": mask["keep"]}
    if block["sample_ids"] != expected:
        raise ValueError(
            f"SDK result IDs or order differ: {block['sample_ids'][:3]} vs {expected[:3]}"
        )
    if role == "selector":
        return {"selected_indices": [int(k[1:]) for k in block["feature_ids"]]}
    if role == "classifier":
        result = {"predict_labels": block["values"], "predict": block["values"]}
        if "probabilities" in block:
            if block["classes"] != list(range(len(block["classes"]))):
                raise ValueError(f"unmatched probability classes {block['classes']}")
            result["predict_proba"] = block["probabilities"]
        return result
    return {
        {
            "transformer": "transform",
            "regressor": "predict",
            "augmenter": "augment",
            "classifier": "predict",
        }[role]: block["values"]
    }


def probe_host(sdk, case, workers):
    from hosts import Worker

    if sdk not in workers:
        path = Path(__file__).resolve().parent
        cmd = (
            ["Rscript", "--vanilla", path / "catalog_probe.R"]
            if sdk == "r"
            else [
                "octave-cli",
                "-qH",
                "--eval",
                f"warning('off','Octave:shadowed-function');addpath('{path}');catalog_probe()",
            ]
        )
        workers[sdk] = Worker(cmd)
    worker = workers[sdk]
    probe = case["probe"]
    a = np.asarray(probe["x"], dtype="<f8")
    a.tofile(worker.root / "probe")
    request = {
        k: json.dumps(case[k]) for k in ("dataset", "pipeline", "operands") if k in case
    }
    if "prediction_names" in case:
        request["prediction_names"] = case["prediction_names"]
        request["probabilities"] = case["pipeline"]["steps"][0]["role"] == "classifier"
    result = worker.call(dict(request, ids=probe["sample_ids"], count=a.size))
    if result["status"] == "pass":
        cold = json.loads((worker.root / "result").read_bytes())
        if "prediction_names" in case and "values" in cold:
            if len(cold["values"]) != len(probe["sample_ids"]):
                raise ValueError("unexpected held-out prediction count")
            result["output"] = [dict(cold, sample_ids=probe["sample_ids"])]
        else:
            result["output"] = [cold["outputs"][0]["predictions"][0]]
    return result


def python_predict(case):
    from catalog_runner import N4mRolePipeline, _fit, _replay, cell

    probe = case.pop("probe")

    def predict(case=case, probe=probe):
        record = _fit(dict(case))
        if "blocks" in record:
            # Named predictions and probabilities: apply the stored refit, as
            # catalog_probe.R and catalog_probe.m do.
            refit = record["blocks"][-1]
            if refit["prediction_names"] != case["prediction_names"]:
                raise ValueError("prediction names changed")
            model = N4mRolePipeline.from_json(json.dumps(refit["fitted"]))
            x = np.asarray(probe["x"])
            cold = dict(
                sample_ids=probe["sample_ids"],
                values=model.predict(x).reshape(len(x), -1).tolist(),
            )
            if "probabilities" in refit:
                cold.update(
                    classes=model.pipeline.classes_.tolist(),
                    probabilities=model.pipeline.predict_proba(x).tolist(),
                )
            return [cold]
        cold = _replay(record, probe["x"], probe["sample_ids"])
        return [cold["outputs"][0]["predictions"][0]]

    return cell(predict)


def main():
    workers = {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", choices=["python", "r", "octave"])
    parser.add_argument("tasks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--entry", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    entries = {m["method_id"]: m for m in manifest["methods"]}
    with ExitStack() as stack:
        if args.sdk == "python":
            from catalog_runner import manifest as loaded
            from catalog_runner import python_runner

            if loaded()["methods"] != manifest["methods"]:
                raise RuntimeError(
                    "loaded Methods manifest differs from the frozen cohort"
                )
            invoke = stack.enter_context(python_runner(args.runner))
        else:
            from catalog_host import installed_host

            invoke = installed_host(args.sdk, args.runner, args.entry, manifest)
        with args.tasks.open() as inputs, args.out.open("w") as out:
            for line in inputs:
                task = json.loads(line)
                if task["sdk"] != args.sdk:
                    continue
                row = {
                    "key": task["key"],
                    "sdk": args.sdk,
                    "operand_sha256": hashlib.sha256(line.encode()).hexdigest(),
                }
                try:
                    start = time.perf_counter_ns()
                    ordered, original_ids = ordered_transport(task)
                    case, expected, role = prepare(
                        ordered,
                        {}
                        if "numerical" in task["request"]
                        else entries[task["method"]],
                    )
                    recipe_hash = hashlib.sha256(
                        json.dumps(case, sort_keys=True, allow_nan=False).encode()
                    ).hexdigest()
                    message = dict(
                        schema_version=1, request=case, direct=[], fixture=task["key"]
                    )
                    if "probe" in case and args.sdk != "python":
                        result = probe_host(args.sdk, case, workers)
                    elif "probe" in case:
                        result = python_predict(case)
                    else:
                        result = invoke(message)["n4a"]
                    if result["status"] != "pass":
                        raise ValueError(result["reason"])
                    observed = extract(result["output"], role, expected)
                    if "mask_row" in task:
                        observed = {"mask": [observed["mask"][task["mask_row"]]]}
                    if "probe_row" in task:
                        observed = {"augment": [observed["augment"][task["probe_row"]]]}
                    if "cell" in task:
                        observed = {
                            "augment": [np.ravel(observed["augment"])[task["cell"]]]
                        }
                    if role == "selector":
                        observed["selected_support"] = np.isin(
                            np.arange(task["request"]["inputs"]["X"]["cols"]),
                            observed["selected_indices"],
                        ).tolist()
                    row.update(
                        status="measured",
                        output=observed,
                        recipe_sha256=recipe_hash,
                        ids=[original_ids.get(k, k) for k in expected],
                        ordered_transport=bool(original_ids),
                        operator_ns=result["elapsed_ns"],
                        pipeline_ns=time.perf_counter_ns() - start,
                    )
                    json.dumps(row, allow_nan=False)
                except Exception as exc:
                    row.pop("output", None)
                    row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
