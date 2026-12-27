"""Run `n4m` and the reference directly and inside the pipeline of the SDK.

`host_nodes.json` names the references of `parity/reference_model.json` that a
third-party controller of the SDK of their language can host. Each one gives
four runs on the same operands. The same code must give the same bits directly and in the
pipeline: a difference is a defect of the pipeline or of the controller. `n4m`
against the reference keeps the equivalence budget of the model. Both are
judged separately, on the predictions of three folds and of held-out rows.
Installed packages are enough: this lane reads no output of another lane.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.reference_model import equivalence_budget, load

RIDGE = {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.01}}
# The engine stores spectra as float32. This node changes no value and returns
# float64, so both controllers compute in double precision.
FLOAT64 = {
    "class": "n4m:preprocessing.scaling.standard_scale",
    "params": {"with_mean": False, "with_std": False},
}


def cases(language, methods=()):
    """The hosted references, primary or secondary, of one language."""
    nodes = json.loads(Path(__file__).with_name("host_nodes.json").read_bytes())
    if unknown := set(methods) - {node["method"] for node in nodes}:
        raise ValueError(f"no hosted reference for {sorted(unknown)}")
    for node in nodes:
        entry = load()["methods"][node["method"]]
        declared = {r["id"]: r for r in [entry["primary"], *entry["secondaries"]] if r}
        reference = declared[node["reference_id"]]
        if reference["language"].split(" ")[0] == language:
            if not methods or node["method"] in methods:
                yield node["method"], dict(reference, host_node=node)


def bind(value, params):
    """Replace each `$name` by the `n4m` parameter of that name."""
    if isinstance(value, dict):
        return {k: bind(v, params) for k, v in value.items()}
    if isinstance(value, list):
        return [bind(v, params) for v in value]
    if isinstance(value, str) and value.startswith("$"):
        return params[value[1:]]
    return value


def chains(method, reference):
    """The nodes of both forms, and whether the last one predicts."""
    host = reference["host_node"]
    params = host.get("n4m", {})
    node = {"class": f"n4m:{method}", "params": params}
    tail = [] if host["role"] == "model" else [RIDGE]
    stock = bind(host["nodes"], params)
    return {"n4m": [node, *tail], "reference": [*stock, *tail]}


def operands(binary=False):
    """Spectra and response that float32 holds exactly (multiples of 2^-12)."""
    rng = np.random.default_rng(20261223)
    axis = np.linspace(0, 1, 48)
    centers, heights = np.linspace(0.12, 0.88, 6), rng.uniform(0.2, 1.5, (60, 6))
    peaks = np.exp(-(((axis - centers[:, None]) / 0.035) ** 2))
    drift = rng.uniform(0.5, 1.5, (60, 3)) @ np.stack([axis**0, axis, axis**2])
    x = heights @ peaks + drift + rng.normal(0, 0.01, (60, 48))
    y = heights[:, 1] - 0.6 * heights[:, 4] + rng.normal(0, 0.05, 60)
    if binary:
        y = (y > np.median(y)).astype(float)
    x, y = (np.round(v * 4096) / 4096 for v in (x, y))
    if not np.array_equal(x, x.astype(np.float32)):
        raise ValueError("float32 changes the operands")
    return x, y, np.repeat([0, 1, 2, -1], 15)


def build(node):
    """The library object of a node, without the SDK."""
    if isinstance(node, list):
        return tuple(build(v) for v in node)
    if not isinstance(node, dict) or "class" not in node:
        return node
    if node["class"].startswith("n4m:"):
        from n4m.roles import method_class

        return method_class(node["class"][4:])(**node["params"])
    module, _, name = node["class"].rpartition(".")
    target = getattr(importlib.import_module(module), name)
    if "params" not in node:
        return target
    return target(**{k: build(v) for k, v in node["params"].items()})


def transform(node, fit, y, query):
    if node["class"].endswith(".PyBaselineCorrection"):
        from benchmarks.cross_binding.published_references.baselines import (
            pybaselines_transform,
        )

        params = dict(node["params"])
        name = params.pop("method")
        return [pybaselines_transform(name, x, params)[0] for x in (fit, query)]
    fitted = build(node).fit(fit, y)
    return [fitted.transform(fit), fitted.transform(query)]


def spectra(method, nodes, x, y, fold):
    """Compare the transformed spectra under the tolerance of the recorded verdict.

    That tolerance is the strict budget, or the declared conditioning budget of a
    linear system. It applies to the spectra, not to downstream predictions.
    """
    from benchmarks.cross_binding.conditioning_budget import conditioning_budget
    from benchmarks.cross_binding.published_references import baselines, s20b

    fit = fold >= 0
    ours, stock = (
        np.vstack(transform(nodes[form][0], x[fit], y[fit], x[~fit]))
        for form in ("n4m", "reference")
    )
    result = compare(ours, stock, *equivalence_budget())
    declared = load()["methods"][method].get("conditioning")
    if result["within"] or not declared:
        return result
    params, evidence = dict(nodes["reference"][0]["params"]), {"values": stock}
    name, rows = params.pop("method"), np.vstack([x[fit], x[~fit]])
    if name == "beads":
        params.pop("fit_parabola")
        _, kappa = s20b.beads_baseline_with_condition(rows, **params)
        evidence["normal_system_kappa_2"] = kappa
    else:
        _, weights = baselines.pybaselines_transform(
            name, rows, params, final_weights=True
        )
        evidence["final_weights"] = weights
    inputs = {"params": nodes["n4m"][0]["params"], "input_max_abs": np.abs(x).max()}
    budget = conditioning_budget(
        method, declared, {"conditioning_inputs": inputs}, {"values": ours}, evidence
    )
    tolerance = budget["tol_cond"]
    within = bool(tolerance is not None and result["max_abs"] <= tolerance)
    return dict(result, within=within, kappa=budget["kappa"], tolerance=tolerance)


def split(fold):
    """Three validation folds, then the refit and its held-out rows."""
    for k in (0, 1, 2):
        yield (fold >= 0) & (fold != k), fold == k
    yield fold >= 0, fold < 0


def direct(nodes, x, y, fold):
    outputs = []
    for fit, query in split(fold):
        a, b = x[fit], x[query]
        for node in nodes[:-1]:
            a, b = transform(node, a, y[fit], b)
        outputs.append(np.ravel(build(nodes[-1]).fit(a, y[fit]).predict(b)))
    return outputs


def pipeline(nodes, x, y, fold):
    """The same recipe through the public entry point and the default engine."""
    import nirs4all
    from nirs4all.data.dataset import SpectroDataset
    from sklearn.model_selection import PredefinedSplit

    data = SpectroDataset("host-controllers")
    for name, rows in (("train", fold >= 0), ("test", fold < 0)):
        data.add_samples(x[rows], {"partition": name})
    data.add_targets(y)

    def token(node):
        return node if node["class"].startswith("n4m:") else build(node)

    steps = [{"preprocessing": token(n)} for n in (FLOAT64, *nodes[:-1])]
    steps += [PredefinedSplit(fold[fold >= 0]), {"model": token(nodes[-1])}]
    with nirs4all.run(
        steps, data, verbose=0, save_charts=False, save_artifacts=False
    ) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
    outputs = []
    names = ("fold0", "fold1", "fold2", "final")
    for k, (_, query) in zip(names, split(fold), strict=True):
        partition = "test" if k == "final" else "val"
        [row] = [
            r for r in rows if (r["fold_id"], r["partition"]) == (k, partition)
        ]
        order = np.argsort(row["sample_indices"])
        ids = np.asarray(row["sample_indices"])[order]
        if not np.array_equal(ids, np.flatnonzero(query)):
            raise ValueError("the pipeline predicts other samples")
        outputs.append(np.ravel(row["y_pred"])[order])
    return outputs


def compare(left, right, atol=0.0, rtol=0.0):
    a, b = (np.concatenate([np.ravel(v) for v in side]) for side in (left, right))
    if a.shape != b.shape or not np.isfinite([a, b]).all():
        return {"max_abs": None, "within": False}
    delta = np.abs(a - b)
    return {
        "max_abs": float(delta.max()),
        "within": bool((delta <= atol + rtol * np.abs(b)).all()),
    }


def judge(outputs, reference):
    """Two questions: is the pipeline exact, and does `n4m` equal the reference?"""
    result = {
        f"{form} direct = pipeline": compare(*outputs[form].values())
        for form in ("n4m", "reference")
        if len(outputs[form]) == 2
    }
    if reference.get("draws") == "injection-required":
        reason = "the pipeline takes no recorded draws"
        return dict(result, **{"n4m = reference": {"unscored": reason}})
    for route in ("direct", "pipeline"):
        if all(route in outputs[form] for form in outputs):
            sides = [outputs[form][route] for form in ("n4m", "reference")]
            if reference["host_node"].get("threshold"):
                sides = [[v > 0.5 for v in side] for side in sides]
                sides = [[v.astype(float) for v in side] for side in sides]
            result[f"n4m = reference, {route}"] = compare(*sides, *equivalence_budget())
    return result


def measure(method, reference, *, hosted=None):
    """The four runs of a pair. `hosted` replaces nodes in the pipeline runs only."""
    forms = chains(method, reference)
    data = operands(reference["host_node"].get("binary", False))
    outputs, errors = {}, {}
    for form, nodes in forms.items():
        outputs[form] = {}
        for route, run in (("direct", direct), ("pipeline", pipeline)):
            given = (hosted or forms)[form] if route == "pipeline" else nodes
            try:
                outputs[form][route] = run(given, *data)
            except Exception as exc:
                errors[f"{form} {route}"] = f"{type(exc).__name__}: {exc}"
    verdict = judge(outputs, reference)
    if reference["host_node"]["role"] == "transform":
        verdict["n4m = reference, spectra"] = spectra(method, forms, *data)
    return outputs, errors, verdict


def measure_r(pairs, rscript):
    """The four runs of the R pairs, in one process of the R SDK."""
    from n4m.roles import manifest

    entries = {entry["method_id"]: entry for entry in manifest()["methods"]}
    request = []
    for method, reference in pairs:
        node, entry = reference["host_node"], entries[method]
        x, y, fold = operands(node.get("binary", False))
        role = "classifier" if "classifier" in entry["roles"] else "regressor"
        retains = "retains_training_rows" in entry["capabilities"]
        row = dict(node, n4m_role=role, retains_rows=retains)
        if "group_width" in node:
            groups = np.arange(x.shape[1]) // node["group_width"]
            row["inputs"] = {"feature_groups": groups.tolist()}
        request.append(dict(row, x=x.tolist(), y=y.tolist(), fold=fold.tolist()))
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder, name) for name in ("request", "result")]
        paths[0].write_text(json.dumps(request))
        script = Path(__file__).with_suffix(".R")
        subprocess.run([rscript, "--vanilla", script, *paths], check=True)
        results = json.loads(paths[1].read_bytes())
    for (_, reference), result in zip(pairs, results, strict=True):
        outputs = {
            form: {
                route: [np.array(v, dtype=float) for v in values]
                for route, values in (result["outputs"].get(form) or {}).items()
            }
            for form in ("n4m", "reference")
        }
        yield outputs, dict(result["errors"]), judge(outputs, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", default=[])
    parser.add_argument("--rscript", help="run the R pairs with this Rscript")
    args = parser.parse_args()
    from importlib.metadata import version

    names = ("nirs4all", "nirs4all-methods", "dag-ml", "scikit-learn", "pybaselines")
    versions = {name: version(name) for name in names}
    rows = []
    warnings.simplefilter("ignore")
    pairs = list(cases("R" if args.rscript else "Python", args.methods))
    if args.rscript:
        results = measure_r(pairs, args.rscript)
    else:
        results = (measure(*pair) for pair in pairs)
    for (method, reference), result in zip(pairs, results, strict=True):
        outputs, errors, verdict = result
        # `executed_in` has the meaning that `project_sdk.py` gives to it.
        runs = [
            {
                "form": form,
                "executed_in": "sdk" if route == "pipeline" else "direct",
                "output": [v.tolist() for v in values],
            }
            for form, routes in outputs.items()
            for route, values in routes.items()
        ]
        identity = {"method": method, "reference_id": reference["id"]}
        rows.append(dict(identity, runs=runs, errors=errors, judgement=verdict))
        failed = errors or any(not v.get("within", True) for v in verdict.values())
        print("DIFFERS" if failed else "agrees", method, reference["id"], flush=True)
        for name, value in (errors | verdict).items():
            print("   ", name, json.dumps(value), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"versions": versions, "pairs": rows}) + "\n")


if __name__ == "__main__":
    main()
