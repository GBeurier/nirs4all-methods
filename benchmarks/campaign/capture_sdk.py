"""Record operands at public Methods role boundaries during stock qualification."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import wraps
from inspect import signature
from unittest.mock import patch

import numpy as np

from benchmarks.cross_binding.run_standalone_originals import mat


def serial(value):
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items() if item is not None}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def request(instance, role, bound):
    args = dict(bound)
    args.pop("self")
    args.update(args.pop("inputs", {}))
    operands = {}
    for k, value in args.items():
        if value is None:
            continue
        if k in {"X", "y", "X_target"}:
            a = np.asarray(value)
            operands["Y" if k == "y" else k] = mat(a.reshape(len(a), -1))
        else:
            operands[k] = serial(value)
    return dict(
        method_id=instance._method_id,
        params=serial(instance.get_params(deep=False)),
        inputs=operands,
        roles=[role],
    )


def descriptors(output):
    if isinstance(output, list):
        return output
    if "fields" in output:
        return list(output["fields"].values())
    if "values" in output:
        return [
            dict(
                name="values",
                shape=list(np.shape(output["values"])),
                dtype=output.get("dtype", "float64"),
            )
        ]
    return []


def jobs(row, calls, *, output_schema=None):
    if row.get("host_replay"):
        return row["host_replay"]
    if row.get("native_request"):
        calls = [row["native_request"]]
    else:
        calls = [req for req in calls if req["method_id"] == row["method"]]
    if not calls:
        return []
    output = row["runs"]["cli"][0]["output"]
    members = output_schema or descriptors(output)
    if not members:
        return []
    req = next((r for r in reversed(calls) if r["inputs"].get("draws")), calls[-1])
    role = req.get("roles", ["procedure"])[0]
    names = {
        "augmenter": "augment",
        "transform": "transform",
        "predict": "predict",
        "predict_labels": "predict_labels",
        "predict_proba": "predict_proba",
        "classifier": "predict",
        "splitter": "folds",
    }
    selected = []
    for f in members:
        name = f["name"]
        if role == "selector" and name not in (
            "selected",
            "selected_indices",
            "selected_support",
            "mask",
            "support",
        ):
            continue
        if role == "sample_filter" and name not in ("mask", "keep"):
            continue
        if (
            role in names
            and role != "splitter"
            and len(members) > 1
            and name
            not in (
                "spectra",
                "values",
                "predictions",
                "prediction",
                "scores",
                "probabilities",
            )
        ):
            continue
        if role == "splitter" and name not in (
            "train",
            "test",
            "training_order",
            "test_membership",
            "heldout_membership",
        ):
            continue
        selected.append(
            dict(
                source=name
                if role == "splitter" and name != "heldout_membership"
                else "selected_indices"
                if role == "selector" and name == "selected"
                else names.get(role, name),
                name=name,
                shape=f.get("shape", list(np.shape(f.get("values")))),
                dtype=f["dtype"],
            )
        )
    if not selected:
        return []
    if (
        row["method"] == "augmentation.random.random_x_op"
        and len(selected) == 1
        and len(calls) > 1
    ):
        shape = selected[0]["shape"]
        size = np.prod(shape)
        if len(calls) == 2 * size and calls[:size] == calls[size:]:
            calls = calls[:size]
        if len(calls) != size:
            raise ValueError("Missing a stock cell draw")
        # AddElementwise has one scalar draw per cell. Each equal-bound
        # operation takes the same complete operand and contributes only
        # the cell associated with that draw, with parent order checked.
        matrix = mat(
            np.asarray([c["inputs"]["X"]["data"][0] for c in calls]).reshape(shape)
        )
        return [
            dict(
                request=dict(c, inputs={"X": matrix}),
                fields=[dict(selected[0], shape=[1])],
                concatenate=True,
                cell=i,
            )
            for i, c in enumerate(calls)
        ]
    if role == "augmenter" and len(selected) == 1 and selected[0]["shape"]:
        # capture_host_inputs.measured executes twice, once for timing
        # and once to capture the ABI trace. Match both complete sequences.
        n = selected[0]["shape"][0]
        if len(calls) == 2 * n and all(c["inputs"]["X"]["rows"] == 1 for c in calls):
            if calls[:n] != calls[n:]:
                raise ValueError("Augmenter draws changed on capture replay")
            calls = calls[:n]
    if (
        role == "augmenter"
        and len(calls) > 1
        and all(r["inputs"]["X"]["rows"] == 1 for r in calls)
        and len(calls) == selected[0]["shape"][0]
    ):
        matrix = mat(np.asarray([c["inputs"]["X"]["data"] for c in calls]))
        return [
            dict(
                request=dict(one, inputs={"X": matrix}),
                probe_row=i,
                fields=[dict(selected[0], shape=[1, *selected[0]["shape"][1:]])],
                concatenate=True,
            )
            for i, one in enumerate(calls)
        ]
    return [dict(request=req, fields=selected)]


@contextmanager
def observe():
    from n4m.roles import _base as base

    calls = []
    fitted = {}

    def watch(fun, role):
        @wraps(fun)
        def wrapper(self, *a, **kw):
            value = fun(self, *a, **kw)
            try:
                if role in {"predict", "transform"}:
                    if id(self) in fitted:
                        x = np.asarray(a[0] if a else kw["X"])
                        calls.append(
                            dict(fitted[id(self)], eval={"X": mat(x)}, roles=[role])
                        )
                else:
                    kind = role
                    if role == "fit":
                        kind = next(
                            (
                                k
                                for c, k in [
                                    (base.NativeSelector, "selector"),
                                    (base.NativeSampleFilter, "sample_filter"),
                                    (base.NativeClassifier, "classifier"),
                                ]
                                if isinstance(self, c)
                            ),
                            role,
                        )
                    req = request(
                        self, kind, signature(fun).bind(self, *a, **kw).arguments
                    )
                    if role == "fit":
                        fitted[id(self)] = req
                    if kind != "fit":
                        calls.append(req)
            except (TypeError, ValueError, AttributeError, KeyError, IndexError):
                # Dedicated or non-numeric inputs need a separate adapter.
                calls.clear()
            return value

        return wrapper

    with ExitStack() as stack:
        for cls, method, role in [
            (base.NativeEstimator, "fit", "fit"),
            (base.NativeTransformer, "transform", "transform"),
            (base.NativeRegressor, "predict", "predict"),
            (base.NativeAugmenter, "augment", "augmenter"),
            (base.NativeSplitter, "split", "splitter"),
            (base.NativeProcedure, "run", "procedure"),
        ]:
            stack.enter_context(
                patch.object(cls, method, watch(getattr(cls, method), role))
            )
        yield calls


def diagnostics(row, material):
    """Match the named columns of the qualification probe to Core procedure results."""
    method = row["method"]
    name = method.rsplit(".", 1)[-1]
    params = dict(row["parameters"])
    x = material["X"]
    inputs = {"X": mat(x)}
    role = "procedure"
    aliases = {
        "group_means": "means",
        "between_variance": "between",
        "within_variance": "within",
        "keep_mask": "mask",
    }
    for key in ("groups", "codes", "fold_ids"):
        if key in params:
            inputs["groups" if key == "codes" else key] = params.pop(key)
    params.pop("n_groups", None)
    if "permutations" in params:
        params["n_permutations"] = params.pop("permutations")
    if name in ("hotelling_t2", "q_residuals"):
        aliases.update(limit="ucl", hotelling_t2="t2", q_residuals="q")
    if name == "pca_reference_qc":
        aliases.update(q="pca_q_values", t2="pca_t2_values")
        inputs["X_target"] = mat(material["target_domain"])
    if "target" in material:
        inputs["Y"] = mat(np.asarray(material["target"]).reshape(len(x), -1))
        if name == "regression_scores":
            inputs["X"], inputs["Y"] = inputs["Y"], inputs["X"]
    if name == "y_outlier":
        role = "sample_filter"
    request = dict(method_id=method, params=params, inputs=inputs, roles=[role])
    names = descriptors(row["runs"]["cli"][0]["output"])
    return [
        dict(
            request=request,
            fields=[
                dict(
                    name=f["name"],
                    source=aliases.get(f["name"], f["name"]),
                    shape=f["shape"],
                    dtype=f["dtype"],
                )
                for f in names
            ],
        )
    ]
