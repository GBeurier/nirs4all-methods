# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The native method descriptor is the only source of a parameter default.

Every Python class or function that wraps a catalog method is found from the
descriptor's name, and each default in its signature is compared with the
descriptor. A wrapper that builds its own native configuration is also fitted
next to the native role: omitted parameters must give the same predictions.
"""

from __future__ import annotations

import ctypes
import importlib
import inspect
import re

import numpy as np
import pytest
from n4m._ffi import lib
from n4m.roles import manifest, method_class

METHODS = manifest()["methods"]
SUFFIX = re.compile(r"(regression|regressor|classifier|transformer|_fit|_run|_compute)$")


def _key(name: str) -> str:
    return SUFFIX.sub("", name.lower()).replace("_", "")


def _wrappers():
    """(method, qualified name, callable) for every wrapper of a method."""
    found = {}
    for method in METHODS:
        module_name, _, leaf = method["fq_name"].rpartition(".")
        modules = [module_name]
        if not method["method_id"].startswith(("preprocessing.", "augmentation.")):
            modules += ["pls4all.sklearn", "pls4all._methods"]
        if module_name.startswith("n4m.metrics."):
            modules.append("n4m.metrics.diagnostics")
        for name in modules:
            try:
                module = importlib.import_module(name)
            except ModuleNotFoundError:
                continue
            for attribute in dir(module):
                value = getattr(module, attribute)
                if (attribute.startswith("_") or not callable(value)
                        or getattr(value, "method_id", None) is not None):
                    continue
                if _key(attribute) == _key(leaf):
                    found[f"{name}.{attribute}"] = (method, value)
    return found


# Same name as a native method, other contract.
NOT_THE_METHOD = {
    # Python reference portfolios with their own chain bank and fold rule.
    "n4m.model_selection.aom_search.AOMRobustHPORegressor",
    "n4m.ensemble.AOMRidgeBlender",
    # Named plans over the native campaign, which itself takes explicit chains.
    "n4m.model_selection.aom_campaign.AOMStagedChainCampaignRegressor",
    "n4m.model_selection.aom_campaign.aom_staged_chain_campaign",
    # Its alpha is the confidence level, one minus the native alpha.
    "pls4all.sklearn.pls_monitoring",
}

WRAPPERS = {name: found for name, found in _wrappers().items()
            if name not in NOT_THE_METHOD}


def _resolved(method_id: str, parameter: str) -> list[int]:
    """Value the native library uses when the parameter is left unset."""
    index = ctypes.c_int32()
    assert lib.n4m_method_find(method_id.encode(), ctypes.byref(index)) == 0
    ctx, params = ctypes.c_void_p(), ctypes.c_void_p()
    assert lib.n4m_context_create(ctypes.byref(ctx)) == 0
    try:
        assert lib.n4m_params_create(ctx, index, ctypes.byref(params)) == 0
        values, count = (ctypes.c_int64 * 16)(), ctypes.c_int64()
        status = lib.n4m_params_get_int(
            params, parameter.encode(), values, 16, ctypes.byref(count))
        return list(values[: count.value]) if status == 0 else []
    finally:
        lib.n4m_params_destroy(params)
        lib.n4m_context_destroy(ctx)


def _same(method: dict, spec: dict, value) -> bool:
    if value is None:
        return True  # the wrapper leaves the choice to the native default
    default = spec["default"]
    if default is None:
        # The native library derives an unset real number at run time; the split
        # comparison below covers the only wrappers that name one.
        return (spec["type"] == "double"
                or [value] == _resolved(method["method_id"], spec["name"]))
    if spec["type"] == "enum" and isinstance(value, int):
        value = spec["choices"][value]
    if isinstance(value, (list, tuple)) != isinstance(default, list):
        value, default = np.ravel(value).tolist(), np.ravel(default).tolist()
    return list(value) == default if isinstance(default, list) else value == default


def test_wrappers_are_found() -> None:
    names = {name.rpartition(".")[2] for name in WRAPPERS}
    assert {"SavitzkyGolay", "RidgePLSRegression", "SPXYFold", "AOMPLSRegressor"} <= names


@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_signature_defaults_are_the_descriptor_defaults(name: str) -> None:
    method, wrapper = WRAPPERS[name]
    signature = inspect.signature(wrapper).parameters
    different = {
        spec["name"]: (signature[spec["name"]].default, spec["default"])
        for spec in method["params"]
        if spec["name"] in signature
        and signature[spec["name"]].default is not inspect.Parameter.empty
        and not _same(method, spec, signature[spec["name"]].default)
    }
    assert different == {}


# Constructor arguments that a descriptor declares as fit inputs, and
# parameters that it requires.
ARGUMENTS = {
    "models.multiblock.mb_pls": {"block_sizes": [10, 14]},
    "models.sparse.group_sparse_pls": {"keep_groups": 1},
}


def _data():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=(40, 3))
    X = latent @ rng.normal(size=(3, 24)) * np.linspace(0.2, 3.0, 24)
    X += 0.1 * rng.normal(size=X.shape)
    y = latent @ [1.0, -0.5, 0.25] + 0.05 * rng.normal(size=40)
    return X, y


MODELS = sorted(
    name for name, (method, value) in WRAPPERS.items()
    if inspect.isclass(value) and hasattr(value, "predict")
)


@pytest.mark.parametrize("name", MODELS)
def test_a_default_fit_is_the_native_default_fit(name: str) -> None:
    method, wrapper = WRAPPERS[name]
    X, y = _data()
    survival = method["method_id"] == "models.heads.pls_cox"
    if "classifier" in method["roles"]:
        y = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    elif survival:
        y = np.column_stack([np.exp(y - y.min()), np.arange(40) % 3 > 0]).astype(float)
    elif method["method_id"] == "models.multiblock.o2pls":
        y = np.column_stack([y, X[:, :5]])
    arguments = ARGUMENTS.get(method["method_id"], {})
    role = method_class(method["method_id"])
    required = [spec["name"] for spec in method["params"] if spec["default"] is None
                and not _resolved(method["method_id"], spec["name"])]
    inputs = {key for key, need in method["inputs"].items() if need == "required"}
    if required or inputs - {"X", "y", "labels"}:
        pytest.skip(f"needs {sorted(required) + sorted(inputs)}")
    expected = np.asarray(role().fit(X, y).predict(X))
    fit = wrapper(**arguments).fit
    if survival:
        fitted = fit(X, y[:, 0], y[:, 1].astype(int))
    elif "sample_weight" in inspect.signature(fit).parameters:
        fitted = fit(X, y, sample_weight=np.ones(40))
    else:
        fitted = fit(X, y)
    observed = np.asarray(fitted.predict(X))
    if "classifier" in method["roles"]:
        np.testing.assert_array_equal(observed.ravel(), expected.ravel())
    else:
        np.testing.assert_allclose(observed.ravel(), expected.ravel(), rtol=1e-9, atol=1e-9)


SPLITTERS = sorted(name for name, (method, value) in WRAPPERS.items()
                   if "splitter" in method["roles"] and inspect.isclass(value))


@pytest.mark.parametrize("name", SPLITTERS)
def test_a_default_split_is_the_native_default_split(name: str) -> None:
    method, wrapper = WRAPPERS[name]
    X, y = _data()
    data = {"X": X, "y": y.reshape(-1, 1), "groups": np.arange(40) // 2}
    split = wrapper().split
    observed = split(*(data[key] for key in inspect.signature(split).parameters))
    observed = [observed] if isinstance(observed, tuple) else list(observed)
    used = [data[key] if method["inputs"].get(key) == "required" else None
            for key in ("y", "groups")]
    expected = list(method_class(method["method_id"])().split(X, *used))
    assert len(observed) == len(expected)
    for (train, test), (role_train, role_test) in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(np.sort(train), np.sort(role_train))
        np.testing.assert_array_equal(np.sort(test), np.sort(role_test))
