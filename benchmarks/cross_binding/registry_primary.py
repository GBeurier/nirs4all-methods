# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Execute the catalogue primary on registry data, retaining both output arms.

A package preset, draw replay or partial-output oracle is a separate fit.
The registry's default native measurement is retained verbatim.
"""

from dataclasses import replace
from importlib.metadata import version
from itertools import chain

import numpy as np

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.model_references.common import run_r, sign_align
from benchmarks.cross_binding.selector_references import (
    deterministic,
    itoolbox,
    libpls_irf,
    plsvarsel_selectors,
)

RECORDED = {
    name + "_select"
    for name in (
        "bve",
        "rep",
        "ipw",
        "shaving",
        "t2",
        "irf",
        "iriv",
        "stability",
        "random_frog",
        "cars",
        "vissa",
        "ga",
    )
}
FIELDS = {
    "robust_pls": {"coefficients", "calibration"},
    "continuum_regression": {"directions"},
    "n_pls": {"predictions"},
    "uve_select": {
        "selected",
        "real_stability_scores",
        "noise_stability_scores",
        "noise_threshold",
    },
    "st_select": {"selected", "cv_press", "coefficients"},
    "wvc_select": {"selected", "wvc_scores", "final_scores"},
    **{
        m + "_select": {"selected"}
        for m in ("randomization", "interval", "bipls", "sipls", "vip_spa")
    },
}


def recorded_case(method, shape, params):
    templates = chain(
        lane.all_cases(), libpls_irf.cases(lane), plsvarsel_selectors.cases(lane)
    )
    case = next(
        c
        for c in templates
        if c.method == "selection." + method.removesuffix("_select")
    )
    ref = {
        key: params.get(key, default) for key, default in case.reference_params.items()
    }
    if method == "cars_select":
        ref.update(select_lv=1 - params["lv_rule"], order=params["cv_order"])
    if method == "ipw_select":
        ref.update(scale=bool(params["scale"]))
    if method == "shaving_select":
        ref.update(method="SR", comp_type="CV")
    native = {key: ref.get(key, default) for key, default in case.params.items()}
    if "pretreatment" in native:
        native["pretreatment"] = "center"
    return replace(
        case, params=native, reference_params=ref, data_seed=params["seed"], shape=shape
    )


def fields(method, shape, params):
    if method in FIELDS:
        return FIELDS[method]
    case = recorded_case(method, shape, params)
    keys = {native for _, native in case.traces}
    if case.compare_selection:
        keys.add("selected")
    return keys


def paired(reference, native, run, **settings):
    return {
        "reference": reference,
        "native": native,
        "versions": run["versions"],
        "draws": run.get("records"),
        "settings": settings,
    }


def measure(method, x, y, p, default):
    from n4m import roles

    if method in RECORDED:
        case = recorded_case(method, x.shape, p)
        result = lane.run_case(case, inputs=(x, y))
        if "outputs" not in result or "native" not in result["outputs"]:
            raise ValueError(
                result.get("error", result.get("reason", "missing selector outputs"))
            )
        return dict(
            **result["outputs"],
            versions=result["reference_versions"],
            settings={
                "native": case.params,
                "reference": case.reference_params,
                "seed": case.data_seed,
            },
            draws=result.get("draw_records"),
        )
    k = p["n_components"]
    if method == "robust_pls":
        run = run_r(
            "sparse_local_refs.R",
            {"X": x, "Xt": x, "y": y},
            {"kind": "prm", "ncomp": k, "fairct": p["huber_k"]},
        )
        params = {
            "n_components": k,
            "huber_k": p["huber_k"],
            "max_irls_iter": p["max_irls_iter"],
        }
        preset = "chemometrics_1_4_4"
        fit = roles.RobustPLS(**params, preset=preset).fit(x, y).fit_result_
        # The registry measures order-independent PRM. Only the paired fit
        # reproduces the score-median recycling of chemometrics::prm.
        default_fit = roles.RobustPLS(**params).fit(x, y).fit_result_
        result = paired(
            {key: run["outputs"][key] for key in FIELDS[method]},
            {"coefficients": fit["coefficients"], "calibration": fit["predictions"]},
            run,
            preset=preset,
        )
        result["default_calibration"] = default_fit["predictions"]
        return result
    if method == "continuum_regression":
        from benchmarks.cross_binding.model_references.partial_outputs import (
            continuum_cases,
        )

        case = next(
            continuum_cases(
                fixtures=[("registry", x, y)], counts=[k], alphas=[p["alpha"]]
            )
        )
        run = case.reference()
        ref = run["outputs"]["directions"]
        return paired(
            {"directions": ref},
            {"directions": sign_align(ref, case.native()["directions"])},
            run,
            preset="jico_0_1",
        )
    if method == "n_pls":
        from benchmarks.cross_binding.model_references.tensor import run_npls

        tensor = x.reshape(len(x), p["mode_j"], p["mode_k"])
        run = run_npls(tensor, y, tensor, k)
        return paired(run["outputs"], {"predictions": default}, run)
    if method == "randomization_select":
        from benchmarks.campaign.composed import permutation

        selection = permutation(
            x,
            y,
            p["randomization_seed"],
            n_components=k,
            n_permutations=p["n_permutations"],
            alpha=p["alpha"],
        )
        return paired(
            {"selected": selection["selected_indices"]},
            {"selected": np.flatnonzero(default)},
            {"versions": {name: version(name) for name in ("scipy", "scikit-learn")}},
        )
    if method == "uve_select":
        from benchmarks.cross_binding.stochastic_diagnostic_references import (
            run_draw_reference,
        )

        run = run_draw_reference(
            "uve.R",
            {
                "x": x.ravel().tolist(),
                "y": y.tolist(),
                "seed": p["noise_seed"],
                "n_components": k,
            },
        )
        fit = roles.UVE(n_components=k, preset="plsvarsel", min_features=0).fit(
            x, y, draws=run["records"]
        )
        run["versions"] = {"plsVarSel": run["version"]}
        keys = FIELDS[method] - {"selected"}
        return paired(
            dict(
                selected=np.sort(run["result"]["raw_selected_indices"]),
                **{key: run["result"][key] for key in keys},
            ),
            dict(
                selected=np.sort(fit.selected_indices_),
                **{key: fit.fit_result_[key] for key in keys},
            ),
            run,
            preset="plsvarsel",
            min_features=0,
        )
    if method == "wvc_select":
        run = run_r(
            "partial_outputs.R",
            {"X": x, "y": y},
            {"kind": "wvc", "ncomp": k, "normalize": True},
        )
        fit = roles.WVC(n_components=k, normalize=True, top_k=p["top_k"]).fit(x, y)
        keys = FIELDS[method] - {"selected"}
        order = np.argsort(-run["outputs"]["final_scores"].ravel(), kind="stable")
        return paired(
            dict(
                selected=order[: p["top_k"]],
                **{key: run["outputs"][key] for key in keys},
            ),
            dict(
                selected=fit.selected_indices_,
                **{key: fit.fit_result_[key] for key in keys},
            ),
            run,
            normalize=True,
            selection="stable top-k of package scores",
        )
    if method == "st_select":
        params = {key: p[key] for key in ("n_components", "shrink", "n_segments")}
        run = lane.run_plsvarsel("st", x, y, params, p["seed"])
        fit = roles.ST(**params).fit(x, y, draws=run["records"])
        press = np.array(run["result"]["press"]).reshape(-1, k)
        beta = np.array(run["result"]["coef"]).reshape(-1, x.shape[1])[press.argmin()]
        return paired(
            {"selected": np.flatnonzero(beta), "cv_press": press, "coefficients": beta},
            {
                "selected": np.sort(fit.selected_indices_),
                "cv_press": fit.fit_result_["cv_press"],
                "coefficients": fit.fit_result_["coefficients"],
            },
            run,
        )
    return intervals(method, x, y, p)


def intervals(method, x, y, p):
    from n4m import roles

    k = p["n_components"]
    folds = lane.contiguous_folds(len(x), 3)
    if method == "vip_spa_select":
        c = p["m_max"]
        run = deterministic.run_auswahl(
            lane, x, y, {"ncomp": k, "top_k": c, "cv": 3, "threshold": 0.3}, 0
        )
        fit = roles.VIPSPA(
            n_components=k, preset="auswahl_0_9", scale=False, top_k=c, cv=3
        ).fit(x, y)
        preset = "auswahl_0_9"
    elif method == "sipls_select":
        w = p["interval_width"]
        c = p["combination_size"]
        limits = [
            v for i in range(0, x.shape[1], w) for v in (i + 1, min(i + w, x.shape[1]))
        ]
        run = itoolbox.run_itoolbox(
            lane,
            x,
            y,
            {
                "fn": "sipls",
                "max_lv": k,
                "segments": [
                    (np.flatnonzero(folds == i) + 1).tolist() for i in range(3)
                ],
                "no_of_comb": c,
                "intervals": limits,
            },
            0,
        )
        fit = roles.SiPLS(n_components=k, interval_width=w, combination_size=c).fit(
            x, y, fold_ids=folds
        )
        preset = "itoolbox"
    else:
        preset = "mdatools"
        options = {
            "n_components": k,
            "preset": preset,
            "full_path": True,
            "component_selection": "minimum",
        }
        if method == "interval_select":
            w = p["interval_width"]
            d = p["interval_step"]
            limits = [[i + 1, i + w] for i in range(0, x.shape[1] - w + 1, d)]
            name, way, steps = "interval_select", "forward", 1
            model = roles.IntervalSelect(
                interval_width=w, interval_step=d, max_steps=steps, **options
            )
        else:
            n = p["n_intervals"]
            c = p["min_intervals"]
            limits = [
                [i + 1, i + w] for i, w in itoolbox.equal_intervals(x.shape[1], n)
            ]
            name, way, steps = "bipls", "backward", n - c
            model = roles.BiPLS(
                n_intervals=n, min_intervals=c, max_steps=steps, **options
            )
        run = deterministic.run_r(
            lane,
            name,
            "mdatools",
            x,
            y,
            {
                "ncomp": k,
                "folds": (folds + 1).tolist(),
                "limits": limits,
                "direction": way,
                "iterations": steps,
            },
            0,
        )
        fit = model.fit(x, y, fold_ids=folds)
    return paired(
        {"selected": np.unique(run["result"]["selected"])},
        {"selected": np.sort(fit.selected_indices_)},
        run,
        preset=preset,
        cv=3,
    )
