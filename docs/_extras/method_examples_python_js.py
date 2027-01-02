"""Generate Python and WASM examples from the public bindings and catalogue inputs."""

from __future__ import annotations

from breeding_examples import INPUTS as BREEDING, WITHOUT_X

import re
from functools import lru_cache
from pathlib import Path

from public_api_docs import PublicApiIndex, binding_for_catalog, scan_public_api

_ROOT = Path(__file__).resolve().parents[2]
_JS = "bindings/js/src/"
_PY = "bindings/python/src/"
_ROLES = "estimatorRolesGenerated.ts"
_JS_IMPORT = 'import * as n4m from "@nirs4all/methods";\n\nawait n4m.loadModule();\n'
_JS_MATRIX = "Use matrices with rows, cols and a row-major Float64Array named data. "

# Each function below lives outside the estimator registry. Match the Python
# export against the catalogue and link to the corresponding TypeScript source.
_DIRECT = {
    "diagnostics.preflight_qualification": (
        "pca(X, 2)",
        "preflightDiagnostics.ts",
        "preflightPca(X, 2)",
        "For the PCA check, put one spectrum in each row of X. This example keeps two components.",
    ),
    "diagnostics.explain.linear_shap": (
        "linear_shap(X, coefficients, reference=reference, intercept=intercept)",
        "explain.ts",
        "linearShap({ X, coefficients, reference, intercept })",
        (
            "Use spectra X, the fitted feature-by-output coefficient matrix, a reference spectrum "
            "and one intercept per output."
        ),
    ),
    "diagnostics.explain.tree_shap": (
        "tree_shap(X, ensemble)",
        "explain.ts",
        "treeShap({ X, trees })",
        "Use spectra X with the same feature order as the fitted tree ensemble.",
    ),
    "diagnostics.explain.model_agnostic": (
        "explain(predict_batch, X, background=background)",
        "explain.ts",
        "explainModel({ X, background, predictBatch })",
        (
            "Choose representative calibration spectra for background. Supply a function that predicts "
            "one response per spectrum."
        ),
    ),
    "model_selection.fanova": (
        "fanova(X, y, feature_types, bounds)",
        "componentAnalysis.ts",
        "fanova(X, y, featureTypes, bounds)",
        (
            "Use a build with N4M_WITH_RFR=ON and check the returned state. Use one trial per row of X, a score column y and two bounds per "
            "parameter. Code continuous parameters as zero and categorical ones by their category count."
        ),
    ),
    "model_selection.mixed_effects": (
        "mixed_effects(X, y, groups)",
        "componentAnalysis.ts",
        "mixedEffects(X, y, groups)",
        (
            "Use a build with N4M_WITH_MIXEFF=ON and check the returned state. Include any intercept in the design matrix X. "
            "Give each row a response y and a group code."
        ),
    ),
}

# Values for example settings shared by Python and JS. Other required
# parameters refer to data supplied by the reader, e.g. white_reference.
_VALUES = {
    "chain_offsets": "[0, 1, 2]",
    "op_kinds": "[0, 7]",
    "param_offsets": "[0, 0, 1]",
    "band_centers": "[1450.0, 1940.0]",
    "band_sigmas": "[30.0, 45.0]",
    "band_amplitudes": "[0.6, 1.0]",
    "n_samples": "100",
    "coefficients": "[1.0, -2.0]",
    "stage_offsets": "[0, 1, 2]",
    "chain_params": "[1.0]",
    "window_length": "7",
    "polyorder": "2",
    "n_neighbors": "10",
    "window_size": "20",
    "start": "2",
    "end": "10",
    "edges": "[0.25, 0.5, 0.75]",
    "num_samples": "8",
    "kernel_size": "5",
    "alphas": "[0.0, 1.0]",
    "sigmas": "[1.0, 2.0]",
    "top_k": "4",
    "probabilities": "[0.25, 0.5, 0.75]",
}

# Procedures whose first argument is not a matrix of sample spectra.
_DATA = {
    "aom_pop.linear_stack_compress": (
        "coefficients",
        "",
        "Use the base coefficient columns and intercepts, then the fitted meta weights and intercept.",
    ),
    "diagnostics.bh_adjust": (
        "p_values",
        "",
        "Supply one column of p-values from the same family of tests.",
    ),
    "diagnostics.holm_adjust": (
        "p_values",
        "",
        "Supply one column of p-values from the same family of tests.",
    ),
    "diagnostics.paired_distances": (
        "X",
        "y",
        "Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.",
    ),
    "diagnostics.repetition_spread": (
        "X",
        None,
        "Supply one integer sample ID per row. Repeated scans of the same sample share an ID.",
    ),
    "diagnostics.correlation_test": (
        "values",
        "y",
        "Pass one column in values and the paired measurements in y.",
    ),
    "diagnostics.classification_metrics": (
        "predicted_codes",
        "observed_codes",
        "Use one column of held-out integer predictions with observed codes in the same row order.",
    ),
    "diagnostics.linear_sum_assignment": (
        "costs",
        "",
        "Each cell gives the cost of pairing its row and column.",
    ),
    "diagnostics.model_selection": (
        "errors",
        "",
        "Use validation errors with component counts as rows and folds as columns.",
    ),
    "diagnostics.regression_metrics": (
        "predictions",
        "observed",
        "Align held-out predictions with measured values in sample order.",
    ),
    "diagnostics.model_comparison": (
        "scores",
        "",
        "scores holds one row per independent unit and two columns of paired scores.",
    ),
    "diagnostics.paired_bootstrap": (
        "scores",
        "",
        "scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.",
    ),
    "diagnostics.regression_scores": (
        "predictions",
        "observed",
        "Align predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.",
    ),
    "model_selection.normalize_loss": (
        "losses",
        "baseline",
        "Match each loss to a positive baseline loss in the same row.",
    ),
    "model_selection.ranking": (
        "scores",
        "",
        "Use one row per comparison block and one column per candidate.",
    ),
    "model_selection.relative_gain": (
        "losses",
        "",
        "The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.",
    ),
    "preprocessing.signal_conversion.component_mixture": (
        "X_train",
        "",
        "X_train holds one concentration for each sample. With several components, give the component of each band in band_components.",
    ),
    "utilities.concentration_sampler": (
        "law",
        "",
        "law holds one row for each component with its Dirichlet parameter.",
    ),
    "utilities.target_sampler": (
        "concentrations",
        "",
        "concentrations holds the concentrations of two components, one sample for each row.",
    ),
    "utilities.ragged_summary": (
        "values",
        "",
        "Pack the measurements of all samples into one column. The offsets go from zero to its row count.",
    ),
}

_HINTS = {
    "splitters.binned_strat_group_kfold": "The default five folds need at least five groups.",
    "splitters.spxy_g_fold": "The default five folds need at least five groups.",
    "utilities.transfer_metrics": "The default ten neighbours need more than 20 spectra in X and in X_target.",
    "diagnostics.adjusted_rand_index": "The role requires X only for the row count. Pass any matrix with one row per sample.",
    "diagnostics.cluster_jaccard_matrix": "The role requires X only for the row count. Pass any matrix with one row per sample. Give both cluster counts.",
    "diagnostics.factor_association_exact": "The role requires X only for the row count. Pass any matrix with one row per sample. Use integer codes for categorical y.",
    "models.multiblock.o2pls": "The default fit needs at least four columns in each block.",
    "preprocessing.alignment.cow_align": "The default interval spans 32 channel spacings. Supply at least 33 channels.",
    "selection.irf": "Allow at least 29 channels for the 20 initial windows of width 10.",
    "splitters.kbins_stratified": "Use enough samples in each response bin to form both subsets.",
    "models.pls.pls_canonical": "Use at least two response columns for the default two components.",
    "models.pls.pls_svd": "Use at least two response columns for the default two components.",
    "models.specialized.tensor_pls": "Each row is a flattened sample of dimensions mode_j by mode_k.",
    "preprocessing.signal_conversion.reflectance_from_references": "Supply a white reference value for each channel.",
    "preprocessing.signal_conversion.splice_correction": "Give the detector join positions in the units of the axis.",
}


@lru_cache(maxsize=1)
def _api() -> PublicApiIndex:
    return scan_public_api()


@lru_cache(maxsize=1)
def _classes() -> dict[str, tuple[str, int]]:
    """Match exact registered IDs, including classes with ambiguous short names."""
    source = (_ROOT / _JS / _ROLES).read_text(encoding="utf-8")
    lines = {
        line.split()[2]: i
        for i, line in enumerate(source.splitlines(), 1)
        if line.startswith("export class ")
    }
    return {
        method_id: (name, lines[name])
        for method_id, name in re.findall(
            r'NativeMethod\.register\("([^"]+)",\s*(\w+)\);', source
        )
    }


def _python(binding: dict, signature: str, body: str, hint: str) -> dict[str, str]:
    return {
        "language": "Python",
        "lexer": "python",
        "code": f"{binding['import']}\n\n{body}",
        "inputs": hint,
        "signature": signature,
        "declaration": f"{binding['symbol']}{binding['signature']}",
        "source": f"{_PY}{binding['source']}#L{binding['source_line']}",
    }


def _javascript(source: str, signature: str, body: str, hint: str) -> dict[str, str]:
    return {
        "language": "JavaScript / WASM",
        "lexer": "javascript",
        "code": _JS_IMPORT + body,
        "inputs": _JS_MATRIX + hint,
        "signature": signature,
        "declaration": signature,
        "source": _JS + source,
    }


def _direct(method: dict, binding: dict) -> list[dict[str, str]]:
    key = method["method_id"]
    name = binding["symbol"]
    if key in {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}:
        fit = f"{name}().fit" if key == "aom_pop.linear_ridge_stack" else name
        code = f"model = {fit}(X_train, y_train)\npredictions = model.predict(X_new)"
        hint = "Pair calibration spectra with measured responses. Keep the same columns for new samples."
        return [_python(binding, f"{fit}(X_train, y_train)", code, hint)]

    call, file, js_call, hint = _DIRECT[key]
    code = "result = " + call
    if key == "diagnostics.explain.tree_shap":
        code = """import numpy as np
from n4m.explain import TreeEnsemble

# forest is a fitted single-output scikit-learn RandomForestRegressor.
trees = [model.tree_ for model in forest.estimators_]
left = np.concatenate([t.children_left for t in trees])
ensemble = TreeEnsemble(
    tree_offsets=np.cumsum([0] + [t.node_count for t in trees]),
    feature=np.where(left < 0, -1, np.concatenate([t.feature for t in trees])),
    threshold=np.concatenate([t.threshold for t in trees]),
    left=left,
    right=np.concatenate([t.children_right for t in trees]),
    cover=np.concatenate([t.weighted_n_node_samples for t in trees]),
    value=np.concatenate([t.value[:, 0, 0] for t in trees]),
    n_outputs=1,
    tree_scale=1 / len(trees),
)
result = tree_shap(X, ensemble)"""
    if not call.startswith(name + "("):
        raise ValueError(f"{key} does not match the Python export {name}")
    prefix = "await " if js_call.startswith("explainModel(") else ""
    extra = {
        "diagnostics.explain.tree_shap": " Supply a FlatTreeEnsemble as trees.",
        "diagnostics.explain.linear_shap": " Supply reference and intercept as Float64Array vectors.",
        "diagnostics.explain.model_agnostic": " predictBatch receives the flattened rows, row count and feature count.",
        "model_selection.fanova": " Supply featureTypes as a Uint32Array.",
        "model_selection.mixed_effects": " Use a BigInt64Array for the data in the groups matrix.",
    }
    return [
        _python(binding, call, code, hint),
        _javascript(
            file,
            js_call,
            f"const result = {prefix}n4m.{js_call};",
            hint + extra.get(key, ""),
        ),
    ]


def _settings(role: dict, hints: list[str]) -> tuple[str, str]:
    values = {
        p["name"]: _VALUES.get(p["name"], p["name"])
        for p in role.get("params", [])
        if "default" not in p
    }
    if "op_kinds" in values:
        values["chain_params"] = _VALUES["chain_params"]
        hints.append("The two operators are identity and first-degree detrending.")
    py, js = [], []
    for key, value in values.items():
        if key in {"n_components_per_block", "n_unique_per_block"}:
            py.append(f"{key}=[1] * len(blocks)")
            js.append(f"{key}: blocks.map(() => 1)")
        else:
            py.append(f"{key}={value}")
            js.append(key if key == value else f"{key}: {value}")
    if len(py) > 2:
        return "\n    " + ",\n    ".join(py) + ",\n", "{\n  " + ",\n  ".join(
            js
        ) + ",\n}"
    return ", ".join(py), "{ " + ", ".join(js) + " }" if js else ""


def examples(method: dict) -> list[dict[str, str]]:
    """Build usage examples without importing a native package during the docs build."""
    key = method["method_id"]
    role = method.get("estimator")
    binding = binding_for_catalog(method, _api())
    if not role:
        return _direct(method, binding)
    name, line = _classes()[key]
    if key in WITHOUT_X:
        group, fields, hint = WITHOUT_X[key]
        py = ", ".join(
            f'"{f}": ({ids}, {f})' if group == "kernels" else f'"{f}": {f}'
            for f, ids in fields.items()
        )
        js = ", ".join(
            f"{f}: [{ids}, {f}]" if group == "kernels" else f for f, ids in fields.items()
        )
        return [
            _python(binding, f"{name}.run(...)", f"result = {name}().run({group}={{{py}}})", hint),
            _javascript(
                f"{_ROLES}#L{line}",
                f"{name}.run(...)",
                f"const result = new n4m.{name}().run(null, undefined, {{ {group}: {{ {js} }} }});",
                hint,
            ),
        ]
    if key in BREEDING:
        fields, hint = BREEDING[key]
        factors = ", ".join(f'"{f}": {f}' for f in fields)
        js_fields = ", ".join(fields)
        if role["kind"] == "procedure":
            py = f"result = {name}().run(X, factors={{{factors}}})"
            js = f"const result = new n4m.{name}().run(X, undefined, {{ factors: {{ {js_fields} }} }});"
            op = "run"
        else:
            py = f"""model = {name}()
model.fit(X_train, y_train, factors={{{factors}}})
predictions = model.predict(X_new)"""
            js = f"""const model = new n4m.{name}();
let predictions;
try {{
  model.fit(XTrain, yTrain, {{ factors: {{ {js_fields} }} }});
  predictions = model.predict(XNew);
}} finally {{
  model.dispose();
}}"""
            op = "fit"
        return [
            _python(binding, f"{name}.{op}(...)", py, hint),
            _javascript(f"{_ROLES}#L{line}", f"{name}.{op}(...)", js, hint),
        ]
    if role.get("x_required") is False:
        hint = "Use one response and one genotype label per plot, with repeated plots per genotype."
        py = """model = MixedModel(random="~ genotype")
model.fit(y=yield_train, factors={"genotype": genotype})
predictions = model.query("predict", classify="genotype")"""
        js = """const model = new n4m.MixedModel({ random: "~ genotype" });
let predictions;
try {
  model.fit(null, yieldTrain, { factors: { genotype } });
  predictions = model.query("predict", { classify: "genotype" });
} finally {
  model.dispose();
}"""
        return [
            _python(binding, f"{name}.fit(y=yield_train, factors=...)", py, hint),
            _javascript(f"{_ROLES}#L{line}", f"{name}.fit(null, yieldTrain, inputs)", js, hint),
        ]
    task = role["roles"].strip("[]").split(", ")[0]
    train = role["kind"] == "estimator" or task == "augmenter"
    x, y = ("X_train", "y_train") if train else ("X", "y")
    hints = ["Use one sample per row."]
    if key in _DATA:
        x, y, hints[0] = _DATA[key]
    if key in _HINTS:
        hints.append(_HINTS[key])
    params_py, params_js = _settings(role, hints)
    required = {
        k for k, status in role.get("inputs", {}).items() if status == "required"
    }
    if key == "diagnostics.pls_diagnostics":
        required.add("target_domain")
    if key == "preprocessing.orthogonalization.epo":
        required.add("y")
        y = "external_parameter"
    elif key == "preprocessing.transfer.slope_bias":
        x = "predictions"
        hints.append("Use one column per model in predictions and new_predictions.")
    if key == "models.regularized.weighted_pls":
        required.add("sample_weight")
    if task == "classifier":
        required.remove("labels")
        required.add("y")
        y = "class_ids"
        hints.append("Give each calibration spectrum an integer class code.")
    elif "y" in required and key not in _DATA and key != "models.multiblock.o2pls":
        hints.append(
            {
                "models.heads.pls_cox": "The two response columns are time and event indicator.",
                "preprocessing.orthogonalization.epo": "Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal.",
            }.get(key, f"Put the corresponding measured responses in {y}.")
        )

    args = [x, y] if "y" in required else [x]
    py_args = args.copy()
    js_args = args.copy()
    fields = []
    for field, js_field, hint in (
        ("labels", "labels", "Assign an integer label to each row."),
        ("groups", "groups", "Give each row an integer group code."),
        (
            "sample_weight",
            "sampleWeight",
            "Supply one positive weight per calibration sample.",
        ),
        ("axis", "axis", "List wavelengths in column order."),
        ("blocks", "blocks", "List the number of columns in each block."),
        ("feature_groups", "featureGroups", "Assign a group code to each column."),
        (
            "fold_ids",
            "foldIds",
            "Assign calibration samples to folds using codes 0 to 4.",
        ),
        ("target_domain", "XTarget", "Supply the second matrix as X_target."),
    ):
        if field not in required:
            continue
        if field == "target_domain":
            field = "X_target"
            if key in {"utilities.transfer_metrics", "utilities.transfer_choice"}:
                hint = (
                    "Use X and X_target for the two populations with the same columns."
                )
            elif role["target_domain_alignment"][0]["alignment"] == "paired_rows":
                hint = f"Pair each row of X_target with the same sample in {x}."
            elif key == "diagnostics.pca_reference_qc":
                hint = (
                    "Use query spectra in X and frozen calibration spectra in X_target."
                )
            elif key == "models.transfer.di_pls":
                hint = "Use unlabelled target-domain calibration spectra in X_target."
            else:
                hint = "Use calibration spectra in X and new spectra in X_target."
        hints.append(hint)
        py_args.append(f"{field}={field}")
        if task in {"splitter", "augmenter"}:
            js_args.append(field)
        else:
            fields.append(field if js_field == field else f"{js_field}: {field}")
    if fields:
        if len(js_args) == 1:
            js_args.append("undefined")
        js_args.append("{ " + ", ".join(fields) + " }")

    action = {"splitter": "split", "augmenter": "augment", "generic": "run"}.get(
        task, "fit"
    )
    py_call = f"{action}({', '.join(py_args)})"
    js_call = f"{action}({', '.join(js_args)})"
    py_init = f"{name}({params_py})"
    js_init = f"new n4m.{name}({params_js})"
    if action == "fit":
        if task == "sample_filter":
            hints.append("A true value keeps that training row.")
            out, py_apply, js_apply = (
                "keep",
                f"get_mask({', '.join(args)})",
                f"getMask({', '.join(args)})",
            )
        else:
            if key != "preprocessing.transfer.slope_bias":
                hints.append("Keep the same columns for new samples in X_new.")
            out, py_apply, js_apply = {
                "regressor": ("predictions", "predict(X_new)", "predict(X_new)"),
                "classifier": ("classes", "predict(X_new)", "predictLabels(X_new)"),
                "selector": ("selected", "transform(X_new)", "transform(X_new)"),
                "transformer": ("transformed", "transform(X_new)", "transform(X_new)"),
            }[task]
            if key == "preprocessing.transfer.slope_bias":
                py_apply = js_apply = "transform(new_predictions)"
        py_body = f"model = {py_init}\nmodel.{py_call}\n{out} = model.{py_apply}"
        if task == "classifier" and key.startswith(("models.", "aom_pop.")):
            py_body = (
                "import numpy as np\n\n"
                "class_ids = np.asarray(y_train).ravel()  # One integer class code per sample.\n"
                + py_body
            )
        elif key == "preprocessing.transfer.slope_bias":
            py_body = "predictions = old_model_predictions.reshape(-1, 1)\n" + py_body
        elif key == "models.specialized.tensor_pls":
            py_body = "mode_j, mode_k = 6, 5  # X_train has 6 * 5 columns.\n" + py_body
        js_apply_line = f"  {out} = model.{js_apply};"
        if role["roles"] == "[regressor, transformer]":
            py_body += "\ntransformed = model.transform(X_new)"
            js_apply_line += "\n  transformed = model.transform(X_new);"
            out += ", transformed"
        js_body = (
            f"const model = {js_init};\nlet {out};\ntry {{\n  model.{js_call};\n"
            f"{js_apply_line}\n}} finally {{\n  model.dispose();\n}}"
        )
    else:
        py_out = js_out = {"split": "folds", "augment": "X_aug", "run": "result"}[
            action
        ]
        if action == "augment" and "y" in required:
            py_out, js_out = "X_aug, y_aug", "{ X: X_aug, Y: y_aug }"
        py_expr = f"{py_init}.{py_call}"
        if action == "split":
            py_expr = f"list({py_expr})"
        py_body = f"{py_out} = {py_expr}"
        js_body = f"const {js_out} = {js_init}.{js_call};"
    if key == "preprocessing.feature_selection.spectral_encoding":
        py_body += """

# Standalone encoders and affine export
from n4m.decomposition import LVSE, GCU

local = LVSE(width=32, rank=2, overlap=0.5).fit(X_train)
Z_new = local.transform(X_new)
A, offset = local.export_linear_operator()
# Z_new == X_new @ A.T + offset

global_factors = GCU(rank=16, max_iter=60).fit(X_train)
H_new = global_factors.transform(X_new)"""
    hint = " ".join(hints)
    return [
        _python(binding, f"{name}.{py_call}", py_body, hint),
        _javascript(f"{_ROLES}#L{line}", f"{name}.{js_call}", js_body, hint),
    ]
