"""Generate R and MATLAB/Octave examples from public source and catalog roles."""

from __future__ import annotations

from breeding_examples import INPUTS as BREEDING, WITHOUT_X

import re
from functools import lru_cache

from public_api_docs import DEFAULT_R_SOURCE, scan_matlab_public_api, scan_r_public_api

# These operations use dedicated functions instead of the estimator registry.
_DIRECT = {
    "diagnostics.explain.linear_shap": (
        "linear_shap",
        "X, coefficients, reference, intercept",
        (
            "Use one row per spectrum, a coefficient matrix with one row per feature, "
            "a reference spectrum and one intercept per output."
        ),
    ),
    "diagnostics.explain.model_agnostic": (
        "model_agnostic_shap",
        "X, background, predict_batch",
        "Use training spectra as the background and a prediction function that returns one value per row.",
    ),
    "diagnostics.explain.tree_shap": (
        "tree_shap",
        "X, ensemble",
        "Supply spectra and the fitted tree ensemble in the n4m node format with zero-based indices.",
    ),
    "diagnostics.preflight_qualification": (
        "preflight_pca",
        "X, 2",
        "For the PCA check, use one row per spectrum and one column per wavelength.",
    ),
    "model_selection.fanova": (
        "fanova",
        "settings, losses, feature_types, bounds",
        (
            "Use a build with N4M_WITH_RFR=ON. Supply one row per trial, its validation loss, "
            "and the type and bounds of each parameter."
        ),
    ),
    "model_selection.mixed_effects": (
        "mixed_effects",
        "design, observations, groups",
        (
            "Use a build with N4M_WITH_MIXEFF=ON. Supply the fixed-effect design, "
            "observations and a matrix of group IDs with matching rows."
        ),
    ),
}

# Procedure inputs whose rows or columns have a specific interpretation.
_INPUTS = {
    "aom_pop.linear_stack_compress": (
        "base_coefficients",
        (
            "For one target, supply features by base outputs, "
            "one intercept and weight per base output and the final intercept."
        ),
    ),
    "models.local.local_ridge": (
        "X_train",
        "Use training spectra and their measured responses.",
    ),
    "models.pls.dynamic_pls": (
        "X_train",
        "Use training spectra and their measured responses.",
    ),
    "diagnostics.bh_adjust": ("p_values", "Use a single column of p-values."),
    "diagnostics.holm_adjust": ("p_values", "Use a single column of p-values."),
    "diagnostics.paired_distances": (
        "X",
        "Supply X and y with the same shape. Each row of y is paired with the corresponding row of X.",
    ),
    "diagnostics.repetition_spread": (
        "X",
        "Supply one integer sample ID per row. Repeated scans of the same sample share an ID.",
    ),
    "diagnostics.correlation_test": (
        "values",
        "Put one measurement in the single column of values and the paired one in y.",
    ),
    "diagnostics.classification_metrics": (
        "predicted",
        "Pair a column of held-out integer codes with observed codes in the same row order.",
    ),
    "diagnostics.model_selection": (
        "rmse",
        "Use one row per component count and one column per fold.",
    ),
    "diagnostics.linear_sum_assignment": (
        "costs",
        "Use the cost of each possible pairing as a matrix entry.",
    ),
    "diagnostics.regression_metrics": (
        "predicted",
        "Pair a column of predictions with observed values.",
    ),
    "diagnostics.model_comparison": (
        "scores",
        "scores holds one row per independent unit and two columns of paired scores.",
    ),
    "diagnostics.paired_bootstrap": (
        "scores",
        "scores holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.",
    ),
    "diagnostics.regression_scores": (
        "predicted",
        "Pair predictions with observations. Recover R² as r2_significand × 2^r2_exponent. The exponent is usually zero.",
    ),
    "model_selection.normalize_loss": (
        "losses",
        "Pair each loss with its positive baseline loss.",
    ),
    "model_selection.ranking": (
        "scores",
        "Use one row per comparison block and one column per candidate.",
    ),
    "model_selection.relative_gain": (
        "loss_pairs",
        "The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.",
    ),
    "preprocessing.signal_conversion.component_mixture": (
        "X_train",
        "X_train holds one concentration for each sample. With several components, give the component of each band in band_components.",
    ),
    "utilities.concentration_sampler": (
        "law",
        "law holds one row for each component with its Dirichlet parameter.",
    ),
    "utilities.target_sampler": (
        "concentrations",
        "concentrations holds the concentrations of two components, one sample for each row.",
    ),
    "utilities.ragged_summary": (
        "values",
        "Supply packed values and zero-based offsets including the final length.",
    ),
}

_HINTS = {
    "splitters.binned_strat_group_kfold": "The default five folds need at least five groups.",
    "splitters.spxy_g_fold": "The default five folds need at least five groups.",
    "utilities.transfer_metrics": "The default ten neighbours need more than 20 spectra in X and in X_target.",
    "aom_pop.aom_chain_fixed_fit": "This example removes a linear trend before fitting.",
    "preprocessing.scatter.weighted_snv": "Supply a positive weight for each channel.",
    "models.multiblock.on_pls": "Specify a unique component count for each block.",
    "models.multiblock.so_pls": "Specify the number of components for each block.",
    "models.pls.dynamic_pls": "Keep each sequence in time order.",
    "models.specialized.tensor_pls": "The two mode sizes must multiply to the number of columns.",
    "preprocessing.signal_conversion.splice_correction": "Set splices to the detector boundaries in wavelength units.",
    "preprocessing.signal_conversion.reflectance_from_references": "Supply a white reference value for each channel.",
    "preprocessing.resampling.resampler": "Choose new wavelengths inside the measured range.",
    "diagnostics.cluster_jaccard_matrix": "Give both cluster counts and number clusters from zero.",
    "diagnostics.factor_association_exact": "Use a small sample for exact enumeration.",
}

_PARAM_VALUES = {
    "top_k": 5,
    "n_neighbors": 10,
    "window_length": 5,
    "polyorder": 2,
    "window_size": 20,
    "start": 1,
    "end": 10,
    "num_samples": 10,
    "kernel_size": 5,
    "alphas": [1],
    "sigmas": [2],
    "edges": [0, 0.5, 1],
    "probabilities": [0.5],
    "chain_offsets": [0, 1, 2],
    "op_kinds": [0, 7],
    "param_offsets": [0, 0, 1],
    "band_centers": [1450, 1940],
    "band_sigmas": [30, 45],
    "band_amplitudes": [0.6, 1],
    "n_samples": 100,
    "coefficients": [1, -2],
    "stage_offsets": [0, 1, 2],
}


@lru_cache(maxsize=1)
def _bindings():
    registry = DEFAULT_R_SOURCE / "R" / "estimator_roles_generated.R"
    text = registry.read_text(encoding="utf-8")
    lines = {
        line.split()[0]: i
        for i, line in enumerate(text.splitlines(), 1)
        if line.startswith("n4m_") and " <- function(" in line
    }
    constructors = dict(re.findall(r'"([^"]+)" = "(n4m_\w+)"', text))
    return constructors, lines, scan_r_public_api(), scan_matlab_public_api()


def _parameters(mid, estimator):
    params = {
        p["name"]: _PARAM_VALUES.get(p["name"], p["name"])
        for p in estimator.get("params", [])
        if "default" not in p
    }
    if mid == "preprocessing.alignment.cow_align":
        params.update(interval_size=5, max_shift=2)
    if mid == "selection.irf":
        params.update(window_size=3, initial_intervals=4, n_iterations=20)
    if mid == "augmentation.environmental.temperature":
        params["temperature_delta"] = 3
    if mid == "augmentation.environmental.moisture":
        params["water_activity_delta"] = 0.1
    if mid == "preprocessing.scatter.weighted_snv":
        params["weights"] = "channel_weights"
    if mid == "aom_pop.aom_chain_fixed_fit":
        params.update(op_kinds=[7], param_offsets=[0, 1])
    if "op_kinds" in params:
        params["chain_params"] = [1]
    if mid == "splitters.kennard_stone":
        params["test_size"] = 0.25
    if mid == "preprocessing.resampling.resampler":
        params["target_wavelengths"] = "new_wavelengths"
    return params


def _target_hint(mid, estimator):
    if mid == "diagnostics.pca_reference_qc":
        return "Put test spectra in X and the reference spectra in X_target."
    if mid == "models.transfer.di_pls":
        return "Use unlabelled target-domain calibration spectra in X_target."
    if mid in ("diagnostics.pca_monitor", "diagnostics.pls_monitoring"):
        return "Put reference spectra in X and new spectra in X_target."
    if (
        mid != "utilities.transfer_metrics"
        and estimator["target_domain_alignment"][0]["alignment"] == "paired_rows"
    ):
        return "Pair source and target calibration spectra in the same row order."
    return "Supply target spectra on the same grid."


def _inputs(mid, estimator, role, params):
    required = {
        key
        for key, status in estimator.get("inputs", {}).items()
        if status == "required"
    }
    if mid == "diagnostics.pls_diagnostics":
        required.add("target_domain")
    fitted = estimator["kind"] == "estimator"
    train = (
        fitted
        or role == "augmenter"
        or mid in ("models.local.local_ridge", "models.pls.dynamic_pls")
    )
    x = "X_train" if train else "X"
    hint = (
        "Use training spectra only."
        if train
        else "Use one row per sample and one column per feature."
    )
    if fitted and role != "sample_filter":
        hint = "Use training and new spectra with the same columns in the same order."
    if ".genomic." in mid:
        hint = "Supply marker doses from 0 to 2, with the same markers in the same order for new samples."
    x, hint = _INPUTS.get(mid, (x, hint))
    hints = [hint]
    y = "y_train" if train else "y"
    if mid == "models.multiblock.o2pls":
        y = "Y_train"
        hints.append("The default fit needs at least four columns in each block.")
    elif mid == "models.heads.pls_cox":
        y = "survival"
        hints.append("Give time and event status (0 or 1) in two columns.")
    elif mid == "model_selection.normalize_loss":
        y = "baseline"
    elif mid in (
        "diagnostics.classification_metrics",
        "diagnostics.regression_metrics",
        "diagnostics.regression_scores",
    ):
        y = "observed"
    elif mid == "preprocessing.transfer.slope_bias":
        hints = ["Use one column per model. Match each row of training_predictions to its measured value in y_train."]
    elif mid == "preprocessing.orthogonalization.epo":
        y = "external_parameter"
        hints.append("Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal.")
        required.add("y")
    elif "y" in required and mid not in _INPUTS:
        hints.append("Match the response to the sample rows.")
    descriptions = {
        "labels": ("labels", "Provide integer labels for each sample."),
        "groups": ("groups", "Give a group ID for each row."),
        "feature_groups": ("feature_groups", "Give a group ID for each column."),
        "axis": ("wavelengths", "Supply increasing wavelengths in nm."),
        "blocks": ("block_sizes", "Give the number of columns in each block."),
        "fold_ids": ("fold_ids", "Assign each row to a fold from 0 to 4."),
    }
    args = {"y": y} if "y" in required else {}
    if "target_domain" in required:
        descriptions["target_domain"] = ("X_target", _target_hint(mid, estimator))
    for key, (var, text) in descriptions.items():
        if key in required:
            args[key] = var
            hints.append(text)
    if mid == "models.regularized.weighted_pls":
        args["sample_weight"] = "weights"
        hints.append("Supply a positive weight for each training sample.")
    if "chain_offsets" in params:
        hints.append("This example compares unmodified spectra and linear detrending.")
    if mid in _HINTS:
        hints.append(_HINTS[mid])
    return x, args, " ".join(hints)


def _r_code(symbol, role, x, params, inputs):
    def value(v):
        return "c(" + ", ".join(map(str, v)) + ")" if isinstance(v, list) else str(v)

    names = {"target_domain": "X_target"}
    if role == "classifier":
        names["labels"] = "y"
    fields = [f"{k} = {value(v)}" for k, v in params.items()]
    params_text = ", ".join(fields)
    if len(params_text) + len(symbol) > 79:
        params_text = "\n  " + ",\n  ".join(fields) + "\n"
    args = ", ".join([x] + [f"{names.get(k, k)} = {v}" for k, v in inputs.items()])
    output, function = {
        "generic": ("result", "n4m_run"),
        "splitter": ("folds", "n4m_split"),
        "augmenter": ("augmented", "n4m_augment"),
    }.get(role, ("fit", "n4m_estimator_fit"))
    lines = [
        f"spec <- {symbol}({params_text})",
        f"{output} <- {function}(spec, {args})",
    ]
    if role in ("classifier", "regressor"):
        lines.append("predictions <- predict(fit, X_new)")
    elif role in ("selector", "transformer"):
        lines.append("transformed <- n4m_estimator_transform(fit, X_new)")
    elif role == "sample_filter":
        lines.append(f"keep <- n4m_sample_mask(fit, {args})")
    return "\n".join(lines)


def _matlab_code(mid, procedure, role, x, params, inputs):
    def value(v):
        return "[" + " ".join(map(str, v)) + "]" if isinstance(v, list) else str(v)

    def struct(items):
        fields = [f"'{k}', {value(v)}" for k, v in items.items()]
        if len(", ".join(fields)) > 68:
            return "struct( ...\n    " + ", ...\n    ".join(fields) + ")"
        return "struct(" + ", ".join(fields) + ")"

    aux = dict(inputs)
    y = aux.pop("y", "[]")
    reference = aux.pop("target_domain", "[]")
    if "blocks" in aux:
        aux["block_sizes"] = aux.pop("blocks")
    if procedure:
        lines = []
        if params:
            lines.append(f"params = {struct(params)};")
        if aux:
            lines.append(f"aux = {struct(aux)};")
        args = [
            f"'{mid}'",
            x,
            "params" if params else "struct()",
            reference,
            y,
            "aux" if aux else "struct()",
        ]
        while args[-1] in ("[]", "struct()"):
            args.pop()
        lines.append(f"result = n4m.procedure({', '.join(args)});")
        if role == "splitter":
            lines.append(
                "folds = result.folds;  % Add 1 to train and test indices before indexing X."
            )
        return "\n".join(lines)
    if reference != "[]":
        aux["X_target"] = reference
    args = [x, y, struct(aux)] if aux else [x, y]
    lines = [f"step = struct('method_id', '{mid}');"]
    if params:
        lines.append(f"step.params = {struct(params)};")
    lines += ["model = n4m.RolePipeline({step});", f"model.fit({', '.join(args)});"]
    if role in ("classifier", "regressor"):
        lines.append("predictions = model.predict(X_new);")
    elif role in ("selector", "transformer"):
        lines.append("transformed = model.transform(X_new);")
    elif role == "sample_filter":
        lines.append("keep = model.fitKeepMask();")
    lines.append("model.close();")
    return "\n".join(lines)


def examples(method: dict) -> list[dict[str, str]]:
    """Return copyable examples without loading a native binding at build time."""
    mid = method["method_id"]
    constructors, lines, r, matlab = _bindings()
    if mid in WITHOUT_X:
        group, fields, inputs = WITHOUT_X[mid]
        rsym, msym = constructors[mid], "procedure"
        kernels = group == "kernels"
        rcode = f"spec <- {rsym}()\n"
        if kernels:
            rcode += "".join(f"dimnames({f}) <- list({ids}, {ids})\n" for f, ids in fields.items())
        named = ", ".join(f"{f} = {f}" for f in fields)
        rcode += f"result <- n4m_run(spec, {group} = list({named}))"
        mcode = "".join(
            f"aux.{group}.{f} = " + (f"{{{ids}, {f}}};\n" if kernels else f"{f};\n")
            for f, ids in fields.items()
        )
        mcode += f"result = n4m.procedure('{mid}', [], struct(), [], [], aux);"
    elif (method.get("estimator") or {}).get("x_required") is False:
        rsym, msym = constructors[mid], "Estimator"
        inputs = "Use one response and one genotype label per plot, with repeated plots per genotype."
        rcode = """fit <- n4m_mixed_model(yield ~ 1, ~ genotype, data = plots)
predictions <- predict(fit, classify = "genotype")"""
        mcode = """model = n4m.Estimator('models.mixed.mixed_model', struct('random', '~ genotype'));
inputs.factors.genotype = genotype;
model.fit([], yield_train, inputs);
predictions = model.query('predict', struct('classify', 'genotype'));
delete(model);"""
    elif mid in BREEDING:
        fields, inputs = BREEDING[mid]
        rsym = constructors[mid]
        factors = ", ".join(f"{f} = {f}" for f in fields)
        mcode = "".join(f"aux.factors.{f} = {f};\n" for f in fields)
        if method["estimator"]["kind"] == "procedure":
            msym = "procedure"
            rcode = f"spec <- {rsym}()\nresult <- n4m_run(spec, X, factors = list({factors}))"
            mcode += f"result = n4m.procedure('{mid}', X, struct(), [], [], aux);"
        else:
            msym = "Estimator"
            rcode = f"""spec <- {rsym}()
fit <- n4m_estimator_fit(spec, X_train, y_train,
                         factors = list({factors}))
predictions <- predict(fit, X_new)"""
            mcode += f"""model = n4m.Estimator('{mid}');
model.fit(X_train, y_train, aux);
predictions = model.predict(X_new);
delete(model);"""
    elif mid in _DIRECT:
        rsym, args, inputs = _DIRECT[mid]
        msym = rsym
        rcode = f"result <- {rsym}({args})"
        mcode = f"result = n4m.{msym}({args});"
    elif method.get("estimator"):
        estimator = method["estimator"]
        role = estimator["roles"].strip("[]").split(",")[0]
        procedure = estimator["kind"] == "procedure"
        rsym = constructors[mid]
        msym = "procedure" if procedure else "RolePipeline"
        params = _parameters(mid, estimator)
        x, args, inputs = _inputs(mid, estimator, role, params)
        rcode = _r_code(rsym, role, x, params, args)
        mcode = _matlab_code(mid, procedure, role, x, params, args)
        if mid == "preprocessing.transfer.slope_bias":
            rcode = (
                "X_train <- as.matrix(training_predictions)\n"
                "X_new <- as.matrix(new_predictions)\n" + rcode
            )
            mcode = (
                "X_train = training_predictions;\n"
                "X_new = new_predictions;\n" + mcode
            )
    else:
        return []
    r_entry, m_entry = r.get(rsym), matlab.get(msym)
    if not r_entry or not m_entry:
        raise ValueError(
            f"{mid} has no matching public export for {rsym} or n4m.{msym}"
        )
    r_source = r_entry.source
    if rsym in lines:
        r_source += f"#L{lines[rsym]}"
    r_signature = r_declaration = r_entry.signature
    m_signature = m_entry.signature
    if msym == "RolePipeline":
        m_signature = "(steps, featureNames, options)"
    if r_signature and len(r_signature) > 76:
        r_signature = "(" + ", ".join(p.name for p in r_entry.parameters[:3]) + ", ...)"
    return [
        {
            "language": "R",
            "lexer": "r",
            "code": "library(n4m)\n" + rcode,
            "inputs": inputs,
            "source": r_source,
            "signature": f"{rsym}{r_signature}",
            "declaration": f"{rsym}{r_declaration}",
        },
        {
            "language": "MATLAB / Octave",
            "lexer": "matlab",
            "code": "addpath('bindings/matlab');\n" + mcode,
            "inputs": inputs,
            "source": m_entry.source,
            "signature": f"n4m.{msym}{m_signature}",
            "declaration": f"n4m.{msym}{m_signature}",
        },
    ]
