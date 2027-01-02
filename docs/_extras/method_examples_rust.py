"""Rust article examples using the public n4m crate and the catalogue role contracts."""

from __future__ import annotations

from breeding_examples import INPUTS as BREEDING, WITHOUT_X

_SRC = "bindings/rust/n4m/src/"

# Public functions outside the generic role registry. The two Python-only
# stacking estimators have no corresponding n4m Rust constructor.
_DIRECT = {
    "diagnostics.preflight_qualification": (
        "preflight",
        "pca",
        "&ctx, x, 2",
        "For a two-component PCA check, use a MatrixRef with one row per spectrum and one column per wavelength.",
    ),
    "diagnostics.explain.linear_shap": (
        "explain",
        "linear_shap",
        "&ctx, x, coefficients, &reference, Some(&intercept), None",
        "Use MatrixRef views for x and the feature-by-output coefficients. Supply one reference value per feature and one intercept per output.",
    ),
    "diagnostics.explain.tree_shap": (
        "explain",
        "tree_shap",
        "&ctx, x, ensemble, None",
        "Use a MatrixRef of spectra and a fitted n4m::explain::TreeEnsemble with the same feature order.",
    ),
    "diagnostics.explain.model_agnostic": (
        "explain",
        "model_agnostic_shap",
        "&ctx, x, background, None, Default::default(),\n    |batch| model.predict(&ctx, batch.as_ref())",
        "Use MatrixRef views for x and a representative calibration background, and a fitted single-output regressor.",
    ),
    "model_selection.fanova": (
        "component_analysis",
        "fanova",
        "x, y, &feature_types, bounds, None,\n    &n4m::component_analysis::FanovaOptions::new()?",
        (
            "Enable the fANOVA backend. Use MatrixRef views for trial settings x, one score per trial y and two bounds per parameter. "
            "Set each feature type to zero for a continuous parameter or to its category count."
        ),
    ),
    "model_selection.mixed_effects": (
        "component_analysis",
        "mixed_effects",
        "x, y, &groups, 1,\n    &n4m::component_analysis::MixedEffectsOptions::new()?",
        (
            "Enable the mixed-effects backend. Use MatrixRef views for the design x including any intercept and the response y. "
            "Supply one integer group code per row for a random intercept."
        ),
    ),
}

# Example arguments for parameters without native defaults. Use named inputs
# for measurements or settings that depend on the layout of the user's data.
_ARGUMENTS = {
    "chain_offsets": "&[0, 1, 2]",
    "op_kinds": "&[0, 7]",
    "param_offsets": "&[0, 0, 1]",
    "stage_offsets": "&[0, 1, 2]",
    "chain_params": "&[1.0]",
    "base_intercepts": "&base_intercepts",
    "meta_weights": "&meta_weights",
    "meta_intercept": "&meta_intercept",
    "n_clusters_a": "n_clusters_a",
    "n_clusters_b": "n_clusters_b",
    "window_length": "7",
    "polyorder": "2",
    "n_neighbors": "10",
    "n_unique_per_block": "&vec![1; block_sizes.len()]",
    "n_components_per_block": "&vec![1; block_sizes.len()]",
    "window_size": "20",
    "mode_j": "mode_j",
    "mode_k": "mode_k",
    "start": "2",
    "end": "10",
    "edges": "&[0.25, 0.5, 0.75]",
    "num_samples": "8",
    "white_reference": "&white_reference",
    "splices": "&splices",
    "kernel_size": "5",
    "alphas": "&[0.0, 1.0]",
    "sigmas": "&[1.0, 2.0]",
    "top_k": "4",
    "probabilities": "&[0.25, 0.5, 0.75]",
    "offsets": "&offsets",
    "wavelengths": "&wavelengths",
    "band_centers": "&[1450.0, 1940.0]",
    "band_sigmas": "&[30.0, 45.0]",
    "band_amplitudes": "&[0.6, 1.0]",
    "n_samples": "100",
    "coefficients": "&[1.0, -2.0]",
}

# Selected named outputs of the generic procedures. Each getter reflects
# the payload type returned by the public Rust MethodResult API.
_RESULTS = {
    "aom_pop.aom_chain_scores": ("double_matrix", ["candidate_scores"]),
    "aom_pop.linear_ridge_grid": ("double_matrix", ["alphas"]),
    "aom_pop.linear_stack_compress": ("double_matrix", ["coefficients", "intercept"]),
    "diagnostics.adjusted_rand_index": ("scalar", ["ari"]),
    "diagnostics.approximate_press": ("double_matrix", ["rmse_per_component"]),
    "diagnostics.bh_adjust": ("double_matrix", ["adjusted"]),
    "diagnostics.cluster_jaccard_matrix": ("double_matrix", ["jaccard"]),
    "diagnostics.correlation_test": ("scalar", ["coefficient", "p_value"]),
    "diagnostics.energy_distance": ("double_matrix", ["energy"]),
    "diagnostics.factor_association_exact": ("scalar", ["p_value"]),
    "diagnostics.group_means": ("double_matrix", ["means"]),
    "diagnostics.hdbscan": ("int64_vector", ["labels"]),
    "diagnostics.holm_adjust": ("double_matrix", ["adjusted"]),
    "diagnostics.linear_sum_assignment": ("int64_vector", ["row_ind", "col_ind"]),
    "diagnostics.local_density": ("double_matrix", ["lof_values"]),
    "diagnostics.model_selection": (
        "int_vector",
        ["best_n_components", "one_se_n_components"],
    ),
    "diagnostics.pca_monitor": ("double_matrix", ["monitored_t2", "monitored_q"]),
    "diagnostics.pca_reference_qc": (
        "double_matrix",
        ["pca_t2_values", "pca_q_values"],
    ),
    "diagnostics.permanova": ("scalar", ["pseudo_f", "p_value"]),
    "diagnostics.model_comparison": ("scalar", ["p_value"]),
    "diagnostics.paired_bootstrap": ("double_matrix", ["interval"]),
    "diagnostics.paired_distances": ("double_matrix", ["distances"]),
    "diagnostics.repetition_spread": ("double_matrix", ["distances"]),
    "diagnostics.permdisp": ("scalar", ["f", "p_value"]),
    "diagnostics.pls_diagnostics": ("double_matrix", ["t2", "q"]),
    "diagnostics.pls_monitoring": ("int_vector", ["any_alarms"]),
    "diagnostics.preflight_factor_association": ("scalar", ["effect", "p_value"]),
    "diagnostics.preflight_noise_proxy": ("double_matrix", ["band_noise"]),
    "diagnostics.preflight_pca": ("double_matrix", ["scores", "loadings"]),
    "diagnostics.preflight_repeatability": ("double_matrix", ["icc"]),
    "diagnostics.preflight_snv": ("double_matrix", ["snv"]),
    "diagnostics.classification_metrics": ("scalar", ["accuracy", "f1_macro"]),
    "diagnostics.regression_metrics": ("scalar", ["rmse", "r2"]),
    "diagnostics.regression_scores": ("scalar", ["rmse", "mae"]),
    "diagnostics.spectral_events_qc": (
        "scalar",
        ["global_spike_count", "global_jump_count"],
    ),
    "diagnostics.spectral_noise_proxy": ("double_matrix", ["noise_sigma_values"]),
    "diagnostics.spectral_population_events_qc": (
        "int_vector",
        ["jump_band_counts", "spike_band_counts"],
    ),
    "diagnostics.spectral_reference_qc": ("double_matrix", ["affine_gain_values"]),
    "diagnostics.variance_components": ("double_matrix", ["icc"]),
    "model_selection.normalize_loss": ("double_matrix", ["loss_ratios"]),
    "model_selection.ranking": ("double_matrix", ["candidates"]),
    "model_selection.relative_gain": ("scalar", ["mean_gain", "pooled_gain"]),
    "models.local.local_ridge": ("double_matrix", ["predictions"]),
    "models.pls.dynamic_pls": ("double_matrix", ["predictions"]),
    "utilities.finite_column_quantiles": ("double_matrix", ["quantiles"]),
    "utilities.hotelling_t2": ("double_matrix", ["t2"]),
    "utilities.moments": ("double_matrix", ["cxx", "cxy"]),
    "utilities.q_residuals": ("double_matrix", ["q"]),
    "utilities.concentration_sampler": ("double_matrix", ["concentrations"]),
    "utilities.ragged_summary": ("double_matrix", ["features"]),
    "utilities.signal_type_detector": ("scalar", ["signal_type", "confidence"]),
    "utilities.sweep": ("double_matrix", ["candidate_scores"]),
    "utilities.target_sampler": ("double_matrix", ["y"]),
    "utilities.transfer_choice": ("double_matrix", ["scores"]),
    "utilities.transfer_metrics": ("scalar", ["cka_similarity", "centroid_distance"]),
}

_INPUTS = {
    "y": ("y", "y holds the corresponding measured responses."),
    "labels": ("&labels", "Use one integer label per row."),
    "groups": ("&groups", "Use one integer group code per row."),
    "feature_groups": ("&feature_groups", "Use one integer group code per feature."),
    "blocks": (
        "&block_sizes",
        "List the column counts of successive blocks in block_sizes.",
    ),
    "axis": ("&wavelengths", "Give wavelengths in nm in column order."),
    "target_domain": ("x_target", "Supply the second matrix as x_target."),
    "fold_ids": (
        "&fold_ids",
        "Assign calibration rows to five folds using integers 0 to 4.",
    ),
}
_X_HINTS = {
    "aom_pop.linear_stack_compress": "x contains the fitted base coefficients. Supply the base intercepts, meta weights and meta intercept.",
    "diagnostics.bh_adjust": "x is a single column of p-values from one family of tests.",
    "diagnostics.holm_adjust": "x is a single column of p-values from one family of tests.",
    "diagnostics.cluster_jaccard_matrix": "Use zero-based cluster labels and groups aligned with x. Give the cluster count for each partition.",
    "diagnostics.adjusted_rand_index": "Use integer labels and groups for the two partitions, aligned with the rows of x.",
    "diagnostics.correlation_test": "x contains one column of measured values.",
    "diagnostics.factor_association_exact": "Use a small set of matched observations whose distinct permutations fit the enumeration budget.",
    "diagnostics.linear_sum_assignment": "x is the rectangular matrix of pairing costs.",
    "diagnostics.model_selection": "x contains validation errors with component counts as rows and folds as columns.",
    "diagnostics.pca_reference_qc": "Use query spectra in x and frozen calibration spectra in x_target.",
    "diagnostics.classification_metrics": "x contains one column of held-out class codes aligned with the observed codes in y.",
    "diagnostics.regression_metrics": "x contains held-out predictions in sample order.",
    "diagnostics.model_comparison": "x holds one row per independent unit and two columns of paired scores.",
    "diagnostics.paired_bootstrap": "x holds the score of each sample for the two models, in two columns. For predictions, choose the metric and give the measured values as y.",
    "diagnostics.paired_distances": "x and y contain matching rows and columns.",
    "diagnostics.repetition_spread": "groups holds a sample identifier for each row.",
    "diagnostics.regression_scores": "x contains one column of held-out predictions in sample order.",
    "model_selection.normalize_loss": "Use one loss column in x and matched positive baseline losses in y.",
    "model_selection.ranking": "x contains scores with comparison blocks as rows and candidates as columns.",
    "model_selection.relative_gain": "The first two columns hold positive baseline and candidate losses. An optional third column holds the sampling variance of each relative gain.",
    "models.multiblock.o2pls": "Use two matched blocks x and y, each with at least four columns for the default fit.",
    "models.specialized.tensor_pls": "Each row of x is a flattened sample of dimensions mode_j by mode_k.",
    "preprocessing.signal_conversion.reflectance_from_references": "x holds raw readings. Supply one white reference per channel.",
    "preprocessing.signal_conversion.splice_correction": "Supply the detector join positions in splices, in the same units as the axis.",
    "preprocessing.signal_conversion.component_mixture": "x holds one concentration for each sample. With several components, give the component of each band in band_components.",
    "utilities.concentration_sampler": "x holds one row for each component with its Dirichlet parameter.",
    "utilities.target_sampler": "x holds the concentrations of two components, one sample for each row.",
    "utilities.ragged_summary": "Pack observations into x. Supply zero-based sample offsets ending at the row count.",
}


def _example(
    module: str, signature: str, lines: list[str], inputs: str
) -> dict[str, str]:
    return {
        "language": "Rust",
        "lexer": "rust",
        "code": "\n".join(lines),
        "inputs": inputs,
        "source": f"{_SRC}{module}.rs",
        "signature": f"n4m::{module}::{signature}",
        "declaration": f"n4m::{module}::{signature}",
    }


def examples(method: dict) -> list[dict[str, str]]:
    """Render a call with the inputs and operation of this method's public role."""
    identifier = method["method_id"]
    if identifier in _DIRECT:
        module, function, args, hint = _DIRECT[identifier]
        lines = [f"use n4m::{module}::{function};"]
        if module != "component_analysis":
            lines.extend(["use n4m::Context;", "", "let ctx = Context::new()?;"])
        if "\n" in args:
            args = f"\n    {args},\n"
        lines.append(f"let result = {function}({args})?;")
        return [_example(module, function, lines, hint)]

    role = method.get("estimator")
    if not role:
        return []
    if identifier in WITHOUT_X:
        group, fields, hint = WITHOUT_X[identifier]
        kernels = group == "kernels"
        lines = [
            "use n4m::Context;",
            "use n4m::roles::{run_procedure, FitInputs, NamedInput};",
            "let ctx = Context::new()?;",
            f'let id = "{identifier}";',
            "let named = [",
            *(
                f'    NamedInput::kernel("{f}", {f.lower()}, &{ids})?,'
                if kernels
                else f'    NamedInput::factor("{f}", &{f})?,'
                for f, ids in fields.items()
            ),
            "];",
            "let inputs = FitInputs::without_x().named(&named);",
            "let result = run_procedure(&ctx, id, None, &inputs)?;",
            'let relationship = result.double_matrix("relationship")?;',
        ]
        return [_example("roles", "run_procedure", lines, hint + " Use MatrixRef views and &str labels.")]
    if identifier in BREEDING:
        fields, hint = BREEDING[identifier]
        procedure = role["kind"] == "procedure"
        signature = "run_procedure" if procedure else "Estimator::new"
        item = "run_procedure" if procedure else "Estimator"
        lines = [
            "use n4m::Context;",
            f"use n4m::roles::{{FitInputs, NamedInput, {item}}};",
            "let ctx = Context::new()?;",
            f'let id = "{identifier}";',
            "let labels = [",
            *(f'    NamedInput::factor("{f}", &{f})?,' for f in fields),
            "];",
        ]
        if procedure:
            lines += [
                "let inputs = FitInputs::new(x).named(&labels);",
                "let result = run_procedure(&ctx, id, None, &inputs)?;",
                {
                    "utilities.genomic.inbred_parents": 'let doses = result.double_matrix("dose")?;',
                    "utilities.genomic.parent_probabilities": 'let doses = result.double_matrix("dose")?;',
                    "utilities.genomic.candidate_rank": 'let ranks = result.int64_vector("rank")?;',
                    "diagnostics.genomic.panel_stability": 'let mean = result.scalar("mean")?;',
                }[identifier],
            ]
        else:
            lines += [
                "let mut model = Estimator::new(&ctx, id, None)?;",
                "let inputs = FitInputs::new(x_train).y(y_train).named(&labels);",
                "model.fit(&ctx, &inputs)?;",
                "let predictions = model.predict(&ctx, x_new)?;",
            ]
        return [_example("roles", signature, lines, hint + " Use MatrixRef views and &str labels.")]
    if role.get("x_required") is False:
        lines = [
            "use n4m::{Context, MatrixRef};",
            "use n4m::roles::{Estimator, FitInputs, NamedInput, Params};",
            "let ctx = Context::new()?;",
            f'let id = "{identifier}";',
            'let groups = [NamedInput::factor("genotype", &genotype)?];',
            'let mut params = Params::new(&ctx, id)?;',
            'params.set_string("random", "~ genotype")?;',
            'let y = MatrixRef::row_major(&yield_train, genotype.len(), 1)?;',
            'let inputs = FitInputs::without_x().named(&groups).y(y);',
            'let mut model = Estimator::new(&ctx, id, Some(&params))?;',
            'model.fit(&ctx, &inputs)?;',
            'let keys = [NamedInput::classify("genotype")?];',
            'let predictions = model.query(&ctx, "predict", &FitInputs::without_x().named(&keys))?;',
        ]
        return [_example("roles", "Estimator::new", lines,
                         "Use a vector of &str genotype labels and an f64 response per plot.")]
    procedure = role["kind"] == "procedure"
    signature = "run_procedure" if procedure else "Estimator::new"
    imports = ["FitInputs", "run_procedure" if procedure else "Estimator"]
    lines = ["let ctx = Context::new()?;", f'let id = "{identifier}";']
    hints = [
        "Represent matrices with n4m::MatrixRef.",
        _X_HINTS.get(identifier, "x contains one sample per row."),
    ]
    required = {
        key for key, value in role.get("inputs", {}).items() if value == "required"
    }
    if identifier == "diagnostics.pls_diagnostics":
        required.add("target_domain")
    if identifier == "preprocessing.orthogonalization.epo":
        # The default regression mode needs the measured external parameter.
        required.add("y")
    slope_bias = identifier == "preprocessing.transfer.slope_bias"
    if slope_bias:
        hints[-1] = "Use one column per model in predictions and new_predictions."
    inputs = "FitInputs::new(predictions)" if slope_bias else "FitInputs::new(x)"
    for key, (argument, hint) in _INPUTS.items():
        if key not in required:
            continue
        if key == "y" and identifier == "models.heads.pls_cox":
            hint = "The two columns of y are time and event indicator."
        if key == "y" and identifier == "preprocessing.orthogonalization.epo":
            argument = "external_parameter"
            hint = "Supply the measured nuisance variable, such as temperature, for each training sample. Passing the property to predict would remove its spectral signal."
        if key == "target_domain" and identifier in {
            "diagnostics.pca_monitor",
            "diagnostics.pls_monitoring",
            "diagnostics.pls_diagnostics",
        }:
            hint = "Use reference samples in x and samples to monitor in x_target."
        if key == "target_domain" and identifier in {
            "models.local.local_ridge",
            "models.pls.dynamic_pls",
        }:
            hint = "Use new samples with the same columns in x_target."
        if (
            key == "target_domain"
            and role["target_domain_alignment"][0]["alignment"] == "paired_rows"
        ):
            hint = "Pair each row of x_target with the same sample in x."
        if identifier not in {
            "diagnostics.adjusted_rand_index",
            "diagnostics.cluster_jaccard_matrix",
            "model_selection.normalize_loss",
            "models.multiblock.o2pls",
            "diagnostics.pca_reference_qc",
        }:
            hints.append(hint)
        setter = "x_target" if key == "target_domain" else key
        inputs += f".{setter}({argument})"
    lines.append(f"let inputs = {inputs};")

    # Small windows and intervals also work on short spectra.
    overrides = {
        "preprocessing.alignment.cow_align": {"interval_size": "5", "max_shift": "2"},
        "selection.bipls": {"n_intervals": "4"},
        "selection.irf": {
            "window_size": "3",
            "initial_intervals": "4",
            "n_iterations": "20",
        },
    }.get(identifier, {})
    settings = {
        p["name"]: p["type"]
        for p in role.get("params", [])
        if "default" not in p or p["name"] in overrides
    }
    if "op_kinds" in settings:
        settings["chain_params"] = "double_array"
        hints.append("The two operators are identity and first-degree detrending.")
    params = "None"
    if settings:
        arguments = {**_ARGUMENTS, **overrides}
        imports.append("Params")
        params = "Some(&params)"
        lines.append("let mut params = Params::new(&ctx, id)?;")
        for key, kind in settings.items():
            lines.append(f'params.set_{kind}("{key}", {arguments[key]})?;')
    roles = role["roles"]
    if procedure:
        lines.append(f"let result = run_procedure(&ctx, id, {params}, &inputs)?;")
        if roles == "[splitter]":
            lines.append("let folds = result.folds()?;")
        elif roles == "[augmenter]":
            lines.append('let augmented = result.double_matrix("X")?;')
        else:
            getter, names = _RESULTS[identifier]
            for name in names:
                lines.append(f'let {name} = result.{getter}("{name}")?;')
    else:
        lines.extend(
            [
                f"let mut model = Estimator::new(&ctx, id, {params})?;",
                "model.fit(&ctx, &inputs)?;",
            ]
        )
        if roles == "[sample_filter]":
            y = "Some(y)" if "y" in required else "None"
            lines.append(f"let keep = model.apply_mask(&ctx, x, {y})?;")
        else:
            if not slope_bias:
                hints.append("Keep the same column order for new samples in x_new.")
            if "regressor" in roles:
                lines.append("let predictions = model.predict(&ctx, x_new)?;")
            if "classifier" in roles:
                lines.append(
                    "let predicted_labels = model.predict_labels(&ctx, x_new)?;"
                )
            if "selector" in roles:
                lines.append("let selected = model.selected_indices()?;")
            if "transformer" in roles or "selector" in roles:
                new_data = "new_predictions" if slope_bias else "x_new"
                lines.append(f"let transformed = model.transform(&ctx, {new_data})?;")
    lines[:0] = [
        "use n4m::Context;",
        "use n4m::roles::{" + ", ".join(sorted(imports)) + "};",
        "",
    ]
    return [_example("roles", signature, lines, " ".join(hints))]
