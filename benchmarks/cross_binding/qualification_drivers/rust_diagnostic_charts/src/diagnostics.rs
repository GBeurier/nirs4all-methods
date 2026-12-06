// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Project the results of the public Methods Rust APIs to the diagnostic recipe fields.

use std::collections::BTreeMap;

use dag_ml_core::{ProcedureF64, ProcedureI64, ProcedureOutput, SampleId};
use n4m::roles::{run_procedure, Estimator, FitInputs, Params as MethodParams};
use n4m::{component_analysis, explain, preflight, Context, Matrix, MatrixRef, Model};
use nirs4all::{ProcedureChartError, ProcedureChartHandler};
use serde::de::DeserializeOwned;
use serde_json::Value;

type Outputs = Result<Vec<ProcedureOutput>, ProcedureChartError>;
type Params = BTreeMap<String, Value>;

pub fn handlers() -> BTreeMap<String, ProcedureChartHandler> {
    BTreeMap::from([
        (
            "n4m:diagnostics.preflight_qualification".into(),
            run_preflight as ProcedureChartHandler,
        ),
        (
            "n4m:diagnostics.explain.tree_shap".into(),
            run_tree as ProcedureChartHandler,
        ),
        (
            "n4m:diagnostics.explain.linear_shap".into(),
            run_linear as ProcedureChartHandler,
        ),
        (
            "n4m:diagnostics.explain.model_agnostic".into(),
            run_model_shap as ProcedureChartHandler,
        ),
        (
            "n4m:qualification.pls_cox_linear_risk".into(),
            run_cox as ProcedureChartHandler,
        ),
        (
            "n4m:qualification.on_pls_observation".into(),
            run_multiblock as ProcedureChartHandler,
        ),
        (
            "n4m:qualification.so_pls_observation".into(),
            run_multiblock as ProcedureChartHandler,
        ),
        (
            "n4m:qualification.affine_stack_predict".into(),
            run_affine as ProcedureChartHandler,
        ),
        (
            "n4m:model_selection.fanova".into(),
            run_fanova as ProcedureChartHandler,
        ),
        (
            "n4m:model_selection.mixed_effects".into(),
            run_mixed_effects as ProcedureChartHandler,
        ),
    ])
}

fn owner(error: n4m::Error) -> ProcedureChartError {
    ProcedureChartError::Owner(error.to_string())
}

fn get<T: DeserializeOwned>(params: &Params, name: &str) -> Result<T, ProcedureChartError> {
    serde_json::from_value(params.get(name).cloned().unwrap_or(Value::Null))
        .map_err(|error| ProcedureChartError::Input(format!("Invalid `{name}`: {error}")))
}

fn categorical(params: &Params) -> Result<bool, ProcedureChartError> {
    match params.get("categorical") {
        Some(Value::Bool(value)) => Ok(*value),
        Some(Value::Number(value)) if value.as_u64() == Some(0) => Ok(false),
        Some(Value::Number(value)) if value.as_u64() == Some(1) => Ok(true),
        _ => Err(ProcedureChartError::Input(
            "Expected a Boolean or binary categorical flag".into(),
        )),
    }
}

fn matrix(
    name: &str,
    data: impl IntoIterator<Item = f64>,
    rows: usize,
    cols: usize,
) -> ProcedureOutput {
    let mut values = data.into_iter().map(ProcedureF64);
    ProcedureOutput::DoubleMatrix {
        name: name.into(),
        rows: rows as u64,
        cols: cols as u64,
        values: (0..rows)
            .map(|_| values.by_ref().take(cols).collect())
            .collect(),
    }
}

fn mat(name: &str, value: Matrix) -> ProcedureOutput {
    matrix(name, value.data, value.rows, value.cols)
}

fn vec(name: &str, data: impl AsRef<[f64]>) -> ProcedureOutput {
    let values = data.as_ref();
    matrix(name, values.iter().copied(), 1, values.len())
}

fn ints(name: &str, values: impl IntoIterator<Item = impl Into<i64>>) -> ProcedureOutput {
    ProcedureOutput::Int64Vector {
        name: name.into(),
        values: values.into_iter().map(|n| ProcedureI64(n.into())).collect(),
    }
}

fn scalar(name: &str, value: f64) -> ProcedureOutput {
    ProcedureOutput::Scalar {
        name: name.into(),
        value: ProcedureF64(value),
    }
}

fn run_fanova(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    let target: Vec<f64> = get(p, "fit_y")?;
    let types: Vec<u32> = get(p, "types")?;
    let domain: Vec<f64> = get(p, "domain")?;
    let validation_x: Vec<f64> = get(p, "validation_x")?;
    let validation_y: Vec<f64> = get(p, "validation_y")?;
    let mut options = component_analysis::FanovaOptions::new().map_err(owner)?;
    options.num_trees = get(p, "num_trees")?;
    options.min_samples_leaf = get(p, "min_samples_leaf")?;
    options.max_depth = get(p, "max_depth")?;
    options.seed = get(p, "seed")?;
    let result = component_analysis::fanova(
        MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?,
        MatrixRef::row_major(&target, ids.len(), 1).map_err(owner)?,
        &types,
        MatrixRef::row_major(&domain, cols, 2).map_err(owner)?,
        Some((
            MatrixRef::row_major(&validation_x, validation_y.len(), cols).map_err(owner)?,
            MatrixRef::row_major(&validation_y, validation_y.len(), 1).map_err(owner)?,
        )),
        &options,
    )
    .map_err(owner)?;
    let d = result.diagnostics;
    if d.fit_state != 0 {
        return Err(ProcedureChartError::Owner(format!(
            "fANOVA fit state {}",
            d.fit_state
        )));
    }
    let main: Vec<_> = result.main_effects.iter().map(|effect| effect[0]).collect();
    let mut pairs = Vec::new();
    for (i, row) in result.pair_effects.chunks_exact(cols).enumerate() {
        pairs.extend(row[i + 1..].iter().map(|effect| effect[0]));
    }
    Ok(vec![
        vec("main_fractions", main),
        vec("pair_fractions", pairs),
        ints("informative_trees", [d.informative_trees]),
        scalar("total_variance", d.mean_tree_variance),
        scalar("remaining_fraction", d.remainder_fraction),
        scalar("validation_rmse", d.validation_rmse),
    ])
}

fn run_mixed_effects(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    let target: Vec<f64> = get(p, "fit_y")?;
    let groups: Vec<i64> = get(p, "group_matrix")?;
    let mut options = component_analysis::MixedEffectsOptions::new().map_err(owner)?;
    options.set_reml(get::<u8>(p, "reml")? == 1);
    options.max_evaluations = get(p, "max_evaluations")?;
    options.tolerance = get(p, "tolerance")?;
    let result = component_analysis::mixed_effects(
        MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?,
        MatrixRef::row_major(&target, ids.len(), 1).map_err(owner)?,
        &groups,
        get(p, "group_cols")?,
        &options,
    )
    .map_err(owner)?;
    if result.diagnostics.fit_state > 1 {
        return Err(ProcedureChartError::Owner(format!(
            "Mixed-effects fit state {}",
            result.diagnostics.fit_state
        )));
    }
    Ok(vec![
        vec("beta", result.beta),
        vec("variances", result.variances),
        mat("covariance", result.covariance),
        vec("standard_errors", result.standard_errors),
        scalar("log_likelihood", result.diagnostics.log_likelihood),
    ])
}

fn run_preflight(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    let ctx = Context::new().map_err(owner)?;
    let x = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let entry: String = get(p, "entry")?;
    Ok(match entry.as_str() {
        "pca_resolved" => {
            let r = preflight::pca(&ctx, x, get(p, "components")?).map_err(owner)?;
            vec![
                mat("scores", r.scores),
                mat("loadings", r.loadings),
                vec("eigenvalues", r.eigenvalues),
                vec("moments", r.full_moments),
                scalar("resolution", r.resolution),
                ints("unresolved", r.unresolved.into_iter().map(u8::from)),
            ]
        }
        "repeatability" => {
            let mask: Vec<u8> = get(p, "valid")?;
            let groups: Vec<i64> = get(p, "groups")?;
            let r = preflight::repeatability(&ctx, x, &groups, Some(&mask)).map_err(owner)?;
            vec![
                vec("sd", r.pooled_sd),
                vec("icc", r.icc),
                ints("counts", r.n_complete_groups),
                ints("band_status", r.band_status),
            ]
        }
        "summary" => {
            let mask: Vec<u8> = get(p, "valid")?;
            vec![vec(
                "summary",
                preflight::summary(&ctx, values, Some(&mask)).map_err(owner)?,
            )]
        }
        "neighbors_and_contrast" => {
            let groups: Vec<i64> = get(p, "groups")?;
            let targets: Vec<f64> = get(p, "targets")?;
            let k = get(p, "neighbors")?;
            let r = preflight::nearest_neighbors(&ctx, x, x, k, Some((&groups, &groups)))
                .map_err(owner)?;
            let c = preflight::local_contrast(
                &ctx,
                &targets,
                &r.indices,
                k,
                Some(&groups),
                categorical(p)?,
            )
            .map_err(owner)?;
            vec![
                ints("indices", r.indices),
                mat("distances", r.distances),
                vec(
                    "contrast",
                    [
                        c.contrast,
                        c.fraction_rows_with_neighbors,
                        c.observed_same_class_fraction,
                        c.expected_same_class_fraction,
                    ],
                ),
            ]
        }
        "noise_proxy" => {
            let mask: Vec<u8> = get(p, "valid")?;
            let r =
                preflight::noise_proxy(&ctx, x, get(p, "width")?, get(p, "degree")?, Some(&mask))
                    .map_err(owner)?;
            vec![
                vec("noise", r.band_noise),
                ints("counts", r.band_counts),
                vec("pooled", [r.pooled, r.gain]),
            ]
        }
        "grouped_snv" => {
            let groups: Vec<i64> = get(p, "groups")?;
            let r = preflight::snv(&ctx, x, Some((&groups, get(p, "n_groups")?))).map_err(owner)?;
            vec![mat("normalized", r.matrix), vec("rounding", r.error_bounds)]
        }
        "tolerance_pairs" => {
            let data: Vec<f64> = get(p, "reference")?;
            let q: Vec<i64> = get(p, "q_groups")?;
            let r: Vec<i64> = get(p, "r_groups")?;
            let reference =
                MatrixRef::row_major(&data, r.len(), get(p, "reference_cols")?).map_err(owner)?;
            let pair = preflight::PairComparison::Across {
                reference,
                groups: Some((&q, &r)),
            };
            let capacity = ids
                .len()
                .checked_mul(r.len())
                .ok_or_else(|| ProcedureChartError::Input("Pair capacity overflow".into()))?;
            let r = preflight::tolerance_pairs(&ctx, x, pair, get(p, "tolerance")?, capacity)
                .map_err(owner)?;
            vec![
                ints("indices", r.pairs.into_iter().flatten()),
                vec("distances", r.distances),
                ints("counts", [r.total_pairs, r.candidate_pairs]),
                ints("query_flags", r.query_flags),
                ints("reference_flags", r.reference_flags),
            ]
        }
        "factor_association" => {
            let groups: Vec<i64> = get(p, "groups")?;
            let r = preflight::factor_association(
                &ctx,
                &groups,
                values,
                categorical(p)?,
                get(p, "permutations")?,
                get(p, "seed")?,
            )
            .map_err(owner)?;
            vec![
                vec(
                    "statistics",
                    [
                        r.effect_size,
                        r.statistic,
                        r.df1,
                        r.df2,
                        r.n_levels,
                        r.n_target_values,
                        r.log10_distinct_permutations,
                        r.p_value,
                    ],
                ),
                ints("counts", [r.n_at_least_observed, r.n_permutations_executed]),
            ]
        }
        _ => {
            return Err(ProcedureChartError::Input(format!(
                "Unknown Preflight operation `{entry}`"
            )))
        }
    })
}

fn run_tree(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    if get::<String>(p, "entry")? != "tree_shap" {
        return Err(ProcedureChartError::Input(
            "Expected the Tree SHAP operation".into(),
        ));
    }
    let ctx = Context::new().map_err(owner)?;
    let x = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let ensemble = explain::TreeEnsemble {
        tree_offsets: &get::<Vec<i64>>(p, "offsets")?,
        feature: &get::<Vec<i64>>(p, "feature")?,
        left: &get::<Vec<i64>>(p, "left")?,
        right: &get::<Vec<i64>>(p, "right")?,
        threshold: &get::<Vec<f64>>(p, "threshold")?,
        cover: &get::<Vec<f64>>(p, "cover")?,
        value: &get::<Vec<f64>>(p, "value")?,
        default_left: None,
        n_outputs: 1,
        decision: explain::TreeDecision::LessOrEqual,
        base_offset: Some(&[get(p, "base")?]),
        tree_scale: get(p, "scale")?,
    };
    let r = explain::tree_shap(&ctx, x, ensemble, None).map_err(owner)?;
    Ok(vec![
        matrix("attributions", r.attributions, ids.len(), cols),
        vec("expected", r.expected.data),
        vec("predictions", r.predictions.data),
    ])
}

fn run_linear(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    if get::<String>(p, "entry")? != "diagnostics.explain.linear_shap" {
        return Err(ProcedureChartError::Input(
            "Expected the Linear SHAP operation".into(),
        ));
    }
    let ctx = Context::new().map_err(owner)?;
    let x = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let coefficient_cols: usize = get(p, "coefficient_cols")?;
    let target: Vec<f64> = get(p, "target")?;
    let coefficients = MatrixRef::row_major(&target, cols, coefficient_cols).map_err(owner)?;
    let domain: Vec<f64> = get(p, "target_domain")?;
    if cols == 0 || domain.is_empty() || domain.len() % cols != 0 {
        return Err(ProcedureChartError::Input(
            "Expected nonempty SHAP background rows".into(),
        ));
    }
    let mut reference = vec![0.0; cols];
    for row in domain.chunks_exact(cols) {
        for (total, sample) in reference.iter_mut().zip(row) {
            *total += sample;
        }
    }
    let rows = domain.len() / cols;
    for total in &mut reference {
        *total /= rows as f64;
    }
    let codes: Vec<i64> = get(p, "feature_group")?;
    let groups: usize = get(p, "n_groups")?;
    let grouping = (!codes.is_empty()).then_some((codes.as_slice(), groups));
    let intercept: Vec<f64> = get(p, "intercept")?;
    let r = explain::linear_shap(
        &ctx,
        x,
        coefficients,
        &reference,
        Some(&intercept),
        grouping,
    )
    .map_err(owner)?;
    Ok(vec![
        matrix(
            "attributions",
            r.attributions,
            ids.len(),
            groups * coefficient_cols,
        ),
        mat("expected", r.expected),
        mat("predictions", r.predictions),
    ])
}

fn run_model_shap(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    let ctx = Context::new().map_err(owner)?;
    let x = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let background: Vec<f64> = get(p, "background")?;
    let background =
        MatrixRef::row_major(&background, background.len() / cols, cols).map_err(owner)?;
    let model: String = get(p, "model")?;
    let ridge = match model.as_str() {
        "three-feature" | "nonlinear" => None,
        "ridge" => {
            const RIDGE: &str = "models.regularized.ridge";
            let train: Vec<f64> = get(p, "train_x")?;
            let response: Vec<f64> = get(p, "train_y")?;
            let train = MatrixRef::row_major(&train, response.len(), cols).map_err(owner)?;
            let target = MatrixRef::row_major(&response, response.len(), 1).map_err(owner)?;
            let mut params = MethodParams::new(&ctx, RIDGE).map_err(owner)?;
            params
                .set_double("alpha", get(p, "ridge_alpha")?)
                .map_err(owner)?;
            for key in ["center_x", "center_y", "scale_x"] {
                params
                    .set_bool(key, get(p, &format!("ridge_{key}"))?)
                    .map_err(owner)?;
            }
            let mut fitted = Estimator::new(&ctx, RIDGE, Some(&params)).map_err(owner)?;
            fitted
                .fit(&ctx, &FitInputs::new(train).y(target))
                .map_err(owner)?;
            Some(fitted)
        }
        name => {
            return Err(ProcedureChartError::Input(format!(
                "Unknown SHAP predictor `{name}`"
            )))
        }
    };
    let method = match get::<String>(p, "method")?.as_str() {
        "exact_shap" => explain::ShapMethod::Exact,
        "permutation_shap" => explain::ShapMethod::Permutation,
        "kernel_shap" => explain::ShapMethod::Kernel,
        name => {
            return Err(ProcedureChartError::Input(format!(
                "Unknown SHAP method `{name}`"
            )))
        }
    };
    let mut options = explain::ShapOptions {
        method,
        ..Default::default()
    };
    if p.contains_key("n_permutations") {
        options.n_permutations = get(p, "n_permutations")?;
    }
    if p.contains_key("seed") {
        options.seed = get(p, "seed")?;
    }
    let result = explain::model_agnostic_shap(&ctx, x, background, None, options, |batch| {
        if let Some(fitted) = &ridge {
            return fitted.predict(&ctx, batch.as_ref());
        }
        let data = batch
            .data
            .chunks_exact(cols)
            .map(|row| {
                let interaction = row[0] * row[1];
                if model == "three-feature" {
                    interaction + 2.0 * row[2]
                } else {
                    interaction + row[2].sin() * row[3] + row[4] * row[4]
                }
            })
            .collect();
        Ok(Matrix {
            data,
            rows: batch.rows,
            cols: 1,
        })
    })
    .map_err(owner)?;
    let mut outputs = vec![
        matrix(
            "attributions",
            result.attributions,
            ids.len(),
            result.n_groups,
        ),
        vec("expected", result.expected.data),
        vec("predictions", result.predictions.data),
    ];
    if model == "nonlinear" && method == explain::ShapMethod::Permutation {
        let std_error = result.std_error.ok_or_else(|| {
            ProcedureChartError::Owner("Permutation SHAP omitted its standard errors".into())
        })?;
        outputs.push(matrix(
            "attribution_standard_error",
            std_error,
            ids.len(),
            cols,
        ));
    }
    Ok(outputs)
}

fn run_cox(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    const METHOD: &str = "models.heads.pls_cox";
    let ctx = Context::new().map_err(owner)?;
    let fit_x: Vec<f64> = get(p, "fit_x")?;
    let fit_y: Vec<f64> = get(p, "fit_y")?;
    let rows = fit_x.len() / cols;
    let train = MatrixRef::row_major(&fit_x, rows, cols).map_err(owner)?;
    let target = MatrixRef::row_major(&fit_y, rows, 2).map_err(owner)?;
    let query = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let mut params = MethodParams::new(&ctx, METHOD).map_err(owner)?;
    for key in ["n_components", "max_iter"] {
        if p.contains_key(key) {
            params.set_int(key, get(p, key)?).map_err(owner)?;
        }
    }
    if p.contains_key("tol") {
        params.set_double("tol", get(p, "tol")?).map_err(owner)?;
    }
    let mut model = Estimator::new(&ctx, METHOD, Some(&params)).map_err(owner)?;
    model
        .fit(&ctx, &FitInputs::new(train).y(target))
        .map_err(owner)?;
    Ok(vec![vec(
        "linear_risk",
        model.predict(&ctx, query).map_err(owner)?.data,
    )])
}

fn run_multiblock(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    let method: String = get(p, "entry")?;
    let operation: String = get(p, "operation")?;
    let blocks: Vec<i64> = get(p, "blocks")?;
    let ctx = Context::new().map_err(owner)?;
    let query = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let mut params = MethodParams::new(&ctx, &method).map_err(owner)?;
    if method == "models.multiblock.on_pls" {
        params
            .set_int("n_joint", get(p, "n_joint")?)
            .map_err(owner)?;
        params
            .set_int_array(
                "n_unique_per_block",
                &get::<Vec<i64>>(p, "n_unique_per_block")?,
            )
            .map_err(owner)?;
    } else {
        params
            .set_int_array(
                "n_components_per_block",
                &get::<Vec<i64>>(p, "n_components_per_block")?,
            )
            .map_err(owner)?;
    }
    let training: Vec<f64>;
    let x = if operation == "heldout_predict" {
        training = get(p, "fit_x")?;
        MatrixRef::row_major(&training, training.len() / cols, cols).map_err(owner)?
    } else {
        query
    };
    let target: Vec<f64>;
    let mut inputs = FitInputs::new(x).blocks(&blocks);
    if p.contains_key("fit_y") {
        target = get(p, "fit_y")?;
        inputs = inputs
            .y(MatrixRef::row_major(&target, x.rows(), get(p, "target_cols")?).map_err(owner)?);
    }
    let mut model = Estimator::new(&ctx, &method, Some(&params)).map_err(owner)?;
    model.fit(&ctx, &inputs).map_err(owner)?;
    if operation == "heldout_predict" {
        return Ok(vec![mat(
            "heldout_response_values",
            model.predict(&ctx, query).map_err(owner)?,
        )]);
    }
    let (name, field) = match operation.as_str() {
        "block_reconstruction_0" => ("block_reconstruction", "block_reconstruction_0"),
        "calibration_fitted" => ("calibration_fitted_values", "predictions"),
        _ => {
            return Err(ProcedureChartError::Input(format!(
                "Unknown multiblock observation {operation}"
            )))
        }
    };
    let result = model.fit_result().map_err(owner)?.ok_or_else(|| {
        ProcedureChartError::Owner("The fitted model omitted its calibration result".into())
    })?;
    Ok(vec![mat(name, result.double_matrix(field).map_err(owner)?)])
}

fn run_affine(p: &Params, values: &[f64], cols: usize, ids: &[SampleId]) -> Outputs {
    const METHOD: &str = "aom_pop.linear_stack_compress";
    let ctx = Context::new().map_err(owner)?;
    let query = MatrixRef::row_major(values, ids.len(), cols).map_err(owner)?;
    let base: Vec<Vec<f64>> = get(p, "base_coefficients")?;
    let width = base.first().map_or(0, Vec::len);
    if base.iter().any(|row| row.len() != width) {
        return Err(ProcedureChartError::Input(
            "Ragged base coefficients".into(),
        ));
    }
    let flat: Vec<_> = base.iter().flatten().copied().collect();
    let coefficients = MatrixRef::row_major(&flat, base.len(), width).map_err(owner)?;
    let weights: Vec<f64> = get::<Vec<Vec<f64>>>(p, "meta_weights")?
        .into_iter()
        .flatten()
        .collect();
    let mut params = MethodParams::new(&ctx, METHOD).map_err(owner)?;
    params
        .set_double_array("base_intercepts", &get::<Vec<f64>>(p, "base_intercepts")?)
        .map_err(owner)?;
    params
        .set_double_array("meta_weights", &weights)
        .map_err(owner)?;
    params
        .set_double_array("meta_intercept", &get::<Vec<f64>>(p, "meta_intercept")?)
        .map_err(owner)?;
    let result =
        run_procedure(&ctx, METHOD, Some(&params), &FitInputs::new(coefficients)).map_err(owner)?;
    let coefficients = result.double_matrix("coefficients").map_err(owner)?;
    let intercept = result.double_matrix("intercept").map_err(owner)?;
    let model = Model::import_linear_predictor(
        &ctx,
        get(p, "source_training_samples")?,
        coefficients.rows,
        coefficients.cols,
        &coefficients.data,
        &intercept.data,
    )
    .map_err(owner)?;
    let predicted = model.predict(&ctx, query).map_err(owner)?;
    Ok(vec![
        mat("prediction", predicted),
        mat("coefficients", coefficients),
        mat("intercept", intercept),
    ])
}
