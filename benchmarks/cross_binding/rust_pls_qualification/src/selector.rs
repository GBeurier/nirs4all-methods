// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::{fs, time::Instant};

use n4m::{
    roles::{Estimator, FitInputs},
    Context,
};
use nirs4all::N4mRolePipeline;
use serde_json::{json, Value};

use crate::{attach_library, mapped_after_run, matrix, matrix_ref, sha};

pub(crate) fn run(
    dataset: &str,
    recipe: &str,
    library: &str,
    revision: &str,
) -> Result<(), String> {
    let attested = attach_library(library, revision)?;
    let source = fs::read(recipe).map_err(|error| error.to_string())?;
    let recipe: Value = serde_json::from_slice(&source).map_err(|error| error.to_string())?;
    let raw = fs::read(dataset).map_err(|error| error.to_string())?;
    let data: Value = serde_json::from_slice(&raw).map_err(|error| error.to_string())?;
    let fit = &data["fit"];
    let eval = &data["evaluate"];
    let sample_ids = eval["sample_ids"]
        .as_array()
        .ok_or("missing evaluation samples")?;
    let rows = fit["sample_ids"]
        .as_array()
        .ok_or("missing calibration samples")?
        .len();
    let folds: Option<Vec<i64>> = fit
        .get("fold_ids")
        .map(|value| serde_json::from_value(value.clone()).map_err(|error| error.to_string()))
        .transpose()?;
    let (x, width) = matrix(&fit["x"], rows)?;
    let (y, targets) = matrix(&fit["y"], rows)?;
    let (query, query_width) = matrix(&eval["x"], sample_ids.len())?;
    if width != query_width || targets != 1 {
        return Err("expected matched training and evaluation spectra and one target".into());
    }
    let inputs = FitInputs::new(matrix_ref(&x, rows, width)?).y(matrix_ref(&y, rows, targets)?);
    let inputs = match &folds {
        Some(ids) => inputs.fold_ids(ids),
        None => inputs,
    };
    let ctx = Context::new().map_err(|error| error.to_string())?;
    let started = Instant::now();
    let fitted = N4mRolePipeline::fit_recipe_with_inputs(&recipe, &inputs, None)?;
    let projection = fitted
        .pipeline()
        .transform(&ctx, matrix_ref(&query, sample_ids.len(), width)?, None)
        .map_err(|error| error.to_string())?;
    let states = fitted
        .pipeline()
        .export_states(&ctx, false)
        .map_err(|error| error.to_string())?;
    let selector =
        Estimator::from_n4me(&ctx, states.first().ok_or("missing fitted selector state")?)
            .map_err(|error| error.to_string())?;
    let selected = selector
        .selected_indices()
        .map_err(|error| error.to_string())?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    mapped_after_run(&attested)?;
    println!(
        "{}",
        json!({
            "sample_ids": sample_ids, "shape": [projection.rows, projection.cols],
            "values": projection.data, "elapsed_ms": elapsed_ms,
            "selection_order": selected, "library_sha256": attested.sha,
            "recipe_sha256": sha(&source), "dataset_sha256": sha(&raw),
        })
    );
    Ok(())
}
