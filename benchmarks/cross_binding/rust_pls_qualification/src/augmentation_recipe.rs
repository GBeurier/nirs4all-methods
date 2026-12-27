// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Execute a training augmentation step through the Core `run_pipeline` entry point.

use super::{attach_library, mapped_after_run, named_axis::archived_spectra, sha};
use nirs4all::{dataset_read::read_dataset, pipeline_workflow::run_pipeline};
use serde_json::{json, Value};

pub fn run(dataset: &str, recipe_path: &str, library: &str, revision: &str) -> Result<(), String> {
    let attested = attach_library(library, revision)?;
    let bytes = std::fs::read(recipe_path).map_err(|error| error.to_string())?;
    let recipe: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let case = std::fs::read(dataset).map_err(|error| error.to_string())?;
    let data: Value = serde_json::from_slice(&case).map_err(|error| error.to_string())?;
    let spectra = archived_spectra(&data["fit"])?;
    let y: Vec<f64> =
        serde_json::from_value(data["fit"]["y"].clone()).map_err(|error| error.to_string())?;
    if y.len() != spectra.rows() {
        return Err("expected one target per training row".into());
    }
    let started = std::time::Instant::now();
    let x: Vec<_> = spectra.values.chunks_exact(spectra.cols()).collect();
    let axis: Vec<_> = spectra.axis.iter().map(f64::to_string).collect();
    let (mut record, _) = read_dataset(json!({
        "rows": {"name": "dataset", "sample_ids": spectra.sample_ids, "targets": [y],
                 "sources": [{"name": "spectra", "headers": axis, "unit": spectra.axis_unit}]},
        "matrices": [x],
    }))?;
    record["pipeline"] = recipe;
    let answer = run_pipeline(
        &record,
        "spectra",
        library.as_ref(),
        "run:qualify-augmentation",
    )
    .map_err(String::from)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    // The block of a recipe without a model: the original rows, then one generated row for each of them.
    let block = answer["blocks"]
        .as_array()
        .and_then(|blocks| blocks.last())
        .ok_or("the SDK returned no augmented training rows")?;
    let rows = spectra.rows();
    let made = |name: &str| match block[name].as_array() {
        Some(all) if all.len() == 2 * rows => Ok(all[rows..].to_vec()),
        _ => Err(format!("expected one generated row per row in `{name}`")),
    };
    let values = made("values")?;
    let origins = &block["parents"];
    if *origins != json!(spectra.sample_ids) {
        return Err("the SDK changed the origins of the generated training rows".into());
    }
    let y = if block["targets"].is_null() {
        json!(y)
    } else {
        json!(made("targets")?)
    };
    let samples: Vec<_> = spectra
        .sample_ids
        .iter()
        .map(|id| format!("{id}::augmentation:1"))
        .collect();
    let mut lineage = json!({"originIds": origins, "sampleIds": samples});
    if let Some(mixing) = block["mixing"].as_array() {
        let pairs = mixing.iter().zip(&spectra.sample_ids);
        lineage["parentIds"] = pairs.map(|(row, id)| json!([id, row["partner"]])).collect();
        lineage["primaryWeights"] = mixing
            .iter()
            .map(|row| row["primary_weight"].clone())
            .collect();
    }
    mapped_after_run(&attested)?;
    println!(
        "{}",
        json!({"elapsed_ms": elapsed_ms, "values": values, "y": y,
                          "axis": spectra.axis, "axis_unit": spectra.axis_unit,
                          "lineage": lineage, "recipe_sha256": sha(&bytes),
                          "dataset_sha256": sha(&case), "library_sha256": attested.sha})
    );
    Ok(())
}
