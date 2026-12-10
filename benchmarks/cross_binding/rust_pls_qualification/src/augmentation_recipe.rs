// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Execute a training augmentation step through the public typed Core recipe.

use super::{attach_library, mapped_after_run, named_axis::archived_spectra, sha};
use nirs4all::{N4mRolePipeline, RoleTarget};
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
    let fitted = N4mRolePipeline::fit_spectra(
        &recipe,
        &spectra,
        &RoleTarget::Values { data: y, cols: 1 },
        None,
    )?;
    let generated = fitted
        .sample_augmentation()
        .ok_or("the SDK returned no augmented training rows")?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let RoleTarget::Values { data: y, cols: 1 } = &generated.target else {
        return Err("expected one target per generated row".into());
    };
    let values: Vec<_> = generated.values.chunks_exact(spectra.cols()).collect();
    let parents: Vec<_> = generated
        .generated
        .iter()
        .map(|row| row.parent_ids())
        .collect();
    let weights: Vec<_> = generated
        .generated
        .iter()
        .map(|row| row.mixture.as_ref().map(|partner| partner.primary_weight))
        .collect();
    let samples: Vec<_> = generated
        .generated
        .iter()
        .map(|row| &row.sample_id)
        .collect();
    let origins: Vec<_> = generated
        .generated
        .iter()
        .map(|row| row.origin_id.as_str())
        .collect();
    if origins != spectra.sample_ids || values.len() != origins.len() {
        return Err("the SDK changed the origins of the generated training rows".into());
    }
    mapped_after_run(&attested)?;
    println!(
        "{}",
        json!({"elapsed_ms": elapsed_ms, "values": values, "y": y,
                          "axis": spectra.axis, "axis_unit": spectra.axis_unit,
                          "lineage": {"originIds": origins, "sampleIds": samples,
                                      "parentIds": parents, "primaryWeights": weights}, "recipe_sha256": sha(&bytes),
                          "dataset_sha256": sha(&case), "library_sha256": attested.sha})
    );
    Ok(())
}
