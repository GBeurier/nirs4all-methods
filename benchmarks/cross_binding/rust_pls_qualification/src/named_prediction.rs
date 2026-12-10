// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::{fs, time::Instant};

use n4m::{roles::FitInputs, MatrixRef};
use nirs4all::{N4mRolePipeline, RolePredictions, METHODS_RUNTIME_LINKAGE};
use serde_json::{json, Value};

use crate::{attach_library, mapped_after_run, matrix_ref, sha};

struct Operand {
    values: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Operand {
    fn read(value: &Value) -> Result<Self, String> {
        let rows = value["rows"].as_u64().ok_or("missing rows")? as usize;
        let cols = value["cols"].as_u64().ok_or("missing columns")? as usize;
        let bytes = fs::read(value["path"].as_str().ok_or("missing operand path")?)
            .map_err(|error| error.to_string())?;
        if rows.checked_mul(cols).and_then(|len| len.checked_mul(8)) != Some(bytes.len())
            || sha(&bytes) != value["sha256"]
        {
            return Err("named fit operand differs from the fixture".into());
        }
        let values = bytes
            .chunks_exact(8)
            .map(|part| f64::from_le_bytes(part.try_into().expect("binary64 width")))
            .collect();
        Ok(Self { values, rows, cols })
    }

    fn view(&self) -> Result<MatrixRef<'_>, String> {
        matrix_ref(&self.values, self.rows, self.cols)
    }
}

fn predict(job: &Value) -> Result<Value, String> {
    let x = Operand::read(&job["x"])?;
    let y = Operand::read(&job["y"])?;
    let query = Operand::read(&job["query"])?;
    let named = &job["named"];
    let weights = named.get("sample_weight").map(Operand::read).transpose()?;
    let target = named.get("X_target").map(Operand::read).transpose()?;
    let mut inputs = FitInputs::new(x.view()?).y(y.view()?);
    if let Some(weights) = &weights {
        inputs = inputs.sample_weight(&weights.values);
    }
    if let Some(target) = &target {
        inputs = inputs.x_target(target.view()?);
    }
    let recipe = fs::read(job["recipe"].as_str().ok_or("missing recipe path")?)
        .map_err(|error| error.to_string())?;
    let parsed = serde_json::from_slice(&recipe).map_err(|error| error.to_string())?;
    let started = Instant::now();
    let pipeline = N4mRolePipeline::fit_recipe_with_inputs(&parsed, &inputs, None)?;
    let prediction = pipeline.predict(&query.values, query.rows, None)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let RolePredictions::Values { data, rows, cols } = prediction else {
        return Err("expected regression values".into());
    };
    if rows != query.rows || cols != y.cols || data.iter().any(|value| !value.is_finite()) {
        return Err("unexpected regression prediction shape or kind".into());
    }
    Ok(json!({
        "id": job["id"], "status": "ok", "fit_ids": job["fit_ids"], "query_ids": job["query_ids"],
        "values": data.chunks_exact(cols).collect::<Vec<_>>(), "elapsed_ms": elapsed_ms,
        "recipe_sha256": sha(&recipe),
    }))
}

pub(crate) fn run(request: &str, library: &str, revision: &str) -> Result<(), String> {
    let library = attach_library(library, revision)?;
    let bytes = fs::read(request).map_err(|error| error.to_string())?;
    let jobs: Vec<Value> = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let rows = jobs
        .iter()
        .map(|job| match predict(job) {
            Ok(row) => row,
            Err(error) => json!({"id": job["id"], "status": "error", "reason": error}),
        })
        .collect::<Vec<_>>();
    mapped_after_run(&library)?;
    println!(
        "{}",
        json!({"rows": rows, "library_sha256": library.sha, "linkage": METHODS_RUNTIME_LINKAGE.to_string()}),
    );
    Ok(())
}
