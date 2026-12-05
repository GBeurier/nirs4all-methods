// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Row inputs and component scores profile (`--row-inputs CASE_JSON LIBN4M
//! REVISION`): a `[transform, terminal Ridge]` role recipe is fitted on the
//! fit partition of a case through Core's typed spectra API, then the
//! evaluate partition is transformed. EPO receives its measured D as the
//! row input `external_parameter` (Methods ABI 2.28), keyed by sample ID, at
//! fit and at transform. The result is the transformed evaluate `spectra` on
//! the output axis that Methods states, or the `component_scores` of a
//! projection (LVSE / GCU) on the one-based component axis.
//!
//! The case JSON is written by `run_row_input_hosts.py`: `steps`, `output`,
//! `fit` / `evaluate` (`sample_ids`, `x`, `axis`, `axis_unit`; `fit.y` is a
//! bookkeeping target) and `external_parameter` (`null`, or per partition
//! `sample_ids` and `values`).
use std::fs;

use nirs4all::{ComponentScores, N4mRolePipeline, RoleTarget, RowInputs, RowValues, Spectra};
use serde_json::{json, Value};

use crate::{attach_library, mapped_after_run, sha, CORE_REVISION, METHODS_RUNTIME_LINKAGE};

fn strings(value: &Value, label: &str) -> Result<Vec<String>, String> {
    value
        .as_array()
        .ok_or(format!("{label}: expected strings"))?
        .iter()
        .map(|id| {
            id.as_str()
                .map(str::to_owned)
                .ok_or(format!("{label}: expected strings"))
        })
        .collect()
}

fn numbers(value: &Value, label: &str) -> Result<Vec<f64>, String> {
    value
        .as_array()
        .ok_or(format!("{label}: expected numbers"))?
        .iter()
        .map(|v| v.as_f64().ok_or(format!("{label}: expected numbers")))
        .collect()
}

fn rows(value: &Value, label: &str) -> Result<(Vec<f64>, usize, usize), String> {
    let rows = value.as_array().ok_or(format!("{label}: expected rows"))?;
    let width = rows
        .first()
        .and_then(Value::as_array)
        .map(Vec::len)
        .ok_or(format!("{label}: expected at least one row"))?;
    let mut data = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let row = numbers(row, label)?;
        if row.len() != width {
            return Err(format!("{label}: ragged rows"));
        }
        data.extend(row);
    }
    Ok((data, rows.len(), width))
}

fn spectra(part: &Value, label: &str) -> Result<Spectra, String> {
    let (values, n, _) = rows(&part["x"], label)?;
    let sample_ids = strings(&part["sample_ids"], label)?;
    if n != sample_ids.len() {
        return Err(format!("{label}: x and sample_ids differ in rows"));
    }
    Ok(Spectra {
        sample_ids,
        values,
        axis: numbers(&part["axis"], label)?,
        axis_unit: part["axis_unit"].as_str().ok_or("axis_unit")?.to_owned(),
    })
}

fn row_inputs(case: &Value, part: &str) -> Result<RowInputs, String> {
    let d = &case["external_parameter"];
    if d.is_null() {
        return Ok(RowInputs::default());
    }
    Ok(RowInputs {
        external_parameter: Some(RowValues {
            sample_ids: strings(&d[part]["sample_ids"], "external_parameter")?,
            values: numbers(&d[part]["values"], "external_parameter")?,
        }),
    })
}

fn split(values: &[f64], cols: usize) -> Vec<Vec<f64>> {
    values.chunks(cols).map(<[f64]>::to_vec).collect()
}

pub(crate) fn run(case_path: &str, library_path: &str, revision: &str) -> Result<(), String> {
    let library = attach_library(library_path, revision)?;
    let raw = fs::read(case_path).map_err(|e| e.to_string())?;
    let case: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let fit = spectra(&case["fit"], "fit")?;
    let (y, y_rows, targets) = rows(&case["fit"]["y"], "fit.y")?;
    if y_rows != fit.rows() {
        return Err("fit.y and fit.x differ in rows".into());
    }
    let recipe = json!({ "pipeline": case["steps"].clone() });
    let target = RoleTarget::Values {
        data: y,
        cols: targets,
    };
    let fitted = N4mRolePipeline::fit_spectra_with_rows(
        &recipe,
        &fit,
        &target,
        None,
        &row_inputs(&case, "fit")?,
    )?;
    let evaluate = spectra(&case["evaluate"], "evaluate")?;
    let rows_in = row_inputs(&case, "evaluate")?;
    let (output, api) = if case["output"] == "component_scores" {
        let scores = fitted.component_scores(&evaluate, None, &rows_in)?;
        (
            json!({
                "name": ComponentScores::NAME, "sample_ids": scores.sample_ids,
                "values": split(&scores.values, scores.components.len()),
                "axis": scores.components, "axis_unit": ComponentScores::AXIS_UNIT,
                "axis_provenance": ComponentScores::AXIS_PROVENANCE,
            }),
            "nirs4all::N4mRolePipeline::fit_spectra_with_rows/component_scores",
        )
    } else {
        let out = fitted
            .transform_spectra_with_rows(&evaluate, None, &rows_in)?
            .spectra;
        (
            json!({
                "name": "spectra", "sample_ids": out.sample_ids,
                "values": split(&out.values, out.axis.len()),
                "axis": out.axis, "axis_unit": out.axis_unit,
            }),
            "nirs4all::N4mRolePipeline::fit_spectra_with_rows/transform_spectra_with_rows",
        )
    };
    let after_run = mapped_after_run(&library)?;
    println!(
        "{}",
        json!({
            "output": output,
            "case_sha256": sha(&raw),
            "api": api,
            "runtime": {
                "core_version": env!("N4A_CORE_VERSION"), "core_revision": CORE_REVISION,
                "methods_crate_version": env!("N4M_CRATE_VERSION"),
                "methods_binding_linkage": METHODS_RUNTIME_LINKAGE.as_str(),
                "runtime_attestation": library.identity,
                "loaded_libn4m": {"source": "/proc/self/maps",
                    "before_first_call": library.mapped_before_first_call, "after_run": after_run},
                "library_revision": revision, "native_library_sha256": library.sha,
            },
        })
    );
    Ok(())
}
