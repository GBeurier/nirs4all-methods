// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Calibration retention profile (`--retention CASE_JSON LIBN4M REVISION`):
//! one sample-filter recipe is fitted on the fit partition of a case through
//! Core's typed spectra API, and the result is Core's typed
//! `calibration-keep-mask` (the Methods role-pipeline fit keep mask of that
//! very fit, mapped to the fit sample IDs by row).
//!
//! The case JSON is written by `run_retention_hosts.py` from an archived
//! Python SDK calibration-exclusion run: `steps` (role recipe tokens),
//! `fit.sample_ids`, `fit.x` (rows; `null` is a missing value) and `fit.y`
//! (rows of one target). Sample filters take no axis fit input, so the
//! column index is the axis, in the unit `index`.
use std::fs;

use nirs4all::{CalibrationRetention, N4mRolePipeline, RoleTarget, Spectra};
use serde_json::{json, Value};

use crate::{attach_library, mapped_after_run, sha, CORE_REVISION, METHODS_RUNTIME_LINKAGE};

const RETENTION_API: &str = "nirs4all::N4mRolePipeline::fit_spectra/calibration_retention";

fn rows(value: &Value, label: &str) -> Result<(Vec<f64>, usize, usize), String> {
    let rows = value.as_array().ok_or(format!("{label}: expected rows"))?;
    let width = rows
        .first()
        .and_then(Value::as_array)
        .map(Vec::len)
        .ok_or(format!("{label}: expected at least one row"))?;
    let mut data = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let row = row.as_array().ok_or(format!("{label}: expected a row"))?;
        if row.len() != width {
            return Err(format!("{label}: ragged rows"));
        }
        for cell in row {
            data.push(match cell {
                Value::Null => f64::NAN,
                other => other.as_f64().ok_or(format!("{label}: expected numbers"))?,
            });
        }
    }
    Ok((data, rows.len(), width))
}

pub(crate) fn run(case_path: &str, library_path: &str, revision: &str) -> Result<(), String> {
    let library = attach_library(library_path, revision)?;
    let raw = fs::read(case_path).map_err(|e| e.to_string())?;
    let case: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let fit = &case["fit"];
    let sample_ids: Vec<String> = fit["sample_ids"]
        .as_array()
        .ok_or("missing fit.sample_ids")?
        .iter()
        .map(|id| {
            id.as_str()
                .map(str::to_owned)
                .ok_or("sample IDs are strings")
        })
        .collect::<Result<_, _>>()?;
    let (values, n, width) = rows(&fit["x"], "fit.x")?;
    let (y, y_rows, targets) = rows(&fit["y"], "fit.y")?;
    if n != sample_ids.len() || y_rows != n {
        return Err("fit.x, fit.y and fit.sample_ids differ in rows".into());
    }
    let spectra = Spectra {
        sample_ids,
        values,
        axis: (0..width).map(|i| i as f64).collect(),
        axis_unit: "index".into(),
    };
    let recipe = json!({ "pipeline": case["steps"].clone() });
    let target = RoleTarget::Values {
        data: y,
        cols: targets,
    };
    let fitted = N4mRolePipeline::fit_spectra(&recipe, &spectra, &target, None)?;
    let retention_recipe = fitted.is_retention_recipe()?;
    let CalibrationRetention {
        sample_ids,
        values,
        retained_ids,
    } = fitted.calibration_retention()?;
    let after_run = mapped_after_run(&library)?;
    println!(
        "{}",
        json!({
            "output": {
                "name": CalibrationRetention::NAME,
                "input_partition": CalibrationRetention::INPUT_PARTITION,
                "sample_ids": sample_ids, "values": values, "retained_ids": retained_ids,
            },
            "retention_recipe": retention_recipe,
            "case_sha256": sha(&raw),
            "api": RETENTION_API,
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
