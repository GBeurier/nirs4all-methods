// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Strict archived positional-output profile (`--positional-outputs`): the held-out rows that the
//! Methods role pipeline's own transform returns for a width-changing transform, component scores,
//! wavelet coefficients or filter-bank features. The archived output states no axis, only its kind
//! and the one-based output order, so the host claims no column alignment: the owner states the
//! output width (`n_features_out` of the transformer step) and it must be the archived one.
use std::fs;

use n4m::roles::{self, FitInputs};
use nirs4all::{
    n4a::{open_n4a_bytes, N4aMemoryBudget},
    N4mRolePipeline, METHODS_RUNTIME_LINKAGE,
};
use serde_json::{json, Value};

use crate::{
    attach_library, manifest_entry, mapped_after_run, raw_matrix, sha, spectra_matrix,
    spectra_targets, transform_rows, CORE_REVISION,
};

pub(crate) const PROFILE: &str = "archived-python-sdk-positional-v1";
const PROVENANCE: &str = "One-based output order";
const API: &str = "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform";

/// The held-out rows of one fitted pipeline and the output width its owner states.
pub(crate) struct HeldOut {
    pub width: usize,
    pub values: Vec<f64>,
}

/// The kind of the single archived output when it is a positional one of the held-out rows: the
/// one-based output order of its own shape and nothing about an input axis.
pub(crate) fn stored_kind(result: &Value, held_out_ids: &Value) -> Option<String> {
    let [output] = result["outputs"].as_array()?.as_slice() else {
        return None;
    };
    let shape = output["shape"].as_array()?;
    let rows = usize::try_from(shape.first()?.as_u64()?).ok()?;
    let width = usize::try_from(shape.get(1)?.as_u64()?).ok()?;
    let axis = output["axis"].as_array()?;
    (shape.len() == 2
        && width > 0
        && output["axis_provenance"] == PROVENANCE
        && axis.len() == width
        && axis
            .iter()
            .enumerate()
            .all(|(index, position)| position.as_u64() == Some((index + 1) as u64))
        && output["axis_unit"].is_string()
        && output.get("partition").is_none()
        && output
            .get("input_partition")
            .is_none_or(|partition| partition == "evaluate")
        && output["sample_ids"] == *held_out_ids
        && held_out_ids.as_array().map(Vec::len) == Some(rows))
    .then(|| output["name"].as_str().map(str::to_owned))
    .flatten()
    .filter(|name| !name.is_empty() && name != "spectra")
}

/// The fitted pipeline's own transform of the held-out rows. The pipeline is one owner transformer and
/// the terminal learner; the output width is the transformer step's `n_features_out`.
pub(crate) fn transform(
    fitted: &N4mRolePipeline,
    method: &str,
    x_eval: &[f64],
    rows: usize,
    width: usize,
    names: &[&str],
) -> Result<HeldOut, String> {
    let steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
    let [owner, terminal] = steps.as_slice() else {
        return Err(
            "the positional profile requires one owner transformer and the terminal learner".into(),
        );
    };
    if owner.method_id != method
        || owner.role != roles::ROLE_TRANSFORMER
        || owner.n_features_in != width
        || owner.n_features_out == 0
        || terminal.role != roles::ROLE_REGRESSOR
    {
        return Err(
            "the positional profile requires one owner transformer and the terminal learner".into(),
        );
    }
    let out_width = owner.n_features_out;
    let values = transform_rows(fitted, x_eval, rows, width, out_width, names)?;
    Ok(HeldOut {
        width: out_width,
        values,
    })
}

/// The unlabelled output record of the held-out rows; the collector adds the archived kind's labels.
pub(crate) fn output(kind: &str, ids: &[String], held_out: &HeldOut) -> Value {
    let rows: Vec<_> = held_out
        .values
        .chunks_exact(held_out.width)
        .map(<[f64]>::to_vec)
        .collect();
    json!({"name":kind,"sample_ids":ids,"shape":[ids.len(),held_out.width],"values":rows})
}

/// Cold verification of a sealed positional Rust receipt in a fresh process: the stored recipe is
/// refitted on the stored dataset with the recorded Methods library and revision, and the held-out
/// rows, their width and the fitted envelope must equal the stored result exactly.
pub(crate) fn replay(sealed: &str, library_path: &str, revision: &str) -> Result<(), String> {
    let library = attach_library(library_path, revision)?;
    let bytes = fs::read(sealed).map_err(|e| e.to_string())?;
    let package = open_n4a_bytes(&bytes, N4aMemoryBudget::default()).map_err(|e| e.to_string())?;
    let member = |path| {
        package
            .member(path)
            .map(|view| view.bytes)
            .ok_or("missing qualification member")
    };
    let dataset_raw = member("dataset.json")?;
    let dataset: Value = serde_json::from_slice(dataset_raw).map_err(|e| e.to_string())?;
    let parse = |path| -> Result<Value, String> {
        serde_json::from_slice(member(path)?).map_err(|e| e.to_string())
    };
    let (recipe, run, result) = (
        parse("recipe.json")?,
        parse("run.json")?,
        parse("result.json")?,
    );
    let runtime = &run["runtime"];
    let method = run["method"].as_str().ok_or("missing method id")?;
    let [stored] = result["outputs"]
        .as_array()
        .ok_or("missing outputs")?
        .as_slice()
    else {
        return Err("the sealed run must record one output".into());
    };
    if run["mode"] != "in-n4a"
        || recipe["language"] != "Rust"
        || recipe["engine"] != "nirs4all-core-role-pipeline"
        || recipe["input_profile"] != PROFILE
        || recipe["output_kind"] != stored["name"]
        || runtime["execution_api"] != API
        || runtime["native_library_sha256"] != library.sha.as_str()
        || runtime["library_revision"] != revision
        || runtime["dataset_sha256"] != sha(dataset_raw).as_str()
    {
        return Err(
            "not a sealed positional Rust receipt of this Methods library and dataset".into(),
        );
    }
    let steps = recipe["pipeline"].as_array().ok_or("missing pipeline")?;
    let [transform_step, terminal_step] = steps.as_slice() else {
        return Err("expected the owner transform and the terminal learner".into());
    };
    let terminal = json!({"alpha":0.125,"center_x":true,"center_y":true,"scale_x":false});
    let class = format!("n4m:{method}");
    let terminal_class = format!("n4m:{}", crate::TRANSFORM_TERMINAL);
    let owner_recipe = json!({"pipeline": [
        {"class": class, "params": transform_step["params"]},
        {"class": terminal_class, "params": terminal},
    ]});
    if *transform_step
        != json!({"id":"transform","operator":class,"params":transform_step["params"]})
        || *terminal_step != json!({"id":"terminal","operator":terminal_class,"params":terminal})
        || manifest_entry(method).is_err()
    {
        return Err("the sealed recipe is not the positional Core role recipe".into());
    }
    let (fit, eval) = (&dataset["fit"], &dataset["evaluate"]);
    let fit_ids: Vec<String> =
        serde_json::from_value(fit["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let eval_ids: Vec<String> =
        serde_json::from_value(eval["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let (x_fit, width) = spectra_matrix(&fit["x"], fit_ids.len(), false)?;
    let (x_eval, eval_width) = spectra_matrix(&eval["x"], eval_ids.len(), false)?;
    let (y_fit, targets, origin) = spectra_targets(fit.get("y"), fit_ids.len())?;
    let effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let shapes = json!({"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len(),targets],
        "x_eval":[eval_ids.len(),width]});
    if width != eval_width
        || runtime["effective_input_raw_f64le_sha256"] != effective
        || runtime["effective_input_shapes"] != shapes
        || runtime["calibration_target"] != origin
    {
        return Err("the stored dataset does not give the recorded effective inputs".into());
    }
    let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
    let inputs = FitInputs::new(crate::matrix_ref(&x_fit, fit_ids.len(), width)?)
        .y(crate::matrix_ref(&y_fit, fit_ids.len(), targets)?);
    let fitted = N4mRolePipeline::fit_recipe_with_inputs(&owner_recipe, &inputs, Some(&names))?;
    let held_out = transform(&fitted, method, &x_eval, eval_ids.len(), width, &names)?;
    let retains = fitted
        .pipeline()
        .steps()
        .map_err(|e| e.to_string())?
        .iter()
        .any(|step| step.contains_training_rows);
    let envelope_equal =
        runtime["fitted_envelope_sha256"] == sha(fitted.to_json(retains)?.as_bytes()).as_str();
    let stored_values: Option<Vec<f64>> = stored["values"].as_array().map(|rows| {
        rows.iter()
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_f64)
            .collect()
    });
    let values_bits = stored_values.is_some_and(|values| {
        values.len() == held_out.values.len()
            && values
                .iter()
                .zip(&held_out.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    let checks = json!({
        "values_bit_exact": values_bits,
        "sample_ids_equal": stored["sample_ids"] == json!(eval_ids),
        "shape_equal": stored["shape"] == json!([eval_ids.len(), held_out.width]),
        "owner_output_width_equal": runtime["owner_output_width"] == json!(held_out.width),
        "fitted_envelope_sha256_equal": envelope_equal,
    });
    let passed = checks
        .as_object()
        .is_some_and(|map| map.values().all(|v| *v == true));
    let after_run = mapped_after_run(&library)?;
    println!(
        "{}",
        json!({
            "mode": "cold-verify", "pid": std::process::id(), "passed": passed,
            "sealed_archive_sha256": sha(&bytes), "dataset_sha256": sha(dataset_raw),
            "method": method, "scenario": run["scenario"], "execution_api": API,
            "recorded_linkage": runtime["methods_binding_linkage"],
            "replay_linkage": METHODS_RUNTIME_LINKAGE.as_str(),
            "core_version": env!("N4A_CORE_VERSION"), "core_revision": CORE_REVISION,
            "methods_crate_version": env!("N4M_CRATE_VERSION"),
            "runtime_attestation": library.identity,
            "loaded_libn4m": {"source": "/proc/self/maps",
                "before_first_call": library.mapped_before_first_call, "after_run": after_run},
            "native_library_sha256": library.sha, "library_revision": revision,
            "checks": checks,
        })
    );
    if passed {
        Ok(())
    } else {
        Err("the cold refit differs from the sealed result".into())
    }
}
