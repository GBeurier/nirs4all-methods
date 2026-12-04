// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::{collections::HashSet, env, ffi::CStr, fs, os::raw::c_char, path::Path};

use nirs4all::{
    n4a::{open_n4a_bytes, N4aMemoryBudget},
    N4mRolePipeline, RolePredictions, RoleTarget,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const CORE_REVISION: &str = "53f53b727e983057f137f42ca0f87d7368db5990";

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn matrix(value: &Value, id_count: usize) -> Result<(Vec<f64>, usize), String> {
    let rows = value.as_array().ok_or("expected matrix rows")?;
    let width = rows
        .first()
        .and_then(Value::as_array)
        .filter(|row| !row.is_empty())
        .ok_or("expected a nonempty matrix")?
        .len();
    if rows.len() != id_count {
        return Err("row identities do not match matrix dimensions".into());
    }
    let mut values = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let row = row
            .as_array()
            .filter(|row| row.len() == width)
            .ok_or("ragged matrix")?;
        for entry in row {
            values.push(
                entry
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or("invalid matrix entry")?,
            );
        }
    }
    Ok((values, width))
}

fn raw_matrix(data: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for value in data {
        hasher.update(value.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn predict(
    pipeline: &N4mRolePipeline,
    x_eval: &[f64],
    eval_rows: usize,
    target_cols: usize,
    names: &[&str],
) -> Result<Vec<f64>, String> {
    match pipeline.predict(x_eval, eval_rows, Some(names))? {
        RolePredictions::Values { data, rows, cols }
            if rows == eval_rows && cols == target_cols && data.iter().all(|v| v.is_finite()) =>
        {
            Ok(data)
        }
        _ => Err("unexpected regression prediction shape or kind".into()),
    }
}

fn read_native_string(library: &libloading::Library, name: &[u8]) -> Result<String, String> {
    // These are the C ABI's queried string functions and return borrowed static text.
    let bytes = unsafe {
        let symbol = library
            .get::<unsafe extern "C" fn() -> *const c_char>(name)
            .map_err(|error| error.to_string())?;
        let ptr = symbol();
        if ptr.is_null() {
            return Err("Native build identity was null".into());
        }
        CStr::from_ptr(ptr)
    };
    bytes.to_str().map(str::to_owned).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let [_, input, library_path, revision] = env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: n4m-rust-pls-qualification SOURCE_N4A LIBN4M REVISION")?;
    let archive = fs::read(input).map_err(|e| e.to_string())?;
    let package =
        open_n4a_bytes(&archive, N4aMemoryBudget::default()).map_err(|e| e.to_string())?;
    let member = |path| {
        package
            .member(path)
            .map(|view| view.bytes)
            .ok_or("missing qualification member")
    };
    let dataset_raw = member("dataset.json")?;
    let dataset: Value = serde_json::from_slice(dataset_raw).map_err(|e| e.to_string())?;
    let source_recipe: Value =
        serde_json::from_slice(member("recipe.json")?).map_err(|e| e.to_string())?;
    let source_run: Value =
        serde_json::from_slice(member("run.json")?).map_err(|e| e.to_string())?;
    let method = source_run["method"].as_str().ok_or("missing method id")?;
    // Locally weighted PLS predicts from its retained calibration rows, so
    // its in-memory state replay must explicitly permit them.
    let (operator, state_retains_training_rows) = match method {
        "models.pls.pls_regression" => ("n4m.roles.PLSRegression", false),
        "models.pls.pcr" => ("n4m.roles.PCR", false),
        "models.regularized.ridge" => ("n4m.roles.Ridge", false),
        "models.local.lw_pls" => ("n4m.roles.LWPLS", true),
        _ => return Err("unsupported regression profile".into()),
    };
    let build = source_run["runtime"]["build_profile"]
        .as_str()
        .ok_or("missing build profile")?;
    let role = if build == "dev-release" {
        "binding"
    } else {
        "variant"
    };
    if source_run["role"] != role
        || source_run["mode"] != "in-n4a"
        || source_recipe["pipeline"][1]["operator"] != operator
        || source_recipe["compute_dtype"] != "float64"
    {
        return Err("unsupported source qualification profile".into());
    }
    let fit = &dataset["fit"];
    let eval = &dataset["evaluate"];
    let fit_ids: Vec<String> =
        serde_json::from_value(fit["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let eval_ids: Vec<String> =
        serde_json::from_value(eval["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let unique: HashSet<_> = fit_ids.iter().chain(eval_ids.iter()).collect();
    if unique.len() != fit_ids.len() + eval_ids.len() {
        return Err("duplicate or crossed input identities".into());
    }
    let (x_fit, width) = matrix(&fit["x"], fit_ids.len())?;
    let (mut y_fit, targets) = matrix(&fit["y"], fit_ids.len())?;
    let (x_eval, eval_width) = matrix(&eval["x"], eval_ids.len())?;
    if width != eval_width
        || fit["x_dtype"] != "float32"
        || eval["x_dtype"] != "float32"
        || x_fit
            .iter()
            .chain(&x_eval)
            .any(|&v| f64::from(v as f32) != v)
    {
        return Err(
            "only the matched float32-storage, float64-estimator regression profile is supported"
                .into(),
        );
    }
    // Preserve the effective numeric targets in the qualified Python SDK profile.
    for value in &mut y_fit {
        *value = f64::from(*value as f32);
    }
    let effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let owner_recipe = json!({"pipeline":[{"class":format!("n4m:{method}"),
        "params": source_recipe["pipeline"][1]["params"].clone()}]});
    let path = Path::new(&library_path)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let library_sha = sha(&fs::read(&path).map_err(|e| e.to_string())?);
    n4m::configure_library(&path).map_err(|e| e.to_string())?;
    // Query the identity of the same canonical dynamic image supplied to n4m.
    let library = unsafe { libloading::Library::new(&path).map_err(|error| error.to_string())? };
    if read_native_string(&library, b"n4m_get_git_revision")? != revision {
        return Err("native Methods revision differs from the requested revision".into());
    }
    let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
    let fitted = N4mRolePipeline::fit_recipe(
        &owner_recipe,
        &x_fit,
        fit_ids.len(),
        width,
        Some(&names),
        &RoleTarget::Values {
            data: y_fit,
            cols: targets,
        },
    )?;
    let predicted = predict(&fitted, &x_eval, eval_ids.len(), targets, &names)?;
    let fitted_state = fitted.to_json(state_retains_training_rows)?;
    let restored = N4mRolePipeline::from_json(&fitted_state)?;
    if predict(&restored, &x_eval, eval_ids.len(), targets, &names)? != predicted {
        return Err("Core restored state changed the ordered prediction".into());
    }
    let values: Vec<_> = predicted
        .chunks_exact(targets)
        .map(<[f64]>::to_vec)
        .collect();
    let raw = json!({
        "id": format!("rust-core-dynamic-{build}"),
        "role": role,
        "mode": "in-n4a",
        "recipe": { "language":"Rust", "engine":"nirs4all-core-role-pipeline",
            "compute_dtype":"float64",
            "pipeline":[{"id":"learner","operator":format!("n4m:{method}"),"params":owner_recipe["pipeline"][0]["params"]}] },
        "runtime": {
            "execution_api": "nirs4all::N4mRolePipeline::fit_recipe/predict",
            "core_archive_api": "nirs4all::n4a::open_n4a_bytes",
            "core_version": "0.5.0", "core_revision": CORE_REVISION,
            "methods_crate_version":"0.4.2",
            "methods_runtime_abi": n4m::runtime_abi_version().map_err(|e| e.to_string())?,
            "library_revision":revision, "native_library_sha256":library_sha, "build_profile":build,
            "fitted_state_training_rows_exported_in_memory": state_retains_training_rows,
            "native_version":read_native_string(&library,b"n4m_get_version_string")?,
            "build_info":read_native_string(&library,b"n4m_get_build_info")?,
            "input_archive_sha256":sha(&archive), "dataset_sha256":sha(dataset_raw),
            "effective_input_raw_f64le_sha256":effective,
            "effective_input_shapes":{"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len(),targets],"x_eval":[eval_ids.len(),width]},
            "fitted_envelope_sha256":sha(fitted_state.as_bytes()), "fitted_state_replay_exact":true,
            "scope":"full calibration fit and ordered held-out prediction",
        },
        "outputs":[{"name":"prediction","sample_ids":eval_ids,"values":values}],
    });
    println!("{raw}");
    Ok(())
}
