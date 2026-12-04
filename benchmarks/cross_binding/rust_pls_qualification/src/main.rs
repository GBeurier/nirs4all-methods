// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::{collections::HashSet, env, ffi::CStr, fs, os::raw::c_char, path::Path};

use n4m::{
    roles::{self, InputRequirement},
    Context, MatrixRef,
};
use nirs4all::{
    n4a::{open_n4a_bytes, N4aMemoryBudget},
    N4mRolePipeline, RolePredictions, RoleTarget,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const CORE_REVISION: &str = "53f53b727e983057f137f42ca0f87d7368db5990";
// Core's role pipeline needs a terminal learner. It is fitted on the
// transformed calibration rows, as in the Core WASM transform route, but
// transform() returns that learner's input, so it never reaches the spectra.
const TRANSFORM_TERMINAL: &str = "models.regularized.ridge";

// Keys of a plain matched regression recipe. Row weights, a target domain or
// a missing-value policy have no Core role pipeline input.
const REGRESSION_RECIPE_KEYS: [&str; 4] = ["compute_dtype", "engine", "language", "pipeline"];
// Python SDK classification profile: KFold scheduling and one owner classifier.
const CLASSIFICATION_PROFILE: &str = "python-sdk-classification-v1";
const CLASSIFICATION_RECIPE_KEYS: [&str; 4] = ["engine", "language", "pipeline", "profile"];
// Per-class outputs after the labels, with the capability that exposes each.
const CLASS_FIELDS: [(&str, u64); 2] = [
    ("decision_scores", roles::CAP_DECISION_FUNCTION),
    ("prediction_probabilities", roles::CAP_PREDICT_PROBA),
];

enum Profile {
    /// Full calibration fit and ordered held-out prediction.
    Regression { state_retains_training_rows: bool },
    /// Calibration fit and ordered held-out spectra on the input feature axis.
    Transform { operator: &'static str },
}

fn transform_operator(method: &str) -> Option<&'static str> {
    Some(match method {
        "preprocessing.derivatives.savitzky_golay" => "n4m.roles.SavitzkyGolay",
        "preprocessing.smoothing.gaussian" => "n4m.roles.Gaussian",
        "preprocessing.derivatives.first_derivative" => "n4m.roles.FirstDerivative",
        "preprocessing.derivatives.second_derivative" => "n4m.roles.SecondDerivative",
        "preprocessing.baselines.detrend" => "n4m.roles.Detrend",
        "preprocessing.scaling.standard_scale" => "n4m.roles.StandardScale",
        "preprocessing.scatter.snv" => "n4m.roles.SNV",
        "preprocessing.scaling.baseline" => "n4m.roles.BaselineCenter",
        "preprocessing.scaling.normalize" => "n4m.roles.Normalize",
        "preprocessing.scaling.row_l2_normalize" => "n4m.roles.RowL2Normalize",
        _ => return None,
    })
}

/// A regressor qualifies when the loaded native manifest declares prediction
/// and no fit input besides X and y, the only inputs of Core's role pipeline.
fn regression_profile(method: &str) -> Result<Profile, String> {
    let info = roles::method_info(method).map_err(|e| e.to_string())?;
    let side_input_required = info.inputs[1..]
        .iter()
        .any(|level| *level == InputRequirement::Required);
    if info.roles & roles::ROLE_REGRESSOR == 0
        || info.capabilities & roles::CAP_PREDICT == 0
        || side_input_required
    {
        return Err("the method is not an X/y predicting regressor".into());
    }
    // A model that predicts from its retained calibration rows (LW-PLS,
    // kernel PLS, GPR-PLS) needs explicit permission for its state replay.
    Ok(Profile::Regression {
        state_retains_training_rows: info.capabilities & roles::CAP_RETAINS_TRAINING_ROWS != 0,
    })
}

/// The per-class fields of a classifier that predicts labels from X and its
/// class labels only, the inputs of Core's role pipeline.
fn classification_fields(method: &str) -> Result<Vec<&'static str>, String> {
    let info = roles::method_info(method).map_err(|e| e.to_string())?;
    let side_input_required = info.inputs.iter().enumerate().any(|(index, level)| {
        index != roles::FitInput::Labels as usize && *level == InputRequirement::Required
    });
    if info.roles & roles::ROLE_CLASSIFIER == 0
        || info.capabilities & roles::CAP_PREDICT_LABELS == 0
        || info.capabilities & roles::CAP_RETAINS_TRAINING_ROWS != 0
        || side_input_required
    {
        return Err("the method is not an X/labels classifier".into());
    }
    Ok(CLASS_FIELDS
        .iter()
        .filter(|(_, capability)| info.capabilities & capability != 0)
        .map(|(field, _)| *field)
        .collect())
}

/// Ordered held-out labels and per-class fields of a fitted classifier.
fn classify(
    pipeline: &N4mRolePipeline,
    x_eval: &[f64],
    rows: usize,
    width: usize,
    names: &[&str],
    fields: &[&str],
) -> Result<(Vec<i64>, Vec<Vec<f64>>), String> {
    let ids = match pipeline.predict(x_eval, rows, Some(names))? {
        RolePredictions::ClassIds(ids) if ids.len() == rows => ids,
        _ => return Err("unexpected classifier prediction kind or row count".into()),
    };
    let ctx = Context::new().map_err(|e| e.to_string())?;
    let mut values = Vec::with_capacity(fields.len());
    for field in fields {
        let x = MatrixRef::row_major(x_eval, rows, width).map_err(|e| e.to_string())?;
        let native = pipeline.pipeline();
        let out = match *field {
            "decision_scores" => native.decision_function(&ctx, x, Some(names)),
            _ => native.predict_proba(&ctx, x, Some(names)),
        }
        .map_err(|e| e.to_string())?;
        if out.rows != rows || !out.data.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid {field} output"));
        }
        values.push(out.data);
    }
    Ok((ids, values))
}

/// Files named libn4m* that this process has mapped, read from the kernel.
fn mapped_libn4m() -> Result<Vec<String>, String> {
    let maps = fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("loaded-library receipt needs /proc/self/maps: {e}"))?;
    let mut paths: Vec<String> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| {
            Path::new(path)
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("libn4m"))
        })
        .map(str::to_owned)
        .collect();
    paths.sort();
    paths.dedup();
    Ok(paths)
}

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

fn transform(
    pipeline: &N4mRolePipeline,
    x_eval: &[f64],
    eval_rows: usize,
    width: usize,
    names: &[&str],
) -> Result<Vec<f64>, String> {
    let ctx = Context::new().map_err(|e| e.to_string())?;
    let x = MatrixRef::row_major(x_eval, eval_rows, width).map_err(|e| e.to_string())?;
    let out = pipeline
        .pipeline()
        .transform(&ctx, x, Some(names))
        .map_err(|e| e.to_string())?;
    if out.rows != eval_rows || out.cols != width || !out.data.iter().all(|v| v.is_finite()) {
        return Err("the transform must retain the held-out rows and feature axis".into());
    }
    Ok(out.data)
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
    // The dynamic binding must not have mapped any libn4m before it is configured.
    let mapped_before_configure = mapped_libn4m()?;
    if !mapped_before_configure.is_empty() {
        return Err("libn4m was mapped before the dynamic binding selected it".into());
    }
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
    let build = source_run["runtime"]["build_profile"]
        .as_str()
        .ok_or("missing build profile")?;
    let role = if build == "dev-release" {
        "binding"
    } else {
        "variant"
    };
    if source_recipe["profile"] == CLASSIFICATION_PROFILE {
        let measured = classification_run(method, &dataset, &source_recipe, &source_run, role)?;
        return report(Receipt {
            measured,
            build,
            role,
            revision: &revision,
            path: &path,
            library: &library,
            library_sha,
            mapped_before_configure,
            archive: &archive,
            dataset_raw,
        });
    }
    let profile = match transform_operator(method) {
        Some(operator) => Profile::Transform { operator },
        None => regression_profile(method)?,
    };
    let source_steps = source_recipe["pipeline"]
        .as_array()
        .ok_or("missing source pipeline")?;
    // Position of the tested step in the Python SDK qualification recipe.
    let tested = match profile {
        Profile::Regression { .. } => (source_steps.len() == 2
            && source_steps[1]["operator"]
                .as_str()
                .is_some_and(|operator| operator.starts_with("n4m.roles."))
            && source_recipe.as_object().is_some_and(|recipe| {
                let mut keys: Vec<_> = recipe.keys().map(String::as_str).collect();
                keys.sort_unstable();
                keys == REGRESSION_RECIPE_KEYS
            }))
        .then_some(1),
        Profile::Transform { operator } => (source_steps.len() == 2
            && source_steps[0]["operator"] == operator
            && source_steps[1]["operator"] == "qualification_capture_spectra")
            .then_some(0),
    };
    let Some(tested) = tested else {
        return Err("unsupported source qualification profile".into());
    };
    if source_run["role"] != role
        || source_run["mode"] != "in-n4a"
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
            "only the matched float32-storage, float64-estimator profile is supported".into(),
        );
    }
    // Preserve the effective numeric targets in the qualified Python SDK profile.
    for value in &mut y_fit {
        *value = f64::from(*value as f32);
    }
    let effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let params = source_steps[tested]["params"].clone();
    let mut owner_steps = vec![json!({"class":format!("n4m:{method}"), "params": params})];
    let mut recipe_steps = vec![json!({
        "id": if tested == 0 { "transform" } else { "learner" },
        "operator": format!("n4m:{method}"), "params": params,
    })];
    if let Profile::Transform { .. } = profile {
        // Same terminal learner and parameters as the Core WASM transform route.
        let terminal = json!({"alpha":0.125,"center_x":true,"center_y":true,"scale_x":false});
        owner_steps.push(json!({"class":format!("n4m:{TRANSFORM_TERMINAL}"),"params":terminal}));
        recipe_steps.push(json!({"id":"terminal",
            "operator":format!("n4m:{TRANSFORM_TERMINAL}"),"params":terminal}));
    }
    let owner_recipe = json!({ "pipeline": owner_steps });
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
    let rows = eval_ids.len();
    let (retains_rows, output) = match profile {
        Profile::Regression {
            state_retains_training_rows,
            ..
        } => {
            let predicted = predict(&fitted, &x_eval, rows, targets, &names)?;
            let restored =
                N4mRolePipeline::from_json(&fitted.to_json(state_retains_training_rows)?)?;
            if predict(&restored, &x_eval, rows, targets, &names)? != predicted {
                return Err("Core restored state changed the ordered prediction".into());
            }
            let values: Vec<_> = predicted
                .chunks_exact(targets)
                .map(<[f64]>::to_vec)
                .collect();
            (
                state_retains_training_rows,
                json!({"name":"prediction","sample_ids":eval_ids,"values":values}),
            )
        }
        Profile::Transform { .. } => {
            let steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
            let aligned = |step: &roles::RoleStepInfo| {
                step.role == roles::ROLE_TRANSFORMER
                    && step.n_features_in == width
                    && step.n_features_out == width
            };
            if steps.len() != 2 || !aligned(&steps[0]) || steps[1].role != roles::ROLE_REGRESSOR {
                return Err("the same-axis profile requires one column-aligned transformer".into());
            }
            let axis = eval["axis"].as_array().ok_or("missing evaluation axis")?;
            if axis.len() != width || fit["axis"] != eval["axis"] || !eval["axis_unit"].is_string()
            {
                return Err("fit and evaluation spectra must share one feature axis".into());
            }
            let spectra = transform(&fitted, &x_eval, rows, width, &names)?;
            let restored = N4mRolePipeline::from_json(&fitted.to_json(false)?)?;
            if transform(&restored, &x_eval, rows, width, &names)? != spectra {
                return Err("Core restored state changed the ordered spectra".into());
            }
            let values: Vec<_> = spectra.chunks_exact(width).map(<[f64]>::to_vec).collect();
            (
                false,
                json!({"name":"spectra","sample_ids":eval_ids,"axis":eval["axis"],
                    "axis_unit":eval["axis_unit"],"shape":[rows,width],"values":values}),
            )
        }
    };
    let fitted_state = fitted.to_json(retains_rows)?;
    let (execution_api, scope) = match profile {
        Profile::Regression { .. } => (
            "nirs4all::N4mRolePipeline::fit_recipe/predict",
            "full calibration fit and ordered held-out prediction",
        ),
        Profile::Transform { .. } => (
            "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform",
            "calibration fit and ordered held-out spectra",
        ),
    };
    report(Receipt {
        measured: Measured {
            recipe_steps,
            outputs: vec![output],
            effective,
            shapes: json!({"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len(),targets],"x_eval":[rows,width]}),
            fitted_envelope_sha256: sha(fitted_state.as_bytes()),
            retains_rows,
            execution_api,
            scope,
        },
        build,
        role,
        revision: &revision,
        path: &path,
        library: &library,
        library_sha,
        mapped_before_configure,
        archive: &archive,
        dataset_raw,
    })
}

/// The route-specific part of a Rust Core measurement.
struct Measured {
    recipe_steps: Vec<Value>,
    outputs: Vec<Value>,
    effective: Value,
    shapes: Value,
    fitted_envelope_sha256: String,
    retains_rows: bool,
    execution_api: &'static str,
    scope: &'static str,
}

/// A measurement with the identities of its source archive and Methods library.
struct Receipt<'a> {
    measured: Measured,
    build: &'a str,
    role: &'a str,
    revision: &'a str,
    path: &'a Path,
    library: &'a libloading::Library,
    library_sha: String,
    mapped_before_configure: Vec<String>,
    archive: &'a [u8],
    dataset_raw: &'a [u8],
}

fn report(receipt: Receipt) -> Result<(), String> {
    let Receipt {
        measured,
        build,
        role,
        revision,
        path,
        library,
        library_sha,
        mapped_before_configure,
        archive,
        dataset_raw,
    } = receipt;
    // Kernel receipt: exactly the requested file is the process's libn4m.
    let mapped_after_run = mapped_libn4m()?;
    if mapped_after_run != [path.to_string_lossy()] {
        return Err("the process mapped a libn4m other than the requested file".into());
    }
    let raw = json!({
        "id": format!("rust-core-dynamic-{build}"),
        "role": role,
        "mode": "in-n4a",
        "recipe": { "language":"Rust", "engine":"nirs4all-core-role-pipeline",
            "compute_dtype":"float64", "pipeline": measured.recipe_steps },
        "runtime": {
            "execution_api": measured.execution_api,
            "core_archive_api": "nirs4all::n4a::open_n4a_bytes",
            "core_version": "0.5.0", "core_revision": CORE_REVISION,
            "methods_crate_version":"0.4.2",
            "methods_binding_linkage":"dynamic",
            "loaded_libn4m":{"source":"/proc/self/maps",
                "before_configure":mapped_before_configure,"after_run":mapped_after_run},
            "methods_runtime_abi": n4m::runtime_abi_version().map_err(|e| e.to_string())?,
            "library_revision":revision, "native_library_sha256":library_sha, "build_profile":build,
            "fitted_state_training_rows_exported_in_memory": measured.retains_rows,
            "native_version":read_native_string(library,b"n4m_get_version_string")?,
            "build_info":read_native_string(library,b"n4m_get_build_info")?,
            "input_archive_sha256":sha(archive), "dataset_sha256":sha(dataset_raw),
            "effective_input_raw_f64le_sha256":measured.effective,
            "effective_input_shapes":measured.shapes,
            "fitted_envelope_sha256":measured.fitted_envelope_sha256, "fitted_state_replay_exact":true,
            "scope":measured.scope,
        },
        "outputs":measured.outputs,
    });
    println!("{raw}");
    Ok(())
}

/// Fit the owner classifier of a Python SDK classification operand on its
/// archived class codes and return labels and every exposed per-class field.
fn classification_run(
    method: &str,
    dataset: &Value,
    source_recipe: &Value,
    source_run: &Value,
    role: &str,
) -> Result<Measured, String> {
    let fields = classification_fields(method)?;
    let steps = source_recipe["pipeline"]
        .as_array()
        .ok_or("missing source pipeline")?;
    let keys_match = source_recipe.as_object().is_some_and(|recipe| {
        let mut keys: Vec<_> = recipe.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys == CLASSIFICATION_RECIPE_KEYS
    });
    if !keys_match
        || steps.len() != 2
        || steps[0]["kind"] != "cross_validation"
        || steps[1]["method"] != method
        || steps[1]["operand"] != "binding"
        || !steps[1]["operator"]
            .as_str()
            .is_some_and(|operator| operator.starts_with("n4m.roles."))
        || source_run["role"] != role
        || source_run["mode"] != "in-n4a"
    {
        return Err("unsupported source classification profile".into());
    }
    let classes: Vec<String> =
        serde_json::from_value(dataset["classes"].clone()).map_err(|e| e.to_string())?;
    let fit = &dataset["fit"];
    let eval = &dataset["evaluate"];
    let fit_ids: Vec<String> =
        serde_json::from_value(fit["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let eval_ids: Vec<String> =
        serde_json::from_value(eval["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let labels: Vec<i64> = serde_json::from_value(fit["y"].clone()).map_err(|e| e.to_string())?;
    let unique: HashSet<_> = fit_ids.iter().chain(eval_ids.iter()).collect();
    let distinct: HashSet<_> = classes.iter().collect();
    let codes: Vec<i64> = (0..classes.len() as i64).collect();
    if unique.len() != fit_ids.len() + eval_ids.len()
        || distinct.len() != classes.len()
        || labels.len() != fit_ids.len()
        || labels.iter().any(|code| !codes.contains(code))
        || codes.iter().any(|code| !labels.contains(code))
    {
        return Err("invalid identities, class order or fit class codes".into());
    }
    let (x_fit, width) = matrix(&fit["x"], fit_ids.len())?;
    let (x_eval, eval_width) = matrix(&eval["x"], eval_ids.len())?;
    if width != eval_width
        || x_fit
            .iter()
            .chain(&x_eval)
            .any(|&v| f64::from(v as f32) != v)
    {
        return Err("only binary32-stored spectra are supported".into());
    }
    let y_fit: Vec<f64> = labels.iter().map(|&code| code as f64).collect();
    let effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let params = steps[1]["params"].clone();
    let owner_recipe = json!({"pipeline":[{"class":format!("n4m:{method}"),"params":params}]});
    let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
    let fitted = N4mRolePipeline::fit_recipe(
        &owner_recipe,
        &x_fit,
        fit_ids.len(),
        width,
        Some(&names),
        &RoleTarget::ClassIds(labels),
    )?;
    if fitted.pipeline().classes().map_err(|e| e.to_string())? != codes {
        return Err("the fitted classifier does not keep the archived class-code order".into());
    }
    let rows = eval_ids.len();
    let predicted = classify(&fitted, &x_eval, rows, width, &names, &fields)?;
    let fitted_state = fitted.to_json(false)?;
    let restored = N4mRolePipeline::from_json(&fitted_state)?;
    if classify(&restored, &x_eval, rows, width, &names, &fields)? != predicted {
        return Err("Core restored state changed the ordered class outputs".into());
    }
    let (ids, values) = predicted;
    let named: Vec<&str> = ids
        .iter()
        .map(|&code| classes[code as usize].as_str())
        .collect();
    let mut outputs = vec![json!({"name":"prediction_labels","sample_ids":eval_ids,
        "classes":classes,"values":named})];
    for (field, data) in fields.iter().zip(values) {
        if data.len() != rows * classes.len() {
            return Err(format!("{field} does not have one column per class"));
        }
        let table: Vec<_> = data
            .chunks_exact(classes.len())
            .map(<[f64]>::to_vec)
            .collect();
        outputs.push(json!({"name":field,"sample_ids":eval_ids,"classes":classes,"values":table}));
    }
    Ok(Measured {
        recipe_steps: vec![json!({"id":"learner","operator":format!("n4m:{method}"),"params":params})],
        outputs,
        effective,
        shapes: json!({"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len()],"x_eval":[rows,width]}),
        fitted_envelope_sha256: sha(fitted_state.as_bytes()),
        retains_rows: false,
        execution_api: "nirs4all::N4mRolePipeline::fit_recipe/predict+pipeline().decision_function/predict_proba",
        scope: "full calibration fit and ordered held-out classification",
    })
}
