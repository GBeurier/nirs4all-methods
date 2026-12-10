// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Methods qualification through Core's role pipeline. Built once per
//! Core runtime feature: `methods-linked` (libn4m mapped by the loader before
//! `main`) or `methods-dynamic` (Core attests the requested file and loads a
//! private snapshot of it).
use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
};

use n4m::{
    roles::{self, FitInputs, InputRequirement},
    Context, MatrixRef,
};
use nirs4all::{
    methods_runtime_attestation,
    n4a::{open_n4a_bytes, N4aMemoryBudget},
    preflight_methods_archive_v2_library, MethodsRuntimeAttestation, MethodsRuntimeLinkage,
    N4mRolePipeline, RolePredictions, RoleTarget, METHODS_RUNTIME_LINKAGE,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

mod augmentation_recipe;
mod classification_recipe;
mod named_axis;
mod named_prediction;
mod positional;
mod retention;
mod row_inputs;
mod selector;

const CORE_REVISION: &str = env!("N4A_CORE_REVISION");
// Core's role pipeline needs a terminal learner. It is fitted on the
// transformed calibration rows, as in the Core WASM transform route, but
// transform() returns that learner's input, so it never reaches the spectra.
const TRANSFORM_TERMINAL: &str = "models.regularized.ridge";

const REGRESSION_RECIPE_KEYS: &[&str] = &[
    "compute_dtype",
    "engine",
    "language",
    "pipeline",
    "fit_influence",
    "na_policy",
    "target_domain",
];
// Python SDK classification profile: KFold scheduling and one owner classifier.
const CLASSIFICATION_PROFILE: &str = "python-sdk-classification-v1";
const CLASSIFICATION_RECIPE_KEYS: [&str; 4] = ["engine", "language", "pipeline", "profile"];
// Per-class outputs after the labels, with the capability that exposes each.
const CLASS_FIELDS: [(&str, u64); 2] = [
    ("decision_scores", roles::CAP_DECISION_FUNCTION),
    ("prediction_probabilities", roles::CAP_PREDICT_PROBA),
];

// Python SDK selector operands: one owner selector step, then the selection observer.
const SELECTION_OBSERVER: &str = "qualification_capture_selection";

// Python SDK spectra operands: one owner role step, then the spectra observer.
const SPECTRA_OBSERVER: &str = "qualification_capture_spectra";
const SPECTRA_RECIPE_KEYS: &[&str] = &["compute_dtype", "engine", "language", "pipeline"];
// A paired transfer step fitted on calibration spectra and their target-domain rows.
const PAIRED_CONTROLLER: &str = "qualification_paired_calibration";
// Archived Python SDK spectra previews omit the build profile of their portable
// run; the staged preview reads an absent profile as this one.
const PORTABLE_BUILD: &str = "dev-release";
const AOM_METHOD: &str = "aom_pop.aom_preprocessing";

enum Profile {
    /// Full calibration fit and ordered held-out prediction.
    Regression { state_retains_training_rows: bool },
    /// Calibration fit and ordered held-out spectra on the input feature axis.
    Transform { basis: AxisBasis },
}

/// Why output column j of the tested transformer is input axis position j,
/// with the rules of the Core WASM archived-spectra route.
#[derive(Clone, Copy, PartialEq)]
enum AxisBasis {
    /// The loaded Methods manifest declares `column_aligned`.
    ColumnAligned,
    /// The AOM bank of identity and zero-padded centred first difference, whose
    /// operators share each input position.
    AomIdentityDifference,
    /// A paired transfer fitted on target-domain rows on the archived axis.
    PairedTargetDomain,
    /// An archived positional output (component scores, coefficients, features): the owner states
    /// the output width, and nothing here ties an output column to an input axis position.
    PositionalOutput,
}

impl AxisBasis {
    fn as_str(self) -> &'static str {
        match self {
            Self::ColumnAligned => "manifest_column_aligned",
            Self::AomIdentityDifference => "aom_identity_first_difference_bank",
            Self::PairedTargetDomain => "paired_target_domain",
            Self::PositionalOutput => "owner_stated_output_width",
        }
    }
}

/// The entry of `method` in the manifest of the loaded Methods library.
fn manifest_entry(method: &str) -> Result<Value, String> {
    let manifest: Value = serde_json::from_str(&roles::manifest_json().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    manifest["methods"]
        .as_array()
        .and_then(|methods| methods.iter().find(|entry| entry["method_id"] == method))
        .cloned()
        .ok_or_else(|| format!("{method} is not in the loaded Methods manifest"))
}

fn listed(entry: &Value, key: &str, name: &str) -> bool {
    entry[key]
        .as_array()
        .is_some_and(|values| values.iter().any(|value| value == name))
}

/// Fit inputs that a manifest entry requires besides the target, sorted.
fn required_fit_inputs(entry: &Value) -> Result<Vec<&str>, String> {
    let mut required: Vec<&str> = entry["inputs"]
        .as_object()
        .ok_or("the manifest entry has no fit inputs")?
        .iter()
        .filter(|(name, need)| *need == "required" && name.as_str() != "y")
        .map(|(name, _)| name.as_str())
        .collect();
    required.sort_unstable();
    Ok(required)
}

fn numbers(value: Option<&Value>) -> Option<Vec<f64>> {
    value?.as_array()?.iter().map(Value::as_f64).collect()
}

/// The parameters of a source role step; an absent mapping means defaults.
fn step_params(step: &Value) -> Result<serde_json::Map<String, Value>, String> {
    match step.get("params") {
        None | Some(Value::Null) => Ok(serde_json::Map::new()),
        Some(Value::Object(params)) => Ok(params.clone()),
        Some(_) => Err("expected a transform parameter mapping".into()),
    }
}

/// Admit one Methods role transformer of an archived spectra operand, as the
/// Core WASM archived-spectra plan does: the loaded manifest declares the
/// method a transformer with every archived parameter, the archive holds only
/// the fit inputs the method requires, and the output keeps the input axis.
/// With `positional` the archived output is a positional one, which keeps no input axis.
fn transform_profile(
    method: &str,
    step: &Value,
    dataset: &Value,
    positional: bool,
) -> Result<AxisBasis, String> {
    let entry = manifest_entry(method)?;
    if !step["operator"]
        .as_str()
        .is_some_and(|operator| operator.starts_with("n4m.roles."))
        || step
            .get("method")
            .is_some_and(|recorded| recorded != method)
        || !listed(&entry, "roles", "transformer")
        || !listed(&entry, "capabilities", "transform")
    {
        return Err("the source step is not one Methods role transformer".into());
    }
    let params = step_params(step)?;
    let declared: HashSet<&str> = entry["params"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|param| param["name"].as_str())
        .collect();
    if let Some(name) = params.keys().find(|name| !declared.contains(name.as_str())) {
        return Err(format!("parameter {name} is not in the Methods manifest"));
    }
    let mut required: Vec<&str> = entry["inputs"]
        .as_object()
        .ok_or("the manifest entry has no fit inputs")?
        .iter()
        .filter(|(name, need)| *need == "required" && name.as_str() != "y")
        .map(|(name, _)| name.as_str())
        .collect();
    required.sort_unstable();
    let mut partitions: Vec<&str> = dataset
        .as_object()
        .ok_or("expected a dataset mapping")?
        .keys()
        .map(String::as_str)
        .collect();
    partitions.sort_unstable();
    if step["controller"] == PAIRED_CONTROLLER {
        if required != ["target_domain"] || partitions != ["evaluate", "fit", "target_domain"] {
            return Err("unsupported paired fit input profile".into());
        }
        return Ok(AxisBasis::PairedTargetDomain);
    }
    if !required.is_empty() {
        return Err(format!("the method requires named fit inputs {required:?}"));
    }
    if partitions != ["evaluate", "fit"] {
        return Err("the archive holds partitions besides fit and evaluate".into());
    }
    let aom_bank = method == AOM_METHOD
        && numbers(params.get("op_kinds")) == Some(vec![0.0, 15.0])
        && numbers(params.get("param_offsets")) == Some(vec![0.0, 0.0, 1.0])
        && numbers(params.get("op_params")) == Some(vec![1.0])
        && matches!(
            params.get("gating_mode").and_then(Value::as_str),
            Some("hard" | "soft")
        );
    if positional {
        Ok(AxisBasis::PositionalOutput)
    } else if aom_bank {
        Ok(AxisBasis::AomIdentityDifference)
    } else if listed(&entry, "capabilities", "column_aligned") {
        Ok(AxisBasis::ColumnAligned)
    } else {
        Err("the Methods manifest does not declare column_aligned for this transformer".into())
    }
}

/// Calibration targets of an archived spectra run as its Python SDK held
/// them: the stored responses (scalars or rows) rounded to binary32, or the
/// row-ordinal bookkeeping target when the dataset has none, as in the Core
/// WASM archived-spectra route.
fn spectra_targets(
    value: Option<&Value>,
    rows: usize,
) -> Result<(Vec<f64>, usize, &'static str), String> {
    let Some(value) = value else {
        return Ok(((0..rows).map(|row| row as f64).collect(), 1, "row_ordinal"));
    };
    let entries = value
        .as_array()
        .filter(|entries| entries.len() == rows)
        .ok_or("expected one archived target per calibration row")?;
    let width = entries
        .first()
        .map_or(1, |entry| entry.as_array().map_or(1, Vec::len));
    let mut values = Vec::with_capacity(rows * width);
    for entry in entries {
        let row: Vec<&Value> = match entry.as_array() {
            Some(row) => row.iter().collect(),
            None => vec![entry],
        };
        if row.len() != width || width == 0 {
            return Err("ragged archived targets".into());
        }
        for value in row {
            let rounded = value.as_f64().map(|v| f64::from(v as f32));
            values.push(
                rounded
                    .filter(|v| v.is_finite())
                    .ok_or("invalid archived binary32 target")?,
            );
        }
    }
    Ok((values, width, "archived_binary32"))
}

/// Target-domain spectra of a paired calibration in the archived fit order:
/// `target_domain.source_sample_ids` names the calibration sample of each
/// target row. The pairing must be one-to-one, on the archived axis and unit,
/// with binary32 values.
fn paired_target(
    dataset: &Value,
    fit_ids: &[String],
    other_ids: &HashSet<&String>,
    width: usize,
) -> Result<Vec<f64>, String> {
    let (fit, eval, domain) = (
        &dataset["fit"],
        &dataset["evaluate"],
        &dataset["target_domain"],
    );
    let sources: Vec<String> =
        serde_json::from_value(domain["source_sample_ids"].clone()).map_err(|e| e.to_string())?;
    let targets: Vec<String> =
        serde_json::from_value(domain["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let rows: HashMap<&str, usize> = sources
        .iter()
        .enumerate()
        .map(|(row, id)| (id.as_str(), row))
        .collect();
    let distinct: HashSet<&String> = targets.iter().collect();
    let (x, cols) = matrix(&domain["x"], sources.len())?;
    if rows.len() != sources.len()
        || distinct.len() != targets.len()
        || targets.len() != sources.len()
        || sources.len() != fit_ids.len()
        || fit_ids.iter().any(|id| !rows.contains_key(id.as_str()))
        || !distinct.is_disjoint(other_ids)
        || cols != width
        || domain["axis"] != fit["axis"]
        || domain["axis"] != eval["axis"]
        || !domain["axis_unit"].is_string()
        || domain["axis_unit"] != fit["axis_unit"]
        || domain["axis_unit"] != eval["axis_unit"]
        || x.iter().any(|&v| f64::from(v as f32) != v)
    {
        return Err(
            "expected paired binary32 target spectra on the archived axis, \
            one per calibration sample ID"
                .into(),
        );
    }
    Ok(fit_ids
        .iter()
        .flat_map(|id| {
            let row = rows[id.as_str()];
            x[row * cols..(row + 1) * cols].iter().copied()
        })
        .collect())
}

/// A regressor qualifies when the loaded Methods manifest declares prediction.
fn regression_profile(method: &str) -> Result<Profile, String> {
    let info = roles::method_info(method).map_err(|e| e.to_string())?;
    if info.roles & roles::ROLE_REGRESSOR == 0 || info.capabilities & roles::CAP_PREDICT == 0 {
        return Err("the method is not a predicting regressor".into());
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
    spectra_matrix(value, id_count, false)
}

fn spectra_matrix(
    value: &Value,
    id_count: usize,
    allow_missing: bool,
) -> Result<(Vec<f64>, usize), String> {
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
                    .or_else(|| (allow_missing && entry.is_null()).then_some(f64::NAN))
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

fn matrix_ref(values: &[f64], rows: usize, cols: usize) -> Result<MatrixRef<'_>, String> {
    MatrixRef::row_major(values, rows, cols).map_err(|e| e.to_string())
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
    transform_rows(pipeline, x_eval, eval_rows, width, width, names)
}

/// The pipeline's own transform of the held-out rows: `width` input columns, `out_width` output columns.
fn transform_rows(
    pipeline: &N4mRolePipeline,
    x_eval: &[f64],
    eval_rows: usize,
    width: usize,
    out_width: usize,
    names: &[&str],
) -> Result<Vec<f64>, String> {
    let ctx = Context::new().map_err(|e| e.to_string())?;
    let x = MatrixRef::row_major(x_eval, eval_rows, width).map_err(|e| e.to_string())?;
    let out = pipeline
        .pipeline()
        .transform(&ctx, x, Some(names))
        .map_err(|e| e.to_string())?;
    if out.rows != eval_rows || out.cols != out_width || !out.data.iter().all(|v| v.is_finite()) {
        return Err(
            "the transform must retain the held-out rows and state the output width".into(),
        );
    }
    Ok(out.data)
}

/// The Methods library that this process uses, attested by Core.
struct Library {
    path: PathBuf,
    sha: String,
    identity: MethodsRuntimeAttestation,
    mapped_before_first_call: Vec<String>,
}

/// Attest the requested Methods library: linked, it is the image the loader
/// mapped before `main`; dynamic, Core loads a private snapshot of its bytes.
fn attach_library(library_path: &str, revision: &str) -> Result<Library, String> {
    let linked = METHODS_RUNTIME_LINKAGE == MethodsRuntimeLinkage::Linked;
    // Linked: the loader maps libn4m before main and nothing selects it later.
    // Dynamic: no libn4m is mapped until Core attests and loads the requested file.
    let mapped_before_first_call = mapped_libn4m()?;
    if env::var_os("N4M_LIBRARY_PATH").is_some() {
        return Err("N4M_LIBRARY_PATH must be unset: the library is the argument".into());
    }
    let path = Path::new(library_path)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let library_sha = sha(&fs::read(&path).map_err(|e| e.to_string())?);
    if linked {
        if mapped_before_first_call != [path.to_string_lossy()] {
            return Err("the executable is not linked to exactly the requested libn4m".into());
        }
        // Linked: attestation of the same file; nothing is loaded or copied.
        preflight_methods_archive_v2_library(&path, &library_sha).map_err(|e| e.to_string())?;
    } else {
        if !mapped_before_first_call.is_empty() {
            return Err("libn4m was mapped before Core selected it".into());
        }
        preflight_methods_archive_v2_library(&path, &library_sha).map_err(|e| e.to_string())?;
    }
    let identity = methods_runtime_attestation().map_err(|e| e.to_string())?;
    if identity.runtime.git_revision != revision {
        return Err("Methods revision differs from the requested revision".into());
    }
    Ok(Library {
        path,
        sha: library_sha,
        identity,
        mapped_before_first_call,
    })
}

/// Kernel receipt. Linked: exactly the requested file is the process's libn4m.
/// Dynamic: exactly one image is mapped and its bytes are the requested file's.
fn mapped_after_run(library: &Library) -> Result<Vec<String>, String> {
    let mapped_after_run = mapped_libn4m()?;
    let linked = METHODS_RUNTIME_LINKAGE == MethodsRuntimeLinkage::Linked;
    if linked && mapped_after_run != [library.path.to_string_lossy()] {
        return Err("the process mapped a libn4m other than the requested file".into());
    }
    if !linked {
        let [mapped] = mapped_after_run.as_slice() else {
            return Err("the process must map exactly one libn4m image".into());
        };
        if sha(&fs::read(mapped).map_err(|e| e.to_string())?) != library.sha {
            return Err("the mapped libn4m bytes differ from the requested file".into());
        }
    }
    Ok(mapped_after_run)
}

/// Print the native manifest of the attested library, which plans the
/// archived spectra cases with the rules of the Core WASM route.
fn manifest_report(library_path: &str, revision: &str) -> Result<(), String> {
    let library = attach_library(library_path, revision)?;
    let manifest: Value = serde_json::from_str(&roles::manifest_json().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let after_run = mapped_after_run(&library)?;
    println!(
        "{}",
        json!({
            "manifest": manifest,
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

/// Cold verification of a sealed named-axis or positional Rust receipt, by the profile its recipe names.
fn replay(sealed: &str, library_path: &str, revision: &str) -> Result<(), String> {
    let bytes = fs::read(sealed).map_err(|e| e.to_string())?;
    let package = open_n4a_bytes(&bytes, N4aMemoryBudget::default()).map_err(|e| e.to_string())?;
    let recipe: Value = serde_json::from_slice(
        package
            .member("recipe.json")
            .map(|view| view.bytes)
            .ok_or("missing qualification member")?,
    )
    .map_err(|e| e.to_string())?;
    if recipe["input_profile"] == positional::PROFILE {
        positional::replay(sealed, library_path, revision)
    } else {
        named_axis::replay(sealed, library_path, revision)
    }
}

fn main() -> Result<(), String> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--named-predictions") {
        let [_, request, library, revision] = args.as_slice() else {
            return Err("usage: --named-predictions REQUEST_JSON LIBN4M REVISION".into());
        };
        return named_prediction::run(request, library, revision);
    }
    if args.first().map(String::as_str) == Some("--manifest") {
        let [_, library_path, revision] = args.as_slice() else {
            return Err("usage: n4m-rust-pls-qualification --manifest LIBN4M REVISION".into());
        };
        return manifest_report(library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--retention") {
        let [_, case, library_path, revision] = args.as_slice() else {
            return Err(
                "usage: n4m-rust-pls-qualification --retention CASE_JSON LIBN4M REVISION".into(),
            );
        };
        return retention::run(case, library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--classification-recipe") {
        let [_, case, library_path, revision] = args.as_slice() else {
            return Err("usage: n4m-rust-pls-qualification --classification-recipe CASE_JSON LIBN4M REVISION".into());
        };
        return classification_recipe::run(case, library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--augmentation-recipe") {
        let [_, dataset, recipe, library_path, revision] = args.as_slice() else {
            return Err("usage: n4m-rust-pls-qualification --augmentation-recipe DATASET RECIPE LIBN4M REVISION".into());
        };
        return augmentation_recipe::run(dataset, recipe, library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--selector") {
        let [_, dataset, recipe, library_path, revision] = args.as_slice() else {
            return Err(
                "usage: n4m-rust-pls-qualification --selector DATASET RECIPE LIBN4M REVISION"
                    .into(),
            );
        };
        return selector::run(dataset, recipe, library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--row-inputs") {
        let [_, case, library_path, revision] = args.as_slice() else {
            return Err(
                "usage: n4m-rust-pls-qualification --row-inputs CASE_JSON LIBN4M REVISION".into(),
            );
        };
        return row_inputs::run(case, library_path, revision);
    }
    if args.first().map(String::as_str) == Some("--replay") {
        let [_, sealed, library_path, revision] = args.as_slice() else {
            return Err(
                "usage: n4m-rust-pls-qualification --replay SEALED_N4A LIBN4M REVISION".into(),
            );
        };
        return replay(sealed, library_path, revision);
    }
    // The named-axis and positional-output profiles are opt-in: without the flag, a method that
    // requires the axis fit input keeps its named fit-input refusal and a transform whose output
    // is not column aligned keeps its refusal.
    let (mut named_axis, mut positional) = (false, false);
    let mut variant = None;
    loop {
        match args.first().map(String::as_str) {
            Some("--named-axis") => named_axis = true,
            Some("--positional-outputs") => positional = true,
            Some("--fixture-build") => {
                if variant.is_some() || args.len() < 3 {
                    return Err("--fixture-build requires BUILD and PORTABLE_LIBRARY_SHA256".into());
                }
                variant = Some((args.remove(1), args.remove(1)));
            }
            _ => break,
        }
        args.remove(0);
    }
    let [input, library_path, revision, remaining @ ..] = args.as_slice() else {
        return Err(
            "usage: n4m-rust-pls-qualification [--named-axis] [--positional-outputs] SOURCE_N4A \
            LIBN4M REVISION [WEIGHT_REPLAY]"
                .into(),
        );
    };
    if remaining.len() > 1 {
        return Err("expected at most one weight replay".into());
    }
    let library = attach_library(library_path, revision)?;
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
    let recorded = &source_run["runtime"];
    let (library_digest, library_revision) = if recorded["sdk"] == "nirs4all.run" {
        (
            &recorded["methods_library_sha256"],
            &recorded["methods_revision"],
        )
    } else {
        (
            &recorded["native_library_sha256"],
            &recorded["library_revision"],
        )
    };
    let mut build_source = serde_json::Map::new();
    let build = if let Some((build, fixture_sha256)) = variant.as_ref() {
        if recorded["build_profile"].as_str().unwrap_or(PORTABLE_BUILD) != PORTABLE_BUILD
            || library_digest != fixture_sha256.as_str()
            || library_revision != revision.as_str()
            || fixture_sha256 == &library.sha
            || build == PORTABLE_BUILD
        {
            return Err(
                "the variant requires a matching portable fixture and a different loaded library"
                    .into(),
            );
        }
        build_source.insert("fixture_library_sha256".into(), json!(fixture_sha256));
        build
    } else {
        match recorded["build_profile"].as_str() {
            Some(build) => build,
            // An archived Python SDK spectra preview omits the build profile of its
            // portable run. Admit it only for the exact library bytes and revision
            // that the archive records.
            None if library_digest == library.sha.as_str()
                && library_revision == revision.as_str() =>
            {
                build_source.insert(
                    "build_profile_source".into(),
                    json!(
                        "absent from the source run; portable preview operand of the \
                    recorded native_library_sha256 and library_revision"
                    ),
                );
                PORTABLE_BUILD
            }
            None => return Err("missing build profile".into()),
        }
    };
    let role = if build == PORTABLE_BUILD {
        "binding"
    } else {
        "variant"
    };
    let source_role = if variant.is_some() { "binding" } else { role };
    if named_axis && required_fit_inputs(&manifest_entry(method)?)? == ["axis"] {
        if !remaining.is_empty() {
            return Err("the named-axis profile takes no weight replay".into());
        }
        let stored: Value =
            serde_json::from_slice(member("result.json")?).map_err(|e| e.to_string())?;
        let mut measured =
            named_axis::run(method, &dataset, &source_recipe, &source_run, &stored, source_role)?;
        measured.runtime_extra.extend(build_source);
        return report(Receipt {
            measured,
            build,
            role,
            revision,
            library: &library,
            archive: &archive,
            dataset_raw,
        });
    }
    if source_recipe["profile"] == CLASSIFICATION_PROFILE {
        let mut measured = classification_run(method, &dataset, &source_recipe, &source_run, role)?;
        measured.runtime_extra.extend(build_source);
        return report(Receipt {
            measured,
            build,
            role,
            revision,
            library: &library,
            archive: &archive,
            dataset_raw,
        });
    }
    if source_recipe["pipeline"]
        .as_array()
        .is_some_and(|steps| steps.len() == 2 && steps[1]["operator"] == SELECTION_OBSERVER)
    {
        let mut measured = selection_run(method, &dataset, &source_recipe, &source_run, role)?;
        measured.runtime_extra.extend(build_source);
        return report(Receipt {
            measured,
            build,
            role,
            revision,
            library: &library,
            archive: &archive,
            dataset_raw,
        });
    }
    let source_steps = source_recipe["pipeline"]
        .as_array()
        .ok_or("missing source pipeline")?;
    // An operand that captures spectra after one step tests that step's transform.
    let stored_result: Value =
        serde_json::from_slice(member("result.json")?).map_err(|e| e.to_string())?;
    let positional_kind = if positional {
        positional::stored_kind(&stored_result, &dataset["evaluate"]["sample_ids"])
    } else {
        None
    };
    let profile = if source_steps.len() == 2 && source_steps[1]["operator"] == SPECTRA_OBSERVER {
        Profile::Transform {
            basis: transform_profile(
                method,
                &source_steps[0],
                &dataset,
                positional_kind.is_some(),
            )?,
        }
    } else {
        regression_profile(method)?
    };
    // Position of the tested step in the Python SDK qualification recipe.
    let tested = match profile {
        Profile::Regression { .. } => (source_steps.len() == 2
            && source_steps[1]["operator"]
                .as_str()
                .is_some_and(|operator| operator.starts_with("n4m.roles."))
            && source_recipe.as_object().is_some_and(|recipe| {
                recipe
                    .keys()
                    .all(|key| REGRESSION_RECIPE_KEYS.contains(&key.as_str()))
            }))
        .then_some(1),
        Profile::Transform { .. } => (source_recipe["language"] == "Python"
            && source_recipe.as_object().is_some_and(|recipe| {
                recipe
                    .keys()
                    .all(|key| SPECTRA_RECIPE_KEYS.contains(&key.as_str()))
            }))
        .then_some(0),
    };
    let Some(tested) = tested else {
        return Err("unsupported source qualification profile".into());
    };
    // Python SDK transforms compute in binary64 unless the recipe says otherwise.
    let compute_dtype = match profile {
        Profile::Regression { .. } => source_recipe["compute_dtype"] == "float64",
        Profile::Transform { .. } => source_recipe
            .get("compute_dtype")
            .map_or(true, |dtype| dtype == "float64"),
    };
    if source_run["role"] != source_role || source_run["mode"] != "in-n4a" || !compute_dtype {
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
    let allow_missing = source_recipe["na_policy"] == "ignore";
    let (x_fit, width) = spectra_matrix(&fit["x"], fit_ids.len(), allow_missing)?;
    let (x_eval, eval_width) = spectra_matrix(&eval["x"], eval_ids.len(), allow_missing)?;
    if width != eval_width
        || fit["x_dtype"] != "float32"
        || eval["x_dtype"] != "float32"
        || x_fit
            .iter()
            .chain(&x_eval)
            .any(|&v| !v.is_nan() && f64::from(v as f32) != v)
    {
        return Err(
            "only the matched float32-storage, float64-estimator profile is supported".into(),
        );
    }
    let mut runtime_extra = build_source;
    // Preserve the effective numeric targets in the qualified Python SDK profile.
    let (y_fit, targets) = match profile {
        Profile::Regression { .. } => {
            let (mut y_fit, targets) = matrix(&fit["y"], fit_ids.len())?;
            for value in &mut y_fit {
                *value = f64::from(*value as f32);
            }
            (y_fit, targets)
        }
        Profile::Transform { basis } => {
            let (y_fit, targets, origin) = spectra_targets(fit.get("y"), fit_ids.len())?;
            runtime_extra.insert("calibration_target".into(), json!(origin));
            if basis != AxisBasis::PositionalOutput {
                runtime_extra.insert("spectra_axis_basis".into(), json!(basis.as_str()));
            }
            (y_fit, targets)
        }
    };
    let mut effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let mut shapes = json!({"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len(),targets],
        "x_eval":[eval_ids.len(),width]});
    let mut params = match profile {
        Profile::Regression { .. } => source_steps[tested]["params"].clone(),
        Profile::Transform { .. } => Value::Object(step_params(&source_steps[tested])?),
    };
    let params_object = params
        .as_object_mut()
        .ok_or("expected an estimator parameter mapping")?;
    let mut named = serde_json::Map::new();
    let mut fingerprints = serde_json::Map::new();
    let mut integer_fingerprints = serde_json::Map::new();
    let mut integer_input = |name: &str| -> Result<Option<Vec<i64>>, String> {
        let Some(value) = params_object.remove(name) else {
            return Ok(None);
        };
        let values: Vec<i64> = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        integer_fingerprints.insert(
            name.to_owned(),
            json!(sha(&values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>())),
        );
        named.insert(name.to_owned(), value);
        Ok(Some(values))
    };
    // Multiblock boundaries and feature groups are regression fit inputs; a
    // transform keeps every archived parameter.
    let (blocks, groups) = match profile {
        Profile::Regression { .. } => (integer_input("blocks")?, integer_input("feature_groups")?),
        Profile::Transform { .. } => (None, None),
    };
    let target = match profile {
        Profile::Transform {
            basis: AxisBasis::PairedTargetDomain,
        } => {
            let values = paired_target(&dataset, &fit_ids, &unique, width)?;
            effective["x_target"] = json!(raw_matrix(&values));
            shapes["x_target"] = json!([fit_ids.len(), width]);
            named.insert(
                "X_target".into(),
                json!("target_domain rows in fit.sample_ids order by source_sample_ids"),
            );
            Some((values, fit_ids.len()))
        }
        Profile::Transform { .. } => None,
        Profile::Regression { .. } => match dataset.get("target_domain") {
            Some(domain) => {
                let ids: Vec<String> = serde_json::from_value(domain["sample_ids"].clone())
                    .map_err(|e| e.to_string())?;
                let target_ids: HashSet<_> = ids.iter().collect();
                if target_ids.len() != ids.len() || !target_ids.is_disjoint(&unique) {
                    return Err(
                        "target-domain calibration IDs overlap another partition or repeat".into(),
                    );
                }
                let (values, target_width) = matrix(&domain["x"], ids.len())?;
                if target_width != width {
                    return Err("target-domain calibration width differs from the fit input".into());
                }
                fingerprints.insert("X_target".into(), json!(raw_matrix(&values)));
                named.insert("X_target".into(), json!("target_domain"));
                Some((values, ids.len()))
            }
            None => None,
        },
    };
    let weights = if let [path] = remaining {
        let document: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let weights: Vec<f64> =
            serde_json::from_value(document["weights"].clone()).map_err(|e| e.to_string())?;
        let digest = raw_matrix(&weights);
        let attestation = document["attestation"].clone();
        if source_recipe.get("fit_influence").is_none()
            || attestation["archive_sha256"] != sha(&archive)
            || attestation["sample_weight_sha256"] != digest
        {
            return Err("sample weights do not attest the archived final fit".into());
        }
        fingerprints.insert("sample_weight".into(), json!(digest));
        named.insert("sample_weight".into(), json!(weights));
        Some((weights, attestation))
    } else if source_recipe.get("fit_influence").is_some() {
        return Err("weighted qualification requires a fresh Python refit receipt".into());
    } else {
        None
    };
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
    let mut inputs = FitInputs::new(matrix_ref(&x_fit, fit_ids.len(), width)?).y(matrix_ref(
        &y_fit,
        fit_ids.len(),
        targets,
    )?);
    if let Some(blocks) = &blocks {
        inputs = inputs.blocks(blocks);
    }
    if let Some(groups) = &groups {
        inputs = inputs.feature_groups(groups);
    }
    if let Some((values, rows)) = &target {
        inputs = inputs.x_target(matrix_ref(values, *rows, width)?);
    }
    if let Some((values, _)) = &weights {
        inputs = inputs.sample_weight(values);
    }
    let fitted = N4mRolePipeline::fit_recipe_with_inputs(&owner_recipe, &inputs, Some(&names))?;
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
        Profile::Transform {
            basis: AxisBasis::PositionalOutput,
        } => {
            let kind = positional_kind
                .as_deref()
                .ok_or("the positional profile needs one archived positional output")?;
            let held_out = positional::transform(&fitted, method, &x_eval, rows, width, &names)?;
            let stored = &stored_result["outputs"][0];
            if stored["shape"] != json!([rows, held_out.width]) {
                return Err("the owner states another output width than the archive".into());
            }
            // Methods marks a fitted step whose state embeds calibration rows;
            // only those export them, in memory.
            let retains = fitted
                .pipeline()
                .steps()
                .map_err(|e| e.to_string())?
                .iter()
                .any(|step| step.contains_training_rows);
            let restored = N4mRolePipeline::from_json(&fitted.to_json(retains)?)?;
            if positional::transform(&restored, method, &x_eval, rows, width, &names)?.values
                != held_out.values
            {
                return Err("Core restored state changed the ordered rows".into());
            }
            runtime_extra.insert("owner_output_width".into(), json!(held_out.width));
            (retains, positional::output(kind, &eval_ids, &held_out))
        }
        Profile::Transform { .. } => {
            let steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
            let aligned = |step: &roles::RoleStepInfo| {
                step.method_id == method
                    && step.role == roles::ROLE_TRANSFORMER
                    && step.n_features_in == width
                    && step.n_features_out == width
            };
            if steps.len() != 2 || !aligned(&steps[0]) || steps[1].role != roles::ROLE_REGRESSOR {
                return Err("the same-axis profile requires one column-aligned transformer".into());
            }
            let axis = eval["axis"].as_array().ok_or("missing evaluation axis")?;
            if axis.len() != width
                || fit["axis"] != eval["axis"]
                || !axis
                    .iter()
                    .all(|value| value.as_f64().is_some_and(f64::is_finite))
                || !eval["axis_unit"].is_string()
                || fit["axis_unit"] != eval["axis_unit"]
            {
                return Err("fit and evaluation spectra must share one feature axis".into());
            }
            // The archived operand is the held-out spectra on that axis.
            let source_result: Value =
                serde_json::from_slice(member("result.json")?).map_err(|e| e.to_string())?;
            let stored = source_result["outputs"]
                .as_array()
                .filter(|outputs| outputs.len() == 1)
                .map(|outputs| &outputs[0])
                .ok_or("the source run must record one output")?;
            if stored["name"] != "spectra"
                || stored.get("partition").is_some()
                || stored
                    .get("input_partition")
                    .is_some_and(|partition| partition != "evaluate")
                || stored["sample_ids"] != eval["sample_ids"]
                || stored["axis"] != eval["axis"]
                || stored["axis_unit"] != eval["axis_unit"]
            {
                return Err(
                    "the source run did not record held-out spectra on the input axis".into(),
                );
            }
            // Methods marks a fitted step whose state embeds calibration rows;
            // only those export them, in memory.
            let retains = steps.iter().any(|step| step.contains_training_rows);
            let spectra = transform(&fitted, &x_eval, rows, width, &names)?;
            let restored = N4mRolePipeline::from_json(&fitted.to_json(retains)?)?;
            if transform(&restored, &x_eval, rows, width, &names)? != spectra {
                return Err("Core restored state changed the ordered spectra".into());
            }
            let values: Vec<_> = spectra.chunks_exact(width).map(<[f64]>::to_vec).collect();
            (
                retains,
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
            fit_inputs: named,
            fit_input_fingerprints: fingerprints,
            integer_fit_input_fingerprints: integer_fingerprints,
            weight_replay: weights.map(|(_, attestation)| attestation),
            outputs: vec![output],
            effective,
            shapes,
            fitted_envelope_sha256: sha(fitted_state.as_bytes()),
            retains_rows,
            execution_api,
            scope,
            runtime_extra,
            input_profile: positional_kind.as_ref().map(|_| positional::PROFILE),
            output_kind: positional_kind,
        },
        build,
        role,
        revision,
        library: &library,
        archive: &archive,
        dataset_raw,
    })
}

/// The route-specific part of a Rust Core measurement.
struct Measured {
    recipe_steps: Vec<Value>,
    fit_inputs: serde_json::Map<String, Value>,
    fit_input_fingerprints: serde_json::Map<String, Value>,
    integer_fit_input_fingerprints: serde_json::Map<String, Value>,
    weight_replay: Option<Value>,
    outputs: Vec<Value>,
    effective: Value,
    shapes: Value,
    fitted_envelope_sha256: String,
    retains_rows: bool,
    execution_api: &'static str,
    scope: &'static str,
    /// Route-specific runtime facts, such as the spectra axis basis.
    runtime_extra: serde_json::Map<String, Value>,
    /// The recipe's input profile when it is not the default of its route.
    input_profile: Option<&'static str>,
    /// The kind of the archived positional output that the run reproduces.
    output_kind: Option<String>,
}

/// A measurement with the identities of its source archive and Methods library.
struct Receipt<'a> {
    measured: Measured,
    build: &'a str,
    role: &'a str,
    revision: &'a str,
    library: &'a Library,
    archive: &'a [u8],
    dataset_raw: &'a [u8],
}

fn report(receipt: Receipt) -> Result<(), String> {
    let Receipt {
        measured,
        build,
        role,
        revision,
        library,
        archive,
        dataset_raw,
    } = receipt;
    let mapped_after_run = mapped_after_run(library)?;
    let (identity, library_sha) = (&library.identity, &library.sha);
    let mapped_before_first_call = &library.mapped_before_first_call;
    let mode = METHODS_RUNTIME_LINKAGE.as_str();
    let mut raw = json!({
        "id": format!("rust-core-{mode}-{build}"),
        "role": role,
        "mode": "in-n4a",
        "recipe": { "language":"Rust", "engine":"nirs4all-core-role-pipeline",
            "compute_dtype":"float64", "pipeline": measured.recipe_steps },
        "runtime": {
            "execution_api": measured.execution_api,
            "core_archive_api": "nirs4all::n4a::open_n4a_bytes",
            "core_version": env!("N4A_CORE_VERSION"), "core_revision": CORE_REVISION,
            "core_feature": format!("methods-{mode}"),
            "methods_crate_version":env!("N4M_CRATE_VERSION"),
            "methods_binding_linkage":mode,
            "runtime_attestation": identity,
            "loaded_libn4m":{"source":"/proc/self/maps",
                "before_first_call":mapped_before_first_call,"after_run":mapped_after_run},
            "methods_runtime_abi": identity.runtime.abi_version,
            "library_revision":revision, "native_library_sha256":library_sha, "build_profile":build,
            "fitted_state_training_rows_exported_in_memory": measured.retains_rows,
            "native_version":identity.runtime.version, "build_info":identity.runtime.build_info,
            "input_archive_sha256":sha(archive), "dataset_sha256":sha(dataset_raw),
            "effective_input_raw_f64le_sha256":measured.effective,
            "effective_input_shapes":measured.shapes,
            "fitted_envelope_sha256":measured.fitted_envelope_sha256, "fitted_state_replay_exact":true,
            "scope":measured.scope,
        },
        "outputs":measured.outputs,
    });
    if let Some(profile) = measured.input_profile {
        raw["recipe"]["input_profile"] = json!(profile);
    }
    if let Some(kind) = measured.output_kind {
        raw["recipe"]["output_kind"] = json!(kind);
    }
    if !measured.fit_inputs.is_empty() {
        raw["recipe"]["fit_inputs"] = json!(measured.fit_inputs);
    }
    if !measured.fit_input_fingerprints.is_empty() {
        raw["runtime"]["fit_input_raw_f64le_sha256"] = json!(measured.fit_input_fingerprints);
    }
    if !measured.integer_fit_input_fingerprints.is_empty() {
        raw["runtime"]["fit_input_raw_i64le_sha256"] =
            json!(measured.integer_fit_input_fingerprints);
    }
    if let Some(replay) = measured.weight_replay {
        raw["runtime"]["weight_refit_replay"] = replay;
    }
    for (key, value) in measured.runtime_extra {
        if raw["runtime"].get(&key).is_some() {
            return Err(format!("runtime field {key} is already recorded"));
        }
        raw["runtime"][key] = value;
    }
    println!("{raw}");
    Ok(())
}

/// Methods role that runs one operation of a Method id that groups several: (method id, archived operator, role id).
/// `benchmarks/cross_binding/method_operations.py` declares the operations; a test pins this table to it.
const OPERATION_ROLES: &[(&str, &str, &str)] = &[(
    "selection.interval",
    "n4m.feature_selection.Selector(interval_select)",
    "selection.interval_select",
)];

/// The Methods role id of an archived step: that of the operation whose exact operator it is, else the Method id.
fn operation_role<'a>(method: &'a str, step: &Value) -> &'a str {
    OPERATION_ROLES
        .iter()
        .find(|(id, operator, _)| *id == method && step["operator"] == *operator)
        .map_or(method, |(_, _, role)| role)
}

/// Fit the owner selector of a Python SDK selection operand, then a terminal ridge, on the archived
/// calibration rows. The selected columns come from the N4ME state of the fitted selector step in native
/// order; the held-out spectra are the fitted pipeline's transform and the predictions its terminal learner's.
/// A selector that declares the `fold_ids` fit input receives the archived calibration fold vector.
fn selection_run(
    method: &str,
    dataset: &Value,
    source_recipe: &Value,
    source_run: &Value,
    role: &str,
) -> Result<Measured, String> {
    let steps = source_recipe["pipeline"]
        .as_array()
        .ok_or("missing source pipeline")?;
    if steps.len() != 2
        || steps[0]["method"] != method
        || steps[0]["operand"] != "binding"
        || source_run["role"] != role
        || source_run["mode"] != "in-n4a"
    {
        return Err("unsupported source selection profile".into());
    }
    let role_id = operation_role(method, &steps[0]);
    let entry = manifest_entry(role_id)?;
    if !listed(&entry, "roles", "selector") {
        return Err(format!("{role_id} is not a Methods selector role"));
    }
    let params = steps[0]["params"].clone();
    let fit = &dataset["fit"];
    let eval = &dataset["evaluate"];
    let fit_ids: Vec<String> =
        serde_json::from_value(fit["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let eval_ids: Vec<String> =
        serde_json::from_value(eval["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let unique: HashSet<_> = fit_ids.iter().chain(eval_ids.iter()).collect();
    if unique.len() != fit_ids.len() + eval_ids.len() {
        return Err("fit and evaluation sample identities must be distinct".into());
    }
    let (x_fit, width) = matrix(&fit["x"], fit_ids.len())?;
    let (x_eval, eval_width) = matrix(&eval["x"], eval_ids.len())?;
    let (y_fit, targets) = matrix(&fit["y"], fit_ids.len())?;
    if width != eval_width
        || targets != 1
        || x_fit
            .iter()
            .chain(&x_eval)
            .any(|&v| f64::from(v as f32) != v)
    {
        return Err("only binary32-stored spectra and one target are supported".into());
    }
    let declared = entry["inputs"]["fold_ids"]
        .as_str()
        .is_some_and(|need| need != "none");
    let folds: Option<Vec<i64>> = match fit.get("fold_ids") {
        Some(value) if declared => {
            Some(serde_json::from_value(value.clone()).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    if folds.as_ref().is_some_and(|ids| ids.len() != fit_ids.len()) {
        return Err("expected one fold ID per calibration row".into());
    }
    let terminal = json!({"alpha":0.125,"center_x":true,"center_y":true,"scale_x":false});
    let owner_steps = vec![
        json!({"class":format!("n4m:{role_id}"),"params":params}),
        json!({"class":format!("n4m:{TRANSFORM_TERMINAL}"),"params":terminal}),
    ];
    let recipe_steps = vec![
        json!({"id":"tested","operator":format!("n4m:{role_id}"),"params":params}),
        json!({"id":"terminal","operator":format!("n4m:{TRANSFORM_TERMINAL}"),"params":terminal}),
    ];
    let owner_recipe = json!({ "pipeline": owner_steps });
    let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
    let mut inputs = FitInputs::new(matrix_ref(&x_fit, fit_ids.len(), width)?).y(matrix_ref(
        &y_fit,
        fit_ids.len(),
        1,
    )?);
    if let Some(ids) = &folds {
        inputs = inputs.fold_ids(ids);
    }
    let fitted = N4mRolePipeline::fit_recipe_with_inputs(&owner_recipe, &inputs, Some(&names))?;
    let rows = eval_ids.len();
    let ctx = Context::new().map_err(|e| e.to_string())?;
    let observe =
        |pipeline: &N4mRolePipeline| -> Result<(Vec<i64>, Vec<u8>, Vec<f64>, Vec<f64>), String> {
            let info = pipeline.pipeline().steps().map_err(|e| e.to_string())?;
            if info.len() != 2
                || info[0].method_id != role_id
                || info[0].role != roles::ROLE_SELECTOR
                || info[1].role != roles::ROLE_REGRESSOR
            {
                return Err("expected one fitted selector followed by one regressor".into());
            }
            let states = pipeline
                .pipeline()
                .export_states(&ctx, false)
                .map_err(|e| e.to_string())?;
            let state = states
                .first()
                .ok_or("the fitted pipeline exports no selector state")?
                .clone();
            let selector = roles::Estimator::from_n4me(&ctx, &state).map_err(|e| e.to_string())?;
            let order = selector.selected_indices().map_err(|e| e.to_string())?;
            let x = matrix_ref(&x_eval, rows, width)?;
            let out = pipeline
                .pipeline()
                .transform(&ctx, x, Some(&names))
                .map_err(|e| e.to_string())?;
            if out.rows != rows
                || out.cols != order.len()
                || !out.data.iter().all(|v| v.is_finite())
            {
                return Err(
                    "the selector must project the held-out rows onto its selected columns".into(),
                );
            }
            let predicted = predict(pipeline, &x_eval, rows, 1, &names)?;
            Ok((order, state, out.data, predicted))
        };
    let observed = observe(&fitted)?;
    let fitted_state = fitted.to_json(false)?;
    let restored = N4mRolePipeline::from_json(&fitted_state)?;
    let exact = observe(&restored)? == observed;
    if !exact {
        return Err("Core restored state changed the selection, spectra or predictions".into());
    }
    let (order, state, spectra, predicted) = observed;
    let mut effective = json!({
        "x_train": raw_matrix(&x_fit), "y_train": raw_matrix(&y_fit), "x_eval": raw_matrix(&x_eval),
    });
    let mut shapes = json!({
        "x_train":[fit_ids.len(),width],"y_train":[fit_ids.len(),1],"x_eval":[rows,width],
    });
    let mut named = serde_json::Map::new();
    if let Some(ids) = &folds {
        let as_f64: Vec<f64> = ids.iter().map(|&id| id as f64).collect();
        effective["fold_ids"] = json!(raw_matrix(&as_f64));
        shapes["fold_ids"] = json!([ids.len()]);
        named.insert("fold_ids".into(), json!("archived_calibration_fold_vector"));
    }
    let values: Vec<_> = spectra
        .chunks_exact(order.len())
        .map(<[f64]>::to_vec)
        .collect();
    let mut runtime_extra = serde_json::Map::new();
    runtime_extra.insert(
        "selection_reader".into(),
        json!("n4m::roles::Estimator::from_n4me on the exported N4ME selector state (Rust binding, same Methods library)"),
    );
    Ok(Measured {
        recipe_steps,
        fit_inputs: named,
        fit_input_fingerprints: Default::default(),
        integer_fit_input_fingerprints: Default::default(),
        weight_replay: None,
        outputs: vec![json!({
            "name":"selection-observation","sample_ids":eval_ids,"selection_order":order,
            "selector_state_sha256":sha(&state),"shape":[rows,order.len()],"values":values,
            "prediction":predicted,
        })],
        effective,
        shapes,
        fitted_envelope_sha256: sha(fitted_state.as_bytes()),
        retains_rows: false,
        execution_api: "nirs4all::N4mRolePipeline::fit_recipe_with_inputs(fold_ids)/pipeline().transform/export_states+Estimator::selected_indices",
        scope: "calibration fit, selected columns and ordered held-out spectra and predictions",
        runtime_extra,
        input_profile: None,
            output_kind: None,
    })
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
        fit_inputs: Default::default(),
        fit_input_fingerprints: Default::default(),
        integer_fit_input_fingerprints: Default::default(),
        weight_replay: None,
        outputs,
        effective,
        shapes: json!({"x_train":[fit_ids.len(),width],"y_train":[fit_ids.len()],"x_eval":[rows,width]}),
        fitted_envelope_sha256: sha(fitted_state.as_bytes()),
        retains_rows: false,
        execution_api: "nirs4all::N4mRolePipeline::fit_recipe/predict+pipeline().decision_function/predict_proba",
        scope: "full calibration fit and ordered held-out classification",
        runtime_extra: Default::default(),
        input_profile: None,
            output_kind: None,
    })
}
