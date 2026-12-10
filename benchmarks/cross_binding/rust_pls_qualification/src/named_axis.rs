// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Strict archived named-axis profile (`--named-axis`): a method whose only
//! extra required fit input is `axis` is fitted on the archived spectra with
//! their declared axis and unit through Core's typed spectra API, and the
//! output axis and unit are those that its fitted Methods state publishes.
use std::{collections::HashSet, fs};

use n4m::roles;
use nirs4all::{
    n4a::{open_n4a_bytes, N4aMemoryBudget},
    N4mRolePipeline, RoleTarget, Spectra, SpectralAxisBasis, TransformedSpectra,
    METHODS_RUNTIME_LINKAGE,
};
use serde_json::{json, Value};

use crate::{
    attach_library, listed, manifest_entry, mapped_after_run, matrix, numbers, raw_matrix,
    required_fit_inputs, sha, spectra_targets, step_params, Measured, CORE_REVISION,
    PAIRED_CONTROLLER, SPECTRA_OBSERVER, SPECTRA_RECIPE_KEYS, TRANSFORM_TERMINAL,
};

const NAMED_AXIS_PROFILE: &str = "archived-python-sdk-named-axis-spectra-v1";
const NAMED_AXIS_API: &str = "nirs4all::N4mRolePipeline::fit_spectra/transform_spectra";
const NAMED_AXIS_FIT_INPUT: &str = "dataset fit.axis, declared in fit.axis_unit";
// Methods-backed SDK operators of the Python qualification harness; each
// forwards its archived parameters unchanged to the Methods role of the method.
const SDK_WRAPPERS: [(&str, &str); 2] = [
    ("MethodsSdkResampler", "preprocessing.resampling.resampler"),
    (
        "MethodsSdkSplice",
        "preprocessing.signal_conversion.splice_correction",
    ),
];
const TRANSFORM_SCOPE: &str = "calibration fit and ordered held-out spectra";

/// Typed spectra of one archived partition: unique sample IDs, binary32
/// values held in binary64, one axis value per column and the declared unit.
/// Core's typed API checks IDs, finiteness and shape again.
pub(super) fn archived_spectra(part: &Value) -> Result<Spectra, String> {
    let sample_ids: Vec<String> =
        serde_json::from_value(part["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let (values, width) = matrix(&part["x"], sample_ids.len())?;
    let axis = numbers(part.get("axis")).ok_or("expected a numeric spectral axis")?;
    let unit = part["axis_unit"]
        .as_str()
        .filter(|unit| !unit.is_empty())
        .ok_or("expected a declared axis unit")?;
    if axis.len() != width
        || part.get("x_dtype").is_some_and(|dtype| dtype != "float32")
        || values.iter().any(|&v| f64::from(v as f32) != v)
    {
        return Err("expected binary32 spectra with one axis value per column".into());
    }
    Ok(Spectra {
        sample_ids,
        values,
        axis,
        axis_unit: unit.to_owned(),
    })
}

/// The axis provenance that Core reports for each transform step.
fn axis_steps_json(out: &TransformedSpectra) -> Value {
    Value::Array(
        out.axis_steps
            .iter()
            .map(|step| {
                json!({"step": step.step, "method_id": step.method_id,
                    "basis": match step.basis {
                        SpectralAxisBasis::ColumnAligned => "column_aligned",
                        SpectralAxisBasis::OwnerFitResult => "owner_fit_result",
                    },
                    "fit_axis_verified": step.fit_axis_verified})
            })
            .collect(),
    )
}

/// The named-axis Core role recipe: the owner method with its archived
/// parameters and the terminal learner of the Core WASM transform route.
fn named_axis_steps(method: &str, params: &Value) -> (Value, Vec<Value>) {
    let terminal = json!({"alpha":0.125,"center_x":true,"center_y":true,"scale_x":false});
    let owner = json!({"pipeline": [
        {"class": format!("n4m:{method}"), "params": params},
        {"class": format!("n4m:{TRANSFORM_TERMINAL}"), "params": terminal},
    ]});
    let steps = vec![
        json!({"id":"transform","operator":format!("n4m:{method}"),"params":params}),
        json!({"id":"terminal","operator":format!("n4m:{TRANSFORM_TERMINAL}"),"params":terminal}),
    ];
    (owner, steps)
}

/// Inputs of a strict archived named-axis case, with their binary64 digests.
struct NamedAxisInputs {
    fit: Spectra,
    eval: Spectra,
    y_fit: Vec<f64>,
    targets: usize,
    origin: &'static str,
}

impl NamedAxisInputs {
    /// One declared axis and unit shared by the calibration and held-out
    /// rows, binary32 spectra, unique disjoint sample IDs, no other partition.
    fn read(dataset: &Value) -> Result<Self, String> {
        let mut partitions: Vec<&str> = dataset
            .as_object()
            .ok_or("expected a dataset mapping")?
            .keys()
            .map(String::as_str)
            .collect();
        partitions.sort_unstable();
        if partitions != ["evaluate", "fit"] {
            return Err(
                "the named-axis profile needs exactly the fit and evaluate partitions".into(),
            );
        }
        let fit = archived_spectra(&dataset["fit"])?;
        let eval = archived_spectra(&dataset["evaluate"])?;
        let unique: HashSet<_> = fit.sample_ids.iter().chain(&eval.sample_ids).collect();
        if fit.axis != eval.axis
            || fit.axis_unit != eval.axis_unit
            || unique.len() != fit.rows() + eval.rows()
        {
            return Err(
                "calibration and held-out spectra must share one declared axis and unit, \
                with unique disjoint sample IDs"
                    .into(),
            );
        }
        let (y_fit, targets, origin) = spectra_targets(dataset["fit"].get("y"), fit.rows())?;
        Ok(Self {
            fit,
            eval,
            y_fit,
            targets,
            origin,
        })
    }

    fn digests(&self) -> (Value, Value) {
        let (rows, width) = (self.fit.rows(), self.fit.cols());
        (
            json!({"x_train": raw_matrix(&self.fit.values), "y_train": raw_matrix(&self.y_fit),
                "x_eval": raw_matrix(&self.eval.values), "axis": raw_matrix(&self.fit.axis)}),
            json!({"x_train": [rows, width], "y_train": [rows, self.targets],
                "x_eval": [self.eval.rows(), width], "axis": [width]}),
        )
    }

    /// Fit the recipe on the calibration spectra and transform the held-out
    /// spectra; the output axis and unit come from the fitted Methods state.
    fn run(
        &self,
        method: &str,
        owner: &Value,
    ) -> Result<(N4mRolePipeline, TransformedSpectra), String> {
        let width = self.fit.cols();
        let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
        let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
        let target = RoleTarget::Values {
            data: self.y_fit.clone(),
            cols: self.targets,
        };
        let fitted = N4mRolePipeline::fit_spectra(owner, &self.fit, &target, Some(&names))?;
        let steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
        if steps.len() != 2
            || steps[0].method_id != method
            || steps[0].role != roles::ROLE_TRANSFORMER
            || steps[0].n_features_in != width
            || steps[1].role != roles::ROLE_REGRESSOR
        {
            return Err(
                "the named-axis profile requires one owner transformer and the terminal learner"
                    .into(),
            );
        }
        let out = fitted.transform_spectra(&self.eval, Some(&names))?;
        let verified = matches!(out.axis_steps.as_slice(),
            [step] if step.step == 0 && step.method_id == method && step.fit_axis_verified);
        if !verified
            || out.spectra.sample_ids != self.eval.sample_ids
            || !out.spectra.values.iter().all(|v| v.is_finite())
        {
            return Err("Core did not verify the fitted axis of the owner transform".into());
        }
        Ok((fitted, out))
    }
}

fn spectra_output(out: &TransformedSpectra) -> Value {
    let spectra = &out.spectra;
    let values: Vec<_> = spectra
        .values
        .chunks_exact(spectra.cols())
        .map(<[f64]>::to_vec)
        .collect();
    json!({"name":"spectra","sample_ids":spectra.sample_ids,"axis":spectra.axis,
        "axis_unit":spectra.axis_unit,"shape":[spectra.rows(),spectra.cols()],"values":values})
}

/// Fit an archived Python SDK spectra case of a method whose only extra
/// required fit input is `axis` through Core's typed spectra API.
pub(crate) fn run(
    method: &str,
    dataset: &Value,
    source_recipe: &Value,
    source_run: &Value,
    stored: &Value,
    role: &str,
) -> Result<Measured, String> {
    let entry = manifest_entry(method)?;
    let steps = source_recipe["pipeline"]
        .as_array()
        .ok_or("missing source pipeline")?;
    let [step, observer] = steps.as_slice() else {
        return Err("the named-axis profile needs one owner step and the spectra observer".into());
    };
    let operator = step["operator"].as_str().unwrap_or_default();
    let wrapped = SDK_WRAPPERS
        .iter()
        .any(|(name, id)| *name == operator && *id == method);
    if !(wrapped || operator.starts_with("n4m.roles."))
        || step
            .get("method")
            .is_some_and(|recorded| recorded != method)
        || step["controller"] == PAIRED_CONTROLLER
        || observer["operator"] != SPECTRA_OBSERVER
        || !listed(&entry, "roles", "transformer")
        || !listed(&entry, "capabilities", "transform")
        || required_fit_inputs(&entry)? != ["axis"]
    {
        return Err("the source step is not one Methods transformer of the axis fit input".into());
    }
    let keys_match = source_recipe.as_object().is_some_and(|recipe| {
        recipe
            .keys()
            .all(|key| SPECTRA_RECIPE_KEYS.contains(&key.as_str()))
    });
    if !keys_match
        || source_recipe["language"] != "Python"
        || source_recipe
            .get("compute_dtype")
            .is_some_and(|dtype| dtype != "float64")
        || source_run["role"] != role
        || source_run["mode"] != "in-n4a"
    {
        return Err("unsupported source qualification profile".into());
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
    let inputs = NamedAxisInputs::read(dataset)?;
    let output = stored["outputs"]
        .as_array()
        .filter(|outputs| outputs.len() == 1)
        .map(|outputs| &outputs[0])
        .ok_or("the source run must record one output")?;
    if output["name"] != "spectra"
        || output.get("partition").is_some()
        || output
            .get("input_partition")
            .is_some_and(|partition| partition != "evaluate")
        || output["sample_ids"] != dataset["evaluate"]["sample_ids"]
    {
        return Err("the source run did not record held-out spectra".into());
    }
    let params = Value::Object(params);
    let (owner, recipe_steps) = named_axis_steps(method, &params);
    let (fitted, out) = inputs.run(method, &owner)?;
    // Exact replay of the transform from the fitted envelope, restored in
    // memory: after a restore the units must be the ones Methods recorded.
    let pipeline_steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
    let retains = pipeline_steps
        .iter()
        .any(|step| step.contains_training_rows);
    let envelope = fitted.to_json(retains)?;
    let width = inputs.fit.cols();
    let feature_ids: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = feature_ids.iter().map(String::as_str).collect();
    let restored =
        N4mRolePipeline::from_json(&envelope)?.transform_spectra(&inputs.eval, Some(&names))?;
    if restored != out {
        return Err("Core restored state changed the ordered spectra, axis or unit".into());
    }
    let (effective, shapes) = inputs.digests();
    let mut runtime_extra = serde_json::Map::new();
    runtime_extra.insert("calibration_target".into(), json!(inputs.origin));
    runtime_extra.insert("axis_steps".into(), axis_steps_json(&out));
    let mut fit_inputs = serde_json::Map::new();
    fit_inputs.insert("axis".into(), json!(NAMED_AXIS_FIT_INPUT));
    Ok(Measured {
        recipe_steps,
        fit_inputs,
        fit_input_fingerprints: Default::default(),
        integer_fit_input_fingerprints: Default::default(),
        weight_replay: None,
        outputs: vec![spectra_output(&out)],
        effective,
        shapes,
        fitted_envelope_sha256: sha(envelope.as_bytes()),
        retains_rows: retains,
        execution_api: NAMED_AXIS_API,
        scope: TRANSFORM_SCOPE,
        runtime_extra,
        input_profile: Some(NAMED_AXIS_PROFILE),
        output_kind: None,
    })
}

/// Cold verification of a sealed named-axis Rust receipt, in a fresh
/// process: the stored recipe is refitted on the stored dataset (same
/// declared axis and unit) with the Methods library and revision that the
/// receipt records, and the held-out spectra, axis, unit and axis provenance
/// must equal the stored result exactly. The archive holds no fitted state.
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
    if run["mode"] != "in-n4a"
        || recipe["language"] != "Rust"
        || recipe["engine"] != "nirs4all-core-role-pipeline"
        || recipe["input_profile"] != NAMED_AXIS_PROFILE
        || recipe["fit_inputs"] != json!({"axis": NAMED_AXIS_FIT_INPUT})
        || runtime["execution_api"] != NAMED_AXIS_API
        || runtime["native_library_sha256"] != library.sha.as_str()
        || runtime["library_revision"] != revision
        || runtime["dataset_sha256"] != sha(dataset_raw).as_str()
    {
        return Err(
            "not a sealed named-axis Rust receipt of this Methods library and dataset".into(),
        );
    }
    let steps = recipe["pipeline"].as_array().ok_or("missing pipeline")?;
    let [transform, _] = steps.as_slice() else {
        return Err("expected the owner transform and the terminal learner".into());
    };
    let (owner, expected_steps) = named_axis_steps(method, &transform["params"]);
    if *steps != expected_steps {
        return Err("the sealed recipe is not the named-axis Core role recipe".into());
    }
    let inputs = NamedAxisInputs::read(&dataset)?;
    let (effective, shapes) = inputs.digests();
    if runtime["effective_input_raw_f64le_sha256"] != effective
        || runtime["effective_input_shapes"] != shapes
        || runtime["calibration_target"] != inputs.origin
    {
        return Err("the stored dataset does not give the recorded effective inputs".into());
    }
    let (fitted, out) = inputs.run(method, &owner)?;
    let pipeline_steps = fitted.pipeline().steps().map_err(|e| e.to_string())?;
    let retains = pipeline_steps
        .iter()
        .any(|step| step.contains_training_rows);
    let envelope_equal =
        runtime["fitted_envelope_sha256"] == sha(fitted.to_json(retains)?.as_bytes()).as_str();
    let stored = result["outputs"]
        .as_array()
        .filter(|outputs| outputs.len() == 1)
        .map(|outputs| &outputs[0])
        .ok_or("the sealed run must record one output")?;
    let fresh = spectra_output(&out);
    let stored_values: Option<Vec<f64>> = stored["values"].as_array().map(|rows| {
        rows.iter()
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_f64)
            .collect()
    });
    let values_bits = stored_values.is_some_and(|values| {
        values.len() == out.spectra.values.len()
            && values
                .iter()
                .zip(&out.spectra.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    let axis_bits = numbers(stored.get("axis")).is_some_and(|axis| {
        axis.len() == out.spectra.axis.len()
            && axis
                .iter()
                .zip(&out.spectra.axis)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    let checks = json!({
        "values_bit_exact": values_bits,
        "axis_bit_exact": axis_bits,
        "axis_unit_equal": stored["axis_unit"] == fresh["axis_unit"],
        "sample_ids_equal": stored["sample_ids"] == fresh["sample_ids"],
        "shape_equal": stored["shape"] == fresh["shape"],
        "output_record_equal": *stored == fresh,
        "axis_steps_equal": runtime["axis_steps"] == axis_steps_json(&out),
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
            "method": method, "scenario": run["scenario"], "execution_api": NAMED_AXIS_API,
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
