// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Fits and transforms matched spectral cases through the Rust binding's generic estimator role
//! (`roles::Estimator`) on the libn4m selected by this build's linkage. Nothing here is specific
//! to a method: the method id, its typed parameters and its fit inputs come from the request.
//!
//! Usage: `n4m-rust-direct-spectral REQUEST.json OUT.json`. Matrices are row-major little-endian
//! float64 files; doubles in the typed parameters travel as IEEE-754 bit patterns. The transformed
//! held-out matrix is written to the case's `output` file in the same layout.
use std::{env, error::Error, fs};

use n4m::{
    build_identity,
    roles::{
        run_procedure, Estimator, FitInputs, MethodResult, Params, ResultEntryKind, RolePipeline,
    },
    Context, Matrix, MatrixRef, Model,
};
use serde_json::{json, Value};

fn read_f64(path: &str) -> Result<Vec<f64>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 8 != 0 {
        return Err(format!("{path}: not a float64 array").into());
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn optional(case: &Value, name: &str) -> Result<Option<Vec<f64>>, Box<dyn Error>> {
    match case["files"][name].as_str() {
        Some(path) if !path.is_empty() => Ok(Some(read_f64(path)?)),
        _ => Ok(None),
    }
}

fn write_f64(path: &str, values: &[f64]) -> std::io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    fs::write(path, bytes)
}

fn bits(text: &Value) -> Result<f64, Box<dyn Error>> {
    Ok(f64::from_bits(u64::from_str_radix(
        text.as_str().ok_or("double bits")?,
        16,
    )?))
}

fn value_for_json(value: f64) -> Value {
    if value.is_nan() {
        json!("NaN")
    } else if value == f64::INFINITY {
        json!("Infinity")
    } else if value == f64::NEG_INFINITY {
        json!("-Infinity")
    } else {
        json!(value)
    }
}

fn procedure_outputs(result: &MethodResult) -> Result<Value, Box<dyn Error>> {
    let mut outputs = Vec::new();
    for entry in result.entries()? {
        let name = &entry.name;
        let output = match entry.kind {
            ResultEntryKind::DoubleMatrix => {
                let values = result.double_matrix(name)?;
                let rows: Vec<_> = (0..values.rows)
                    .map(|row| {
                        values.data[row * values.cols..(row + 1) * values.cols]
                            .iter()
                            .copied()
                            .map(value_for_json)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                json!({"name": name, "kind": "double_matrix", "values": rows})
            }
            ResultEntryKind::IntVector => {
                json!({"name": name, "kind": "int_vector", "values": result.int_vector(name)?})
            }
            ResultEntryKind::Int64Vector => {
                let values: Vec<_> = result
                    .int64_vector(name)?
                    .iter()
                    .map(i64::to_string)
                    .collect();
                json!({"name": name, "kind": "int64_vector", "values": values})
            }
            ResultEntryKind::StringVector => {
                json!({"name": name, "kind": "string_vector", "values": result.string_vector(name)?})
            }
            ResultEntryKind::Scalar => {
                json!({"name": name, "kind": "scalar", "value": value_for_json(result.scalar(name)?)})
            }
        };
        outputs.push(output);
    }
    Ok(json!({"status": "ok", "outputs": outputs}))
}

/// Every `libn4m` image mapped into this process, read from the loader's own table.
fn mapped_libraries() -> Vec<String> {
    let maps = fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut paths: Vec<String> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| path.contains("libn4m"))
        .map(String::from)
        .collect();
    paths.sort();
    paths.dedup();
    paths
}

fn refusal(error: &n4m::Error) -> Value {
    json!({
        "status": "refused",
        "reason": error.to_string(),
        "error_kind": format!("{:?}", error.kind),
        "native_status": error.status,
    })
}

fn run_case(ctx: &Context, case: &Value, terminal: &Value) -> Result<Value, Box<dyn Error>> {
    let method = case["method_id"].as_str().ok_or("method_id")?;
    let rows = case["rows"].as_u64().ok_or("rows")? as usize;
    let cols = case["x_cols"].as_u64().ok_or("x_cols")? as usize;
    let eval_rows = case["eval_rows"].as_u64().ok_or("eval_rows")? as usize;
    let eval_cols = case["eval_cols"]
        .as_u64()
        .map_or(cols, |value| value as usize);
    let target_rows = case["target_rows"].as_u64().ok_or("target_rows")? as usize;
    let y_cols = case["y_cols"].as_u64().ok_or("y_cols")? as usize;
    let x_data = read_f64(case["files"]["x"].as_str().ok_or("x file")?)?;
    let eval_data = match optional(case, "x_eval")? {
        Some(data) => data,
        None => x_data.clone(),
    };
    let y_data = optional(case, "y")?;
    let axis = optional(case, "axis")?;
    let weights = optional(case, "sample_weight")?;
    let target = optional(case, "x_target")?;
    let mut params = Params::new(ctx, method)?;
    for item in case["params"].as_array().ok_or("params")? {
        let name = item["name"].as_str().ok_or("param name")?;
        let setter = match item["type"].as_str().ok_or("param type")? {
            "int" => params.set_int(name, item["int"].as_i64().ok_or("int value")?),
            "double" => params.set_double(name, bits(&item["bits"])?),
            "bool" => params.set_bool(name, item["bool"].as_bool().ok_or("bool value")?),
            "enum" => params.set_enum(name, item["text"].as_str().ok_or("enum text")?),
            "double_array" => {
                let values = item["list"]
                    .as_array()
                    .ok_or("double array")?
                    .iter()
                    .map(bits)
                    .collect::<Result<Vec<f64>, _>>()?;
                params.set_double_array(name, &values)
            }
            "int_array" => {
                let values = item["integers"]
                    .as_array()
                    .ok_or("integer array")?
                    .iter()
                    .map(|value| value.as_i64().ok_or("integer array element"))
                    .collect::<Result<Vec<_>, _>>()?;
                params.set_int_array(name, &values)
            }
            other => return Err(format!("unsupported parameter type {other}").into()),
        };
        if let Err(error) = setter {
            return Ok(refusal(&error));
        }
    }
    let x = MatrixRef::row_major(&x_data, rows, cols)?;
    let mut inputs = FitInputs::new(x);
    let classifier = matches!(
        case["operation"].as_str(),
        Some("predict_labels" | "decision_scores" | "predict_probabilities")
    );
    let labels;
    if let Some(data) = &y_data {
        if classifier {
            labels = data.iter().map(|&value| value as i64).collect::<Vec<_>>();
            inputs = inputs.labels(&labels);
        } else {
            inputs = inputs.y(MatrixRef::row_major(data, rows, y_cols)?);
        }
    }
    if let Some(values) = &axis {
        inputs = inputs.axis(values);
    }
    if let Some(values) = &weights {
        inputs = inputs.sample_weight(values);
    }
    if let Some(data) = &target {
        inputs = inputs.x_target(MatrixRef::row_major(data, target_rows, cols)?);
    }
    let integer_inputs = |key| -> Result<Option<Vec<i64>>, Box<dyn Error>> {
        case["fit_inputs"][key]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|value| value.as_i64().ok_or("integer fit input".into()))
                    .collect()
            })
            .transpose()
    };
    let blocks = integer_inputs("blocks")?;
    let feature_groups = integer_inputs("feature_groups")?;
    let fold_ids = integer_inputs("fold_ids")?;
    if let Some(values) = &blocks {
        inputs = inputs.blocks(values);
    }
    if let Some(values) = &feature_groups {
        inputs = inputs.feature_groups(values);
    }
    if let Some(values) = &fold_ids {
        inputs = inputs.fold_ids(values);
    }
    let draws = case["fit_inputs"]["draws"]
        .as_array()
        .map(|records| {
            records
                .iter()
                .map(|record| {
                    record["values"]
                        .as_array()
                        .ok_or("draw record")?
                        .iter()
                        .map(|value| value.as_f64().ok_or("draw value"))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let draw_slices = draws
        .as_ref()
        .map(|records| records.iter().map(Vec::as_slice).collect::<Vec<_>>());
    if let Some(records) = &draw_slices {
        inputs = inputs.draws(records);
    }
    let category_codes = |name| -> Result<Option<Vec<i64>>, Box<dyn Error>> {
        case["category_inputs"][name]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|value| Ok(value.as_str().ok_or("integer code")?.parse()?))
                    .collect()
            })
            .transpose()
    };
    let category_labels = category_codes("labels")?;
    let groups = category_codes("groups")?;
    if let Some(values) = &category_labels {
        inputs = inputs.labels(values);
    }
    if let Some(values) = &groups {
        inputs = inputs.groups(values);
    }
    if case["operation"] == "procedure" {
        return match run_procedure(ctx, method, Some(&params), &inputs) {
            Ok(result) => procedure_outputs(&result),
            Err(error) => Ok(refusal(&error)),
        };
    }
    let path = case["output"].as_str().ok_or("output file")?;
    let mut result = json!({"status": "ok"});
    let output = if let Some(external) = optional(case, "external_parameter")? {
        let terminal_id = terminal["method_id"].as_str().ok_or("terminal method")?;
        let mut tail = Params::new(ctx, terminal_id)?;
        for item in terminal["params"].as_array().ok_or("terminal parameters")? {
            let name = item["name"].as_str().ok_or("terminal parameter")?;
            match item["type"].as_str() {
                Some("double") => tail.set_double(name, bits(&item["bits"])?),
                Some("bool") => tail.set_bool(name, item["bool"].as_bool().ok_or("terminal flag")?),
                _ => return Err("unsupported terminal parameter".into()),
            }?;
        }
        let mut pipeline =
            RolePipeline::new(ctx, &[(method, Some(&params)), (terminal_id, Some(&tail))])?;
        pipeline.fit(ctx, &inputs.external_parameter(&external))?;
        let evaluation = MatrixRef::row_major(&eval_data, eval_rows, eval_cols)?;
        let values = optional(case, "evaluate_parameter")?.ok_or("missing evaluation parameter")?;
        pipeline.transform_with_inputs(
            ctx,
            &FitInputs::new(evaluation).external_parameter(&values),
            None,
        )
    } else if case["operation"] == "affine_stack_prediction" {
        let affine = run_procedure(ctx, method, Some(&params), &inputs)?;
        let coefficients = affine.double_matrix("coefficients")?;
        let intercept = affine.double_matrix("intercept")?;
        let samples = usize::try_from(
            case["source_training_samples"]
                .as_u64()
                .ok_or("source training samples")?,
        )?;
        let predictor = Model::import_linear_predictor(
            ctx,
            samples,
            coefficients.rows,
            coefficients.cols,
            &coefficients.data,
            &intercept.data,
        )?;
        predictor.predict(ctx, MatrixRef::row_major(&eval_data, eval_rows, eval_cols)?)
    } else if case["operation"] == "augment" {
        run_procedure(ctx, method, Some(&params), &inputs)
            .and_then(|result| result.double_matrix("X"))
    } else {
        let mut estimator = match Estimator::new(ctx, method, Some(&params)) {
            Ok(estimator) => estimator,
            Err(error) => return Ok(refusal(&error)),
        };
        if let Err(error) = estimator.fit(ctx, &inputs) {
            return Ok(refusal(&error));
        }
        if case["operation"] == "selector_fit" {
            let mut observed = match estimator.fit_result()? {
                Some(fitted) => procedure_outputs(&fitted)?,
                None => json!({"status": "ok", "outputs": []}),
            };
            observed["selected_indices"] = json!(estimator.selected_indices()?);
            return Ok(observed);
        }
        if case["observe_calibration"] == true {
            let calibrated = estimator.transform(ctx, x)?;
            write_f64(&format!("{path}.calibration"), &calibrated.data)?;
        }
        if case["observe_axis"] == true {
            let fitted = estimator.fit_result()?.ok_or("no fitted axis")?;
            write_f64(&format!("{path}.axis"), &fitted.double_matrix("axis")?.data)?;
            result["axis_unit"] = json!(fitted.string_vector("axis_unit")?);
        }
        let evaluation = MatrixRef::row_major(&eval_data, eval_rows, eval_cols)?;
        match case["operation"].as_str() {
            Some("predict") => estimator.predict(ctx, evaluation),
            Some("predict_labels") => {
                estimator
                    .predict_labels(ctx, evaluation)
                    .map(|labels| Matrix {
                        rows: labels.len(),
                        cols: 1,
                        data: labels.into_iter().map(|label| label as f64).collect(),
                    })
            }
            Some("decision_scores") => estimator.decision_function(ctx, evaluation),
            Some("predict_probabilities") => estimator.predict_proba(ctx, evaluation),
            Some("retention") => {
                let y = y_data
                    .as_ref()
                    .map(|data| MatrixRef::row_major(data, rows, y_cols))
                    .transpose()?;
                estimator.apply_mask(ctx, evaluation, y).map(|keep| Matrix {
                    rows: keep.len(),
                    cols: 1,
                    data: keep
                        .into_iter()
                        .map(|value| if value { 1.0 } else { 0.0 })
                        .collect(),
                })
            }
            _ => estimator.transform(ctx, evaluation),
        }
    };
    let output = match output {
        Ok(output) => output,
        Err(error) => return Ok(refusal(&error)),
    };
    write_f64(path, &output.data)?;
    result["rows"] = json!(output.rows);
    result["cols"] = json!(output.cols);
    Ok(result)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let request_path = args.next().ok_or("missing request path")?;
    let output_path = args.next().ok_or("missing output path")?;
    let request: Value = serde_json::from_slice(&fs::read(request_path)?)?;
    let identity = build_identity()?;
    let ctx = Context::new()?;
    let mut cases = Vec::new();
    for case in request["cases"].as_array().ok_or("cases")? {
        let started = std::time::Instant::now();
        let mut outcome = match run_case(&ctx, case, &request["terminal"]) {
            Ok(value) => value,
            Err(error) => json!({"status": "refused", "reason": error.to_string(),
                                 "error_kind": "Harness", "native_status": null}),
        };
        outcome["id"] = case["id"].clone();
        outcome["elapsed_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
        cases.push(outcome);
    }
    let runtime = json!({
        "linkage": identity.linkage.as_str(),
        "abi_version": [identity.abi_version.0, identity.abi_version.1, identity.abi_version.2],
        "version": identity.version,
        "git_revision": identity.git_revision,
        "build_info": identity.build_info,
        "configured_library": identity.configured_library.map(|path| path.display().to_string()),
        "crate_version": env!("CARGO_PKG_VERSION"),
        "mapped_libn4m": mapped_libraries(),
    });
    fs::write(
        output_path,
        serde_json::to_vec(&json!({"runtime": runtime, "cases": cases}))?,
    )?;
    Ok(())
}
