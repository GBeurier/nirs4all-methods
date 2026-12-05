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
    roles::{Estimator, FitInputs, Params},
    Context, MatrixRef,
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

fn bits(text: &Value) -> Result<f64, Box<dyn Error>> {
    Ok(f64::from_bits(u64::from_str_radix(text.as_str().ok_or("double bits")?, 16)?))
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

fn run_case(ctx: &Context, case: &Value) -> Result<Value, Box<dyn Error>> {
    let method = case["method_id"].as_str().ok_or("method_id")?;
    let rows = case["rows"].as_u64().ok_or("rows")? as usize;
    let cols = case["x_cols"].as_u64().ok_or("x_cols")? as usize;
    let eval_rows = case["eval_rows"].as_u64().ok_or("eval_rows")? as usize;
    let target_rows = case["target_rows"].as_u64().ok_or("target_rows")? as usize;
    let y_cols = case["y_cols"].as_u64().ok_or("y_cols")? as usize;
    let x_data = read_f64(case["files"]["x"].as_str().ok_or("x file")?)?;
    let eval_data = match optional(case, "x_eval")? {
        Some(data) => data,
        None => x_data.clone(),
    };
    let y_data = optional(case, "y")?;
    let axis = optional(case, "axis")?;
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
            other => return Err(format!("unsupported parameter type {other}").into()),
        };
        if let Err(error) = setter {
            return Ok(refusal(&error));
        }
    }
    let x = MatrixRef::row_major(&x_data, rows, cols)?;
    let mut inputs = FitInputs::new(x);
    if let Some(data) = &y_data {
        inputs = inputs.y(MatrixRef::row_major(data, rows, y_cols)?);
    }
    if let Some(values) = &axis {
        inputs = inputs.axis(values);
    }
    if let Some(data) = &target {
        inputs = inputs.x_target(MatrixRef::row_major(data, target_rows, cols)?);
    }
    let mut estimator = match Estimator::new(ctx, method, Some(&params)) {
        Ok(estimator) => estimator,
        Err(error) => return Ok(refusal(&error)),
    };
    if let Err(error) = estimator.fit(ctx, &inputs) {
        return Ok(refusal(&error));
    }
    let evaluation = MatrixRef::row_major(&eval_data, eval_rows, cols)?;
    let output = match estimator.transform(ctx, evaluation) {
        Ok(output) => output,
        Err(error) => return Ok(refusal(&error)),
    };
    let bytes: Vec<u8> = output.data.iter().flat_map(|value| value.to_le_bytes()).collect();
    fs::write(case["output"].as_str().ok_or("output file")?, bytes)?;
    Ok(json!({"status": "ok", "rows": output.rows, "cols": output.cols}))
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
        let mut outcome = match run_case(&ctx, case) {
            Ok(value) => value,
            Err(error) => json!({"status": "refused", "reason": error.to_string(),
                                 "error_kind": "Harness", "native_status": null}),
        };
        outcome["id"] = case["id"].clone();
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
    fs::write(output_path, serde_json::to_vec(&json!({"runtime": runtime, "cases": cases}))?)?;
    Ok(())
}
