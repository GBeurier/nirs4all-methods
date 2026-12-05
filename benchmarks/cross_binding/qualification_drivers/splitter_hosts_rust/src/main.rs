// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Runs planned Methods splitter cases through the Rust binding's generic procedure surface
//! (`roles::run_procedure`) on the libn4m selected by this build's linkage.
//!
//! Usage: `n4m-rust-splitter-hosts REQUEST.json OUT.json`. The request lists cases whose
//! row-major float64 inputs (`x`, optional `y`) and int64 `groups` are little-endian binary
//! files, and whose parameters are typed; doubles travel as IEEE-754 bit patterns.
use std::{env, error::Error, fs, time::Instant};

use n4m::{
    build_identity,
    roles::{self, FitInputs, Params},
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

fn read_i64(path: &str) -> Result<Vec<i64>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 8 != 0 {
        return Err(format!("{path}: not an int64 array").into());
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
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
    let x_cols = case["x_cols"].as_u64().ok_or("x_cols")? as usize;
    let y_cols = case["y_cols"].as_u64().ok_or("y_cols")? as usize;
    let files = &case["files"];
    let x_data = read_f64(files["x"].as_str().ok_or("x file")?)?;
    let y_data = match files["y"].as_str() {
        Some(path) if !path.is_empty() => Some(read_f64(path)?),
        _ => None,
    };
    let groups = match files["groups"].as_str() {
        Some(path) if !path.is_empty() => Some(read_i64(path)?),
        _ => None,
    };
    let mut params = Params::new(ctx, method)?;
    for item in case["params"].as_array().ok_or("params")? {
        let name = item["name"].as_str().ok_or("param name")?;
        let setter = match item["type"].as_str().ok_or("param type")? {
            "int" => params.set_int(name, item["int"].as_i64().ok_or("int value")?),
            "double" => {
                let bits = u64::from_str_radix(item["bits"].as_str().ok_or("double bits")?, 16)?;
                params.set_double(name, f64::from_bits(bits))
            }
            "bool" => params.set_bool(name, item["bool"].as_bool().ok_or("bool value")?),
            "enum" => params.set_enum(name, item["text"].as_str().ok_or("enum text")?),
            other => return Err(format!("unsupported parameter type {other}").into()),
        };
        if let Err(error) = setter {
            return Ok(refusal(&error));
        }
    }
    let x = MatrixRef::row_major(&x_data, rows, x_cols)?;
    let y = match &y_data {
        Some(data) => Some(MatrixRef::row_major(data, rows, y_cols)?),
        None => None,
    };
    let mut inputs = FitInputs::new(x);
    if let Some(y) = y {
        inputs = inputs.y(y);
    }
    if let Some(groups) = &groups {
        inputs = inputs.groups(groups);
    }
    let started = Instant::now();
    let result = match roles::run_procedure(ctx, method, Some(&params), &inputs) {
        Ok(result) => result,
        Err(error) => return Ok(refusal(&error)),
    };
    let folds = match result.folds() {
        Ok(folds) => folds,
        Err(error) => return Ok(refusal(&error)),
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(json!({
        "status": "ok",
        "elapsed_ms": elapsed_ms,
        "folds": folds
            .iter()
            .map(|fold| json!({"train": fold.train, "test": fold.test}))
            .collect::<Vec<_>>(),
    }))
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
