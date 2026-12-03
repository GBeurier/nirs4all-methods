// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Independent Rust binding driver for the held-out prediction evidence suite.
use n4m::roles::{Estimator, FitInputs, Params};
use n4m::{runtime_abi_version, Context, MatrixRef};
use serde_json::{json, Value};
use std::io;
use std::time::Instant;

fn dimensions(raw: &Value) -> (usize, usize) {
    (
        raw["rows"].as_u64().unwrap() as usize,
        raw["cols"].as_u64().unwrap() as usize,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| io::Error::other("missing scenario JSON path"))?;
    let request: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let pls = request["method"] == "pls";
    let mb_role = request["method_id"].as_str();
    let method = mb_role.unwrap_or(if pls {
        "models.pls.pls_regression"
    } else {
        "models.pls.pcr"
    });
    let ctx = Context::new()?;
    let mut params = Params::new(&ctx, method)?;
    params.set_int("n_components", request["components"].as_i64().unwrap())?;
    if mb_role.is_none() {
        params
            .set_bool("center_x", true)?
            .set_bool("center_y", true)?
            .set_bool("scale_x", false)?
            .set_bool("scale_y", false)?;
    }
    if pls {
        params.set_enum("solver", "simpls")?;
    }
    let blocks: Option<Vec<i64>> = if mb_role.is_some() {
        Some(serde_json::from_value(request["blocks"].clone())?)
    } else {
        None
    };

    let train = &request["x_train"];
    let y = &request["y_train"];
    let evaluate = &request["x_eval"];
    let (n, p) = dimensions(train);
    let (n_y, q) = dimensions(y);
    let (n_eval, p_eval) = dimensions(evaluate);
    let train_data: Vec<f64> = serde_json::from_value(train["data"].clone())?;
    let target_data: Vec<f64> = serde_json::from_value(y["data"].clone())?;
    let evaluate_data: Vec<f64> = serde_json::from_value(evaluate["data"].clone())?;
    let x = MatrixRef::row_major(&train_data, n, p)?;
    let y = MatrixRef::row_major(&target_data, n_y, q)?;
    let x_eval = MatrixRef::row_major(&evaluate_data, n_eval, p_eval)?;
    let mut runs = Vec::new();
    let mut output = None;
    for _ in 0..=request["repeats"].as_u64().unwrap() {
        let start = Instant::now();
        let mut estimator = Estimator::new(&ctx, method, Some(&params))?;
        let mut fit_inputs = FitInputs::new(x).y(y);
        if let Some(sizes) = &blocks {
            fit_inputs = fit_inputs.blocks(sizes);
        }
        estimator.fit(&ctx, &fit_inputs)?;
        output = Some(estimator.predict(&ctx, x_eval)?);
        runs.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let prediction = output.expect("warm-up fit was executed");
    let (major, minor, patch) = runtime_abi_version()?;
    println!(
        "{}",
        json!({
            "output": prediction.data,
            "rows": prediction.rows,
            "cols": prediction.cols,
            "samples_ms": runs,
            "library_version": env!("CARGO_PKG_VERSION"),
            "native_abi_version": format!("{major}.{minor}.{patch}"),
            "linkage": if cfg!(feature = "dynamic") { "dynamic" } else { "linked" },
        })
    );
    Ok(())
}
