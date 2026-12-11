// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use anyhow::{Context as _, Result};
use dag_ml_core::DagMlError;
use n4m::roles::{run_procedure, FitInputs};
use serde_json::{json, Value};
use std::sync::Arc;
#[path = "../../../../bindings/rust/n4m/examples/qualify_stack_role_fit/role_fit.rs"]
mod role_fit;
mod stack;

fn native(request: &Value) -> dag_ml_core::Result<Value> {
    let error =
        |message: Box<dyn std::error::Error>| DagMlError::RuntimeValidation(message.to_string());
    let ctx = n4m::Context::new().map_err(|e| error(Box::new(e)))?;
    if request["operation"] == "ridge_grid" {
        let matrix = role_fit::Buffer::read(&request["x"]).map_err(error)?;
        let view = matrix.view().map_err(|e| error(Box::new(e)))?;
        let grid = run_procedure(
            &ctx,
            "aom_pop.linear_ridge_grid",
            None,
            &FitInputs::new(view),
        )
        .map_err(|e| error(Box::new(e)))?;
        let alphas = grid
            .double_matrix("alphas")
            .map_err(|e| error(Box::new(e)))?;
        Ok(json!({"alphas": alphas.data}))
    } else {
        role_fit::fit(&ctx, request).map_err(error)
    }
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("Expected a stack recipe file")?;
    let workload: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let sdk = !std::env::args().any(|arg| arg == "--cli");
    let result = stack::execute(&workload, Arc::new(native), sdk)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
