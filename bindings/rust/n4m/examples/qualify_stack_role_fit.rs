// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Native role fits for the DAG stack conformance transport.

use n4m::Context;
use serde_json::json;
use std::io::{self, BufRead, Write};

#[path = "qualify_stack_role_fit/role_fit.rs"]
mod role_fit;
use role_fit::fit;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let context = Context::new()?;
    let mut stdout = io::stdout().lock();
    for request in io::stdin().lock().lines() {
        let result = serde_json::from_str(&request?)
            .map_err(Into::into)
            .and_then(|request| fit(&context, &request));
        let response = result.unwrap_or_else(|error| json!({"error": error.to_string()}));
        writeln!(stdout, "{response}")?;
        stdout.flush()?;
    }
    Ok(())
}
