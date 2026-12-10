// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: qualify-folds PIPELINE.json libn4m".into());
    }
    let input: Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let library = Path::new(&args[2]);
    let cases = input["cases"].as_array().ok_or("missing fold cases")?;
    let mut measurements = Vec::with_capacity(cases.len());
    for case in cases {
        let start = Instant::now();
        let outcome = nirs4all::methods_split::run(&case["request"], library);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        measurements.push(match outcome {
            Ok(result) => json!({"id": case["id"], "status": "ok", "elapsed_ms": elapsed_ms, "result": result}),
            Err(reason) => json!({"id": case["id"], "status": "refused", "reason": reason}),
        });
    }
    let linkage = if cfg!(feature = "methods-linked") {
        "linked"
    } else {
        "dynamic"
    };
    serde_json::to_writer(
        std::io::stdout().lock(),
        &json!({"core_revision": env!("N4A_CORE_REVISION"), "linkage": linkage, "cases": measurements}),
    )?;
    Ok(())
}
