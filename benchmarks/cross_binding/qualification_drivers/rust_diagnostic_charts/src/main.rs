// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Execute and cold-reproduce the diagnostic charts through the Rust Core SDK.

mod diagnostics;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nirs4all::n4a::OwnerIdentity;
use nirs4all::n4a_physical::N4aMemoryBudget;
use nirs4all::{
    preflight_methods_archive_v2_library, reproduce_procedure_chart_results_with_host,
    run_procedure_charts_with_host, seal_procedure_chart_results, ProcedureChartHost,
    ProcedureChartInput, ProcedureChartRecipe, ProcedureChartSource,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Workload {
    method: String,
    id: String,
    input: String,
    width: usize,
    sha: String,
    dataset: OwnerIdentity,
    ids: Vec<String>,
    dsl: String,
    envelope: String,
    methods_version: String,
}

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn file_digest(path: &Path) -> Result<String> {
    let mut sha = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn run(dir: &Path, library: &Path, mode: &str) -> Result<()> {
    let budget = N4aMemoryBudget::host_allocator();
    let binary = file_digest(library)?;
    preflight_methods_archive_v2_library(library, &binary)?;
    let host = ProcedureChartHost {
        sha256: file_digest(&env::current_exe()?)?,
        procedures: diagnostics::handlers(),
    };
    let archive_root = dir.join("initial-archives");
    if mode != "direct" {
        fs::create_dir_all(&archive_root)?;
    }
    let jobs: Vec<Workload> =
        serde_json::from_slice(&fs::read(dir.join("initial-workload.json"))?)?;
    let mut cases = Vec::new();
    let mut timings = Vec::new();
    for job in jobs {
        let bytes = fs::read(dir.join(&job.input))?;
        if bytes.len() % 8 != 0 || digest(&bytes) != job.sha {
            return Err(format!("{}: binary64 input differs from its manifest", job.id).into());
        }
        let data = bytes
            .chunks_exact(8)
            .map(|row| f64::from_le_bytes(row.try_into().expect("eight bytes")))
            .collect();
        let source = ProcedureChartSource {
            x: data,
            cols: job.width,
            sample_ids: job.ids,
            axis: None,
        };
        if mode == "direct" {
            let dsl: Value = serde_json::from_str(&job.dsl)?;
            let step = &dsl["steps"][0]["terminal_procedures"][0];
            let operator = step["operator"].as_str().ok_or("procedure operator")?;
            let handler = host
                .procedures
                .get(operator)
                .ok_or("unregistered procedure")?;
            let params: BTreeMap<String, Value> = serde_json::from_value(step["params"].clone())?;
            let samples: Vec<dag_ml_core::SampleId> =
                serde_json::from_value(json!(source.sample_ids))?;
            let started = Instant::now();
            let outputs = handler(&params, &source.x, source.cols, &samples)?;
            timings.push(json!({"method": job.method, "id": job.id,
                                "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0}));
            cases.push(
                json!({"method": job.method, "id": job.id, "outputs": outputs,
                              "input_sha256": job.sha, "library_sha256": binary}),
            );
            continue;
        }
        let archive = archive_root.join(format!("{}.n4a", job.id));
        let (chart, archive_bytes) = if mode == "run" {
            let recipe = ProcedureChartRecipe {
                dsl_json: &job.dsl,
                training_envelope_json: &job.envelope,
                training_sample_ids: &source.sample_ids,
                package_id: &format!("package:n4m.initial.{}", job.id),
            };
            let started = Instant::now();
            let chart = run_procedure_charts_with_host(recipe, &source, &host)?;
            timings.push(json!({"method": job.method, "id": job.id,
                                "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0}));
            let matrix = OwnerIdentity {
                owner: "nirs4all-methods".into(),
                schema: "nirs4all-methods.pipeline-qualification.f64le".into(),
                schema_version: 1,
                fingerprint_profile: "sha256.raw.v1".into(),
                fingerprint: job.sha,
            };
            let packed = seal_procedure_chart_results(
                &chart,
                &[
                    ProcedureChartInput {
                        id: "dataset".into(),
                        identity: job.dataset,
                    },
                    ProcedureChartInput {
                        id: "procedure-x".into(),
                        identity: matrix,
                    },
                ],
                budget,
            )?;
            fs::write(&archive, &packed)?;
            (chart, packed)
        } else {
            let bytes = fs::read(&archive)?;
            let (_, chart) =
                reproduce_procedure_chart_results_with_host(&bytes, &source, budget, &host)?;
            (chart, bytes)
        };
        let package: Value = serde_json::from_str(&chart.package_json)?;
        let [result] = chart.record.procedure_results.as_slice() else {
            return Err(format!("{}: expected one procedure result", job.id).into());
        };
        let [call] = chart.calls.as_slice() else {
            return Err(format!("{}: expected one Rust binding invocation", job.id).into());
        };
        if package["artifacts"]
            .as_array()
            .is_none_or(|items| !items.is_empty())
            || chart.runtime.version != job.methods_version
            || chart.runtime.library_sha256 != binary
            || call.sample_ids != source.sample_ids
            || call.input_fingerprint != chart.effective_input
        {
            return Err(
                format!("{}: unexpected artifact, runtime or binding input", job.id).into(),
            );
        }
        cases.push(json!({"method": job.method, "id": job.id, "outputs": result.outputs,
                         "archive_sha256": digest(&archive_bytes), "controller_version": chart.runtime.controller_version,
                         "linkage": chart.runtime.linkage, "library_sha256": binary}));
        println!("{}: pass", job.id);
    }
    fs::write(
        dir.join(format!("initial-{mode}.json")),
        serde_json::to_vec_pretty(&cases)?,
    )?;
    if mode != "replay" {
        fs::write(
            dir.join(format!("initial-{mode}-timing.json")),
            serde_json::to_vec(&timings)?,
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dir, library, mode] = args.as_slice() else {
        return Err(
            "Usage: n4m-rust-diagnostic-charts EVIDENCE_DIR LIBN4M run|replay|direct".into(),
        );
    };
    let mode = mode
        .to_str()
        .filter(|mode| matches!(*mode, "run" | "replay" | "direct"))
        .ok_or("Expected run, replay or direct")?;
    run(&PathBuf::from(dir), &PathBuf::from(library), mode)
}
