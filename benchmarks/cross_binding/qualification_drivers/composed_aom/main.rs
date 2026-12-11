// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Qualification route for the public Rust DAG and Methods APIs.
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

use anyhow::{bail, Context as _, Result};
use dag_ml_core::{
    execute_staged_selection, parse_staged_selection_request, ControllerId, DagMlError, HandleKind,
    HandleRef, StagedCandidate, StagedScore, StagedSelectionOutcome, StagedSelectionResult,
    StagedSelectionTask,
};
use n4m::{
    roles::{run_procedure, Estimator, FitInputs, Params},
    Context, MatrixRef,
};
use nirs4all::pipeline_workflow::run_staged_selection_pipeline;
use serde::Deserialize;
use serde_json::{json, Value};

const SCORE: &str = "aom_pop.aom_chain_scores";
const REFIT: &str = "aom_pop.aom_chain_fixed_fit";
const TOLERANCE: f64 = 1e-10;

#[derive(Deserialize)]
struct Fixture {
    request: Value,
    scenario_key: String,
    partition: String,
    calibration_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    holdout: Vec<Vec<f64>>,
    outcome: StagedSelectionOutcome,
    predictions: Vec<f64>,
}

fn candidate_params(ctx: &Context, operator: &str, candidate: &StagedCandidate) -> Result<Params> {
    let mut params = Params::new(ctx, operator)?;
    let chain: Vec<(i64, Vec<f64>)> = serde_json::from_value(candidate.params["chain"].clone())?;
    let mut kinds = Vec::new();
    let mut offsets = vec![0];
    let mut values = Vec::new();
    for (kind, arguments) in chain {
        kinds.push(kind);
        values.extend(arguments);
        offsets.push(i64::try_from(values.len())?);
    }
    params
        .set_int_array("op_kinds", &kinds)?
        .set_int_array("param_offsets", &offsets)?
        .set_double_array("chain_params", &values)?;
    let fit = &candidate.params["fit"];
    for key in ["center_x", "center_y", "scale_x", "scale_y"] {
        params.set_bool(key, fit[key].as_bool().context("missing fit setting")?)?;
    }
    let moment = fit["moment_policy"]
        .as_str()
        .context("missing moment policy")?;
    params.set_enum("moment_policy", moment)?;
    let parameter = &candidate.params["parameter"];
    if operator == REFIT {
        params.set_enum("head", &candidate.group)?.set_double(
            "param",
            parameter.as_f64().context("missing refit parameter")?,
        )?;
    } else {
        params
            .set_enum("heads", &candidate.group)?
            .set_int_array("chain_offsets", &[0, i64::try_from(kinds.len())?])?;
        if candidate.group == "ridge" {
            params.set_double_array(
                "ridge_lambdas",
                &[parameter.as_f64().context("missing lambda")?],
            )?;
        } else {
            params.set_int_array(
                "pls_components",
                &[parameter.as_i64().context("missing component count")?],
            )?;
        }
    }
    Ok(params)
}

fn compare_scores(expected: &[StagedScore], actual: &[StagedScore]) -> Result<f64> {
    if !expected
        .iter()
        .map(|score| &score.candidate_id)
        .eq(actual.iter().map(|score| &score.candidate_id))
    {
        bail!("The retained candidates or exact scoring order differ");
    }
    if expected
        .iter()
        .chain(actual)
        .any(|score| !score.loss.is_finite())
    {
        bail!("The route returned a nonfinite loss");
    }
    Ok(expected
        .iter()
        .zip(actual)
        .map(|(left, right)| (left.loss - right.loss).abs())
        .fold(0., f64::max))
}

fn qualify(fixture: Fixture, sdk: bool) -> Result<Value> {
    let source: BTreeMap<_, _> = fixture
        .calibration_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id.as_str(), index))
        .collect();
    let request = parse_staged_selection_request(&fixture.request.to_string())?;
    let folds = &request.fold_set;
    let cv = i64::try_from(folds.folds.len())?;
    let assigned: BTreeMap<_, _> = folds
        .folds
        .iter()
        .zip(0..cv)
        .flat_map(|(fold, index)| {
            fold.validation_sample_ids
                .iter()
                .map(move |id| (id.as_str(), index))
        })
        .collect();
    if source.len() != fixture.x.len()
        || source.len() != fixture.y.len()
        || source.len() != folds.sample_ids.len()
    {
        bail!("The fixture calibration population differs from the declared fold set");
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut fold_ids = Vec::new();
    let cols = fixture.x.first().context("empty calibration data")?.len();
    for id in &folds.sample_ids {
        let index = *source.get(id.as_str()).context("unknown calibration ID")?;
        x.extend_from_slice(&fixture.x[index]);
        y.push(fixture.y[index]);
        fold_ids.push(
            *assigned
                .get(id.as_str())
                .context("missing validation fold")?,
        );
    }
    let inputs = FitInputs::new(MatrixRef::row_major(&x, y.len(), cols)?).y(MatrixRef::row_major(
        &y,
        y.len(),
        1,
    )?);
    let ctx = Context::new()?;
    let mut fitted = None;
    let mut invoke = |task: StagedSelectionTask<'_>| -> Result<StagedSelectionResult> {
        let (scope, policy, candidates) = match task {
            StagedSelectionTask::Plan {
                fold_set_fingerprint,
                ..
            } => {
                return Ok(StagedSelectionResult::Ready {
                    fold_set_fingerprint: fold_set_fingerprint.into(),
                });
            }
            StagedSelectionTask::Screen {
                fold_set_fingerprint,
                policy,
                candidates,
                ..
            } => (fold_set_fingerprint, Some(policy), candidates),
            StagedSelectionTask::ExactScore {
                fold_set_fingerprint,
                candidates,
            } => (fold_set_fingerprint, None, candidates),
            StagedSelectionTask::Refit {
                fold_set_fingerprint,
                candidate,
            } => {
                let params = candidate_params(&ctx, REFIT, candidate)?;
                let mut model = Estimator::new(&ctx, REFIT, Some(&params))?;
                model.fit(&ctx, &inputs)?;
                fitted = Some(model);
                return Ok(StagedSelectionResult::Fitted {
                    fold_set_fingerprint: fold_set_fingerprint.into(),
                    candidate_id: candidate.id.clone(),
                    model: HandleRef {
                        handle: 1,
                        kind: HandleKind::Model,
                        owner_controller: ControllerId::new("controller:methods.staged_rust")?,
                    },
                });
            }
        };
        let mut scores = Vec::new();
        for candidate in candidates {
            let mut params = candidate_params(&ctx, SCORE, candidate)?;
            params.set_int("cv", cv)?;
            if let Some(policy) = policy {
                params.set_enum(
                    "pls_score_mode",
                    policy["pls_score_mode"]
                        .as_str()
                        .context("missing screen score mode")?,
                )?;
                params.set_enum(
                    "moment_policy",
                    policy["moment_policy"]
                        .as_str()
                        .context("missing screen moment policy")?,
                )?;
            }
            let receipt = run_procedure(&ctx, SCORE, Some(&params), &inputs.fold_ids(&fold_ids))?;
            let scores_matrix = receipt.double_matrix("candidate_scores")?;
            if scores_matrix.rows != 1 || scores_matrix.cols < 5 {
                bail!("Unexpected candidate score shape");
            }
            scores.push(StagedScore {
                candidate_id: candidate.id.clone(),
                loss: scores_matrix.data[4],
            });
        }
        Ok(StagedSelectionResult::Scores {
            fold_set_fingerprint: scope.into(),
            scores,
        })
    };

    let recipe = fixture.request.to_string();
    let started = std::time::Instant::now();
    let mut callback = |task: StagedSelectionTask<'_>| {
        invoke(task).map_err(|error| DagMlError::RuntimeValidation(error.to_string()))
    };
    let actual = if sdk {
        run_staged_selection_pipeline(&recipe, &mut callback)?
    } else {
        execute_staged_selection(&request, &mut callback)?
    };
    let expected = fixture.outcome;
    if actual.fold_set_fingerprint != expected.fold_set_fingerprint {
        bail!("The training fold identity differs");
    }
    let mut score_delta = compare_scores(&expected.exact_scores, &actual.exact_scores)?.max(
        compare_scores(&[expected.winner], &[actual.winner.clone()])?,
    );
    if expected.screens.len() != actual.screens.len() {
        bail!("Screen count differs");
    }
    for (reference, observed) in expected.screens.iter().zip(&actual.screens) {
        if reference.stage_id != observed.stage_id
            || reference.groups.keys().ne(observed.groups.keys())
        {
            bail!("Screen identity or quota groups differ");
        }
        score_delta = score_delta.max(compare_scores(&reference.global, &observed.global)?);
        for (group, scores) in &reference.groups {
            score_delta = score_delta.max(compare_scores(scores, &observed.groups[group])?);
        }
    }
    let query: Vec<_> = fixture.holdout.iter().flatten().copied().collect();
    let predictions = fitted
        .context("campaign did not refit")?
        .predict(
            &ctx,
            MatrixRef::row_major(&query, fixture.holdout.len(), cols)?,
        )?
        .data;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
    if predictions.len() != fixture.predictions.len()
        || predictions
            .iter()
            .chain(&fixture.predictions)
            .any(|value| !value.is_finite())
    {
        bail!("Invalid held-out output length or value");
    }
    let prediction_delta = predictions
        .iter()
        .zip(fixture.predictions)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0., f64::max);
    if score_delta > TOLERANCE || prediction_delta > TOLERANCE {
        bail!("Scores or predictions exceed the recorded tolerance");
    }
    Ok(json!({
        "method": fixture.request["method_id"],
        "screening": fixture.request["stages"][0]["pls_score_mode"],
        "shape": [y.len(), cols],
        "predictions": predictions,
        "outcome": actual, "stages": actual.screens.len(), "winner": actual.winner.candidate_id,

        "entry_point": if sdk { "nirs4all::pipeline_workflow::run_staged_selection_pipeline" } else { "Rust / n4m" },
        "elapsed_ms": elapsed_ms, "scenario_key": fixture.scenario_key, "partition": fixture.partition,
        "recipe_sha256": format!("{:x}", Sha256::digest(&recipe)),

        "score_delta": score_delta, "prediction_delta": prediction_delta, "tolerance": TOLERANCE,
    }))
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a staged AOM fixture file")?;
    let fixtures: Vec<Fixture> = serde_json::from_slice(&std::fs::read(path)?)?;
    let sdk = !std::env::args().any(|arg| arg == "--cli");
    let routes = fixtures
        .into_iter()
        .map(|fixture| qualify(fixture, sdk))
        .collect::<Result<Vec<_>>>()?;
    println!("{}", serde_json::to_string_pretty(&routes)?);
    Ok(())
}
