// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::{
    execute_nested_response_stack_selection, execute_nested_stack_selection,
    select_parameters_for_full_fit, BuiltinNestedSelectionMetrics, ControllerId,
    ControllerManifest, ControllerRegistry, DagMlError, DataRequestPartition,
    ExternalDataPlanEnvelope, FoldSet, InMemoryDataProvider, NestedSelectionRequest, NodeResult,
    NodeTask, Phase, Result, RuntimeController, RuntimeControllerRegistry,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub type NumericBackend = Arc<dyn Fn(&Value) -> Result<Value> + Send + Sync>;

#[derive(Deserialize)]
struct Partition {
    sample_ids: Vec<String>,
    x: Vec<Vec<f64>>,
    #[serde(default)]
    y: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct Dataset {
    fit: Partition,
    evaluate: Partition,
}

type Rows = BTreeMap<String, Vec<f64>>;

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::RuntimeValidation(message.into())
}

fn row_map(ids: Vec<String>, rows: Vec<Vec<f64>>) -> Result<Rows> {
    if ids.len() != rows.len() {
        return Err(invalid("Rows and sample IDs differ"));
    }
    let count = ids.len();
    let result: Rows = ids.into_iter().zip(rows).collect();
    if result.len() != count {
        return Err(invalid("Duplicate input sample ID"));
    }
    Ok(result)
}

fn gather(rows: &Rows, ids: &[String]) -> Result<Vec<Vec<f64>>> {
    ids.iter()
        .map(|id| {
            rows.get(id)
                .cloned()
                .ok_or_else(|| invalid(format!("Unknown sample ID {id}")))
        })
        .collect()
}

fn read_ids(value: &Value) -> Result<Vec<String>> {
    Ok(serde_json::from_value(value.clone())?)
}

fn role_steps(parameters: &Value) -> Result<Vec<Value>> {
    let mut params = parameters
        .as_object()
        .cloned()
        .ok_or_else(|| invalid("Expected parameters"))?;
    let method = params
        .remove("method_id")
        .ok_or_else(|| invalid("Missing Methods role"))?;
    params.remove("stack_data_sha256");
    let mut steps = match params.remove("stack_role_prefix") {
        Some(value) => serde_json::from_value(value)?,
        None => Vec::new(),
    };
    steps.push(json!({"method_id": method, "params": params}));
    Ok(steps)
}

fn fits(
    backend: &NumericBackend,
    steps: &[Value],
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    query: &[Vec<f64>],
    outputs: usize,
) -> Result<Vec<Vec<f64>>> {
    let response =
        backend(&json!({"operation": "fit", "steps": steps, "x": x, "y": y, "query": query}))?;
    let values: Vec<Vec<f64>> = serde_json::from_value(response["prediction"].clone())?;
    if values.len() != query.len()
        || values
            .iter()
            .any(|row| row.len() != outputs || row.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid("Prediction rows or responses changed"));
    }
    Ok(values)
}

struct StackController {
    id: ControllerId,
    x: Arc<Rows>,
    y: Arc<Rows>,
    names: Vec<String>,
    backend: NumericBackend,
}

impl RuntimeController for StackController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        if task.phase != Phase::FitCv || !task.prediction_inputs.is_empty() {
            return Err(invalid(
                "A stack branch needs one calibration fold and its validation data",
            ));
        }
        let samples = |partition| {
            task.data_views
                .values()
                .find(|view| view.partition == partition)
                .and_then(|view| view.sample_ids.as_deref())
                .ok_or_else(|| invalid("Missing scheduler-selected sample IDs"))
        };
        let fit = samples(DataRequestPartition::FoldTrain)?
            .iter()
            .map(|id| id.as_str().to_owned())
            .collect::<Vec<_>>();
        let validation = samples(DataRequestPartition::FoldValidation)?
            .iter()
            .map(|id| id.as_str().to_owned())
            .collect::<Vec<_>>();
        let training_x = gather(&self.x, &fit)?;
        let training_y = gather(&self.y, &fit)?;
        let evaluation_x = gather(&self.x, &validation)?;
        let evaluation_y = gather(&self.y, &validation)?;
        let node = &task.node_plan;
        let steps = role_steps(&serde_json::to_value(&node.params)?)?;
        let predicted = fits(
            &self.backend,
            &steps,
            &training_x,
            &training_y,
            &evaluation_x,
            self.names.len(),
        )?;
        let identity =
            serde_json::to_vec(&(&task.run_id, &node.node_id, &task.variant_id, &task.fold_id))?;
        let mut digest = Sha256::new();
        digest.update(identity);
        let lineage_id = format!("lineage:stack:{:x}", digest.finalize());
        Ok(serde_json::from_value(json!({
            "node_id": node.node_id,
            "predictions": [{
                "producer_node": node.node_id,
                "partition": "validation", "fold_id": task.fold_id,
                "sample_ids": validation, "values": predicted, "target_names": self.names
            }],
            "regression_targets": [{
                "level": "sample", "unit_ids": validation.iter().map(|id| json!({"level":"sample","id":id})).collect::<Vec<_>>(),
                "values": evaluation_y, "target_names": self.names
            }],
            "lineage": {
                "record_id": lineage_id, "run_id": task.run_id, "node_id": node.node_id, "phase": task.phase,
                "controller_id": self.id, "controller_version": node.controller_version,
                "variant_id": task.variant_id, "fold_id": task.fold_id, "branch_path": task.branch_path,
                "input_lineage": [], "artifact_refs": [], "params_fingerprint": node.params_fingerprint,
                "seed": task.seed, "unsafe_flags": [], "metrics": {},
            }
        }))?)
    }
}

fn controllers(
    manifest: &ControllerManifest,
    x: Arc<Rows>,
    y: Arc<Rows>,
    names: &[String],
    backend: &NumericBackend,
) -> Result<(ControllerRegistry, RuntimeControllerRegistry)> {
    let mut registry = ControllerRegistry::new();
    registry.register(manifest.clone())?;
    let mut runtime = RuntimeControllerRegistry::new();
    runtime.register(Box::new(StackController {
        id: manifest.controller_id.clone(),
        x,
        y,
        names: names.to_vec(),
        backend: backend.clone(),
    }))?;
    Ok((registry, runtime))
}

fn refit(
    plan: &Value,
    selection: Value,
    manifest: &ControllerManifest,
    x: &Arc<Rows>,
    y: &Arc<Rows>,
    names: &[String],
    backend: &NumericBackend,
) -> Result<Value> {
    let calibration = &selection["calibration"]["features"];
    let samples = read_ids(&calibration["sample_ids"])?;
    if json!(samples) != plan["request"]["outer_folds"]["sample_ids"] {
        return Err(invalid("Calibration sample IDs differ"));
    }
    let query = read_ids(&plan["prediction_sample_ids"])?;
    let train = gather(x, &samples)?;
    let targets = gather(y, &samples)?;
    let eval = gather(x, &query)?;
    let features: Vec<Vec<f64>> = serde_json::from_value(calibration["values"].clone())?;
    let columns = read_ids(&calibration["columns"])?;
    let branch_specs = plan["request"]["branches"]
        .as_array()
        .ok_or_else(|| invalid("Missing branches"))?;
    let mut columns_by_name = BTreeMap::new();
    for branch in branch_specs {
        let id = branch["target_node"]
            .as_str()
            .ok_or_else(|| invalid("Missing target node"))?;
        let winner = &selection["branches"][id]["full_fit"]["decision"]["selected_candidate_id"];
        let candidate = branch["candidates"]
            .as_array()
            .and_then(|items| items.iter().find(|item| item["candidate_id"] == *winner))
            .ok_or_else(|| invalid(format!("Unknown selected candidate for {id}")))?;
        let mut spec = branch["graph"]["nodes"][0]["params"]
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("Missing node parameters"))?;
        spec.extend(
            candidate["params"]
                .as_object()
                .cloned()
                .ok_or_else(|| invalid("Missing winning parameters"))?,
        );
        let selected = role_steps(&Value::Object(spec))?;
        let prediction = fits(backend, &selected, &train, &targets, &eval, names.len())?;
        for (index, name) in names.iter().enumerate() {
            columns_by_name.insert(
                format!("{id}__{name}"),
                prediction.iter().map(|row| row[index]).collect::<Vec<_>>(),
            );
        }
    }
    let mut stack_query = vec![vec![0.0; columns.len()]; query.len()];
    for (column, name) in columns.iter().enumerate() {
        let values = columns_by_name
            .get(name)
            .ok_or_else(|| invalid(format!("Unknown calibration column {name}")))?;
        for (row, value) in values.iter().enumerate() {
            stack_query[row][column] = *value;
        }
    }
    let mut meta: Vec<Value> = serde_json::from_value(plan["meta_steps"].clone())?;
    if let Some(search) = plan.get("meta_search") {
        let alphas: Vec<f64> = serde_json::from_value(
            backend(&json!({"operation":"ridge_grid", "x": features}))?["alphas"].clone(),
        )?;
        let mut search = search.clone();
        let candidates = alphas.iter().enumerate().map(|(index, alpha)| {
            json!({"candidate_id": format!("alpha:{index:03}"), "params": {"alpha": alpha}})
        }).collect::<Vec<_>>();
        search["candidates"] = json!(candidates);
        let request: NestedSelectionRequest = serde_json::from_value(search)?;
        let folds: FoldSet = serde_json::from_value(plan["request"]["outer_folds"].clone())?;
        let envelope: ExternalDataPlanEnvelope = serde_json::from_value(plan["envelope"].clone())?;
        let provider = InMemoryDataProvider::with_envelope(
            ControllerId::new("controller:stack.qualifier.provider")?,
            envelope,
        )?;
        let meta_features = Arc::new(row_map(samples, features.clone())?);
        let (registry, runtime) = controllers(manifest, meta_features, y.clone(), names, backend)?;
        let chosen = select_parameters_for_full_fit(
            &request,
            &folds,
            &registry,
            &runtime,
            &provider,
            &BuiltinNestedSelectionMetrics,
        )?;
        let id = json!(chosen.decision.selected_candidate_id);
        let alpha = candidates
            .iter()
            .find(|item| item["candidate_id"] == id)
            .ok_or_else(|| invalid("Unknown meta candidate"))?;
        meta[0]["params"]["alpha"] = alpha["params"]["alpha"].clone();
    }
    let values = fits(
        backend,
        &meta,
        &features,
        &targets,
        &stack_query,
        names.len(),
    )?;
    Ok(json!({"sample_ids": query, "values": values, "calibration": features}))
}

pub fn execute(workload: &Value, backend: NumericBackend, sdk: bool) -> Result<Value> {
    let dataset: Dataset = serde_json::from_value(workload["dataset"].clone())?;
    let mut features = row_map(dataset.fit.sample_ids.clone(), dataset.fit.x)?;
    for (id, values) in row_map(dataset.evaluate.sample_ids, dataset.evaluate.x)? {
        if features.insert(id, values).is_some() {
            return Err(invalid("Calibration and evaluation groups overlap"));
        }
    }
    let x = Arc::new(features);
    let y = Arc::new(row_map(dataset.fit.sample_ids, dataset.fit.y)?);
    let manifest: ControllerManifest = serde_json::from_value(workload["manifest"].clone())?;
    let plans = workload["campaigns"]
        .as_array()
        .ok_or_else(|| invalid("No stack recipes"))?;
    let mut results = Vec::new();
    for plan in plans {
        let names = read_ids(&plan["response_names"])?;
        let (registry, runtime) = controllers(&manifest, x.clone(), y.clone(), &names, &backend)?;
        let recipe = serde_json::to_string(plan)?;
        let started = std::time::Instant::now();
        let mut result = if sdk {
            nirs4all::pipeline_workflow::run_nested_stack_pipeline(
                &recipe,
                &registry,
                &runtime,
                |_, selection| refit(plan, selection, &manifest, &x, &y, &names, &backend),
            )?
        } else {
            let envelope = serde_json::from_value(plan["envelope"].clone())?;
            let provider = InMemoryDataProvider::with_envelope(
                ControllerId::new("controller:stack.qualifier.provider")?,
                envelope,
            )?;
            let request = serde_json::from_value(plan["request"].clone())?;
            let outcome = if names.len() == 1 {
                serde_json::to_value(execute_nested_stack_selection(
                    &request,
                    &registry,
                    &runtime,
                    &provider,
                    &BuiltinNestedSelectionMetrics,
                )?)?
            } else {
                serde_json::to_value(execute_nested_response_stack_selection(
                    &request,
                    &names,
                    &registry,
                    &runtime,
                    &provider,
                    &BuiltinNestedSelectionMetrics,
                )?)?
            };
            refit(plan, outcome, &manifest, &x, &y, &names, &backend)?
        };
        result["elapsed_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
        result["recipe_sha256"] = json!(format!("{:x}", Sha256::digest(recipe)));
        results.push(result);
    }
    Ok(
        json!({"observations": results, "entry_point": if sdk { "nirs4all::pipeline_workflow::run_nested_stack_pipeline" } else { "Rust / n4m" }}),
    )
}
