// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Execute the stated calibration folds and held-out classification in Core.

use super::{
    attach_library, classification_fields, classify, mapped_after_run, matrix, sha, HashSet,
    MethodsRuntimeLinkage, N4mRolePipeline, RoleTarget, CORE_REVISION, METHODS_RUNTIME_LINKAGE,
};
use serde_json::{json, Value};

pub fn run(case_path: &str, library: &str, revision: &str) -> Result<(), String> {
    let source = std::fs::read(case_path).map_err(|error| error.to_string())?;
    let case: Value = serde_json::from_slice(&source).map_err(|error| error.to_string())?;
    let library = attach_library(library, revision)?;
    let recipe = &case["recipe"];
    let method = recipe["pipeline"][0]["class"]
        .as_str()
        .and_then(|value| value.strip_prefix("n4m:"))
        .ok_or("the recipe has no Methods classifier")?;
    let available = classification_fields(method)?;
    let fields: Vec<&str> = case["fields"]
        .as_array()
        .ok_or("missing class fields")?
        .iter()
        .map(|value| value.as_str().ok_or("invalid class field"))
        .collect::<Result<_, _>>()?;
    if fields.iter().any(|field| !available.contains(field)) {
        return Err("the classifier does not expose a requested field".into());
    }
    let fit = &case["dataset"]["fit"];
    let eval = &case["dataset"]["evaluate"];
    let classes = case["dataset"]["classes"]
        .as_array()
        .ok_or("missing classes")?;
    let labels: Vec<i64> =
        serde_json::from_value(fit["y"].clone()).map_err(|error| error.to_string())?;
    let ids = eval["sample_ids"]
        .as_array()
        .ok_or("missing evaluation IDs")?;
    let rows = labels.len();
    let (x_fit, width) = matrix(&fit["x"], rows)?;
    let (x_eval, eval_width) = matrix(&eval["x"], ids.len())?;
    if width != eval_width || classes.is_empty() {
        return Err(
            "the partitions do not have a common feature width and declared classes".into(),
        );
    }
    let folds = case["calibrationFolds"]
        .as_array()
        .ok_or("missing calibration folds")?;
    let names: Vec<_> = (0..width).map(|i| format!("column-{i}")).collect();
    let names: Vec<_> = names.iter().map(String::as_str).collect();
    let codes: Vec<_> = (0..classes.len() as i64).collect();
    let execute = |x: &[f64], y: Vec<i64>, query: &[f64], n| {
        let fitted = N4mRolePipeline::fit_recipe(
            recipe,
            x,
            y.len(),
            width,
            Some(&names),
            &RoleTarget::ClassIds(y),
        )?;
        if fitted
            .pipeline()
            .classes()
            .map_err(|error| error.to_string())?
            != codes
        {
            return Err("the classifier changed the declared class order".into());
        }
        classify(&fitted, query, n, width, &names, &fields)
    };
    let inputs = |ids: &[usize]| {
        ids.iter()
            .flat_map(|i| x_fit[i * width..(i + 1) * width].iter().copied())
            .collect::<Vec<_>>()
    };
    let started = std::time::Instant::now();
    for fold in folds {
        let parse = |name| {
            serde_json::from_value::<Vec<usize>>(fold[name].clone())
                .map_err(|error| error.to_string())
        };
        let train = parse("train")?;
        let test = parse("test")?;
        let unique: HashSet<_> = train.iter().chain(&test).copied().collect();
        if train.is_empty()
            || test.is_empty()
            || train.len() + test.len() != rows
            || unique.len() != rows
            || unique.iter().any(|&i| i >= rows)
        {
            return Err("the calibration fold did not partition the calibration rows".into());
        }
        execute(
            &inputs(&train),
            train.iter().map(|&i| labels[i]).collect(),
            &inputs(&test),
            test.len(),
        )?;
    }
    let (predicted, values) = execute(&x_fit, labels, &x_eval, ids.len())?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let labels = predicted
        .iter()
        .map(|&code| classes.get(code as usize).ok_or("unknown predicted class"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut outputs = vec![
        json!({"name": "prediction_labels", "classes": classes, "sample_ids": ids, "values": labels}),
    ];
    for (field, values) in fields.iter().zip(values) {
        if values.len() != ids.len() * classes.len() {
            return Err(format!("{field} does not have one column per class"));
        }
        let table: Vec<_> = values.chunks_exact(classes.len()).collect();
        outputs
            .push(json!({"name": field, "classes": classes, "sample_ids": ids, "values": table}));
    }
    mapped_after_run(&library)?;
    println!(
        "{}",
        json!({"elapsed_ms": elapsed_ms, "outputs": outputs, "recipe_sha256": sha(&source),
                        "library_sha256": library.sha, "core_revision": CORE_REVISION,
                        "linkage": if METHODS_RUNTIME_LINKAGE == MethodsRuntimeLinkage::Linked { "linked" } else { "dynamic" }})
    );
    Ok(())
}
