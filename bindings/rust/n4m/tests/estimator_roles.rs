//! Generic estimator roles (ABI 2.13): typed manifest, one life cycle per
//! role, and the shared N4ME fixture written by the Python binding (also
//! replayed by R and JS/WASM) predicting identically in Rust.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use n4m::roles::{
    self, Estimator, FitInput, FitInputs, InputRequirement, MethodKind, ParamType, ParamValue,
    Params, ResultEntryKind,
};
use n4m::{Context, ErrorKind, MatrixRef};
use serde_json::Value;
use std::collections::BTreeSet;

#[path = "support/n4me_compat.rs"]
mod n4me_compat;

static_assertions::assert_not_impl_any!(Estimator: Send, Sync);
static_assertions::assert_not_impl_any!(Params: Send, Sync);
static_assertions::assert_not_impl_any!(roles::MethodResult: Send, Sync);

#[test]
fn aom_fit_result_has_utf8_names_in_score_row_order() {
    let ctx = Context::new().unwrap();
    let fixture = fixture();
    let x = Dense::new(&fixture["x_train"]);
    let y = Dense::new(&fixture["y_train"]);
    let mut est = Estimator::new(&ctx, "aom_pop.calibration", None).unwrap();
    est.fit(&ctx, &FitInputs::new(x.view()).y(y.view()))
        .unwrap();
    let result = est.fit_result().unwrap().unwrap();
    let names = result.string_vector("chain_names").unwrap();
    assert!(names.iter().any(|name| name == "Gaussian σ2"));
    assert!(result.entries().unwrap().iter().any(|entry| {
        entry.name == "chain_names" && entry.kind == ResultEntryKind::StringVector
    }));
    let scores = result.double_matrix("cv_scores").unwrap();
    let best = scores
        .data
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    assert_eq!(
        result.scalar("selected_chain_index").unwrap() as usize,
        best / scores.cols % names.len()
    );
    assert!(result.string_vector("cv_scores").is_err());
}

fn fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../parity/fixtures/estimator_roles_n4me.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("fixture JSON")
}

fn intrinsic_fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../parity/fixtures/intrinsic_diagnostics.v1.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("intrinsic fixture"))
        .expect("intrinsic fixture JSON")
}

/// Row-major owned matrix from nested JSON rows, or a column from a flat list.
struct Dense {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}
impl Dense {
    fn new(value: &Value) -> Self {
        let rows = value.as_array().expect("matrix");
        match rows[0].as_array() {
            Some(first) => Self {
                data: rows.iter().flat_map(floats).collect(),
                rows: rows.len(),
                cols: first.len(),
            },
            None => Self {
                data: floats(value),
                rows: rows.len(),
                cols: 1,
            },
        }
    }
    fn view(&self) -> MatrixRef<'_> {
        MatrixRef::row_major(&self.data, self.rows, self.cols).unwrap()
    }
}
fn floats(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(floats).collect(),
        other => vec![other.as_f64().expect("number")],
    }
}
fn ints(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .expect("int list")
        .iter()
        .map(|v| v.as_i64().expect("int"))
        .collect()
}
/// Fixture outputs were computed on Linux x86-64; iterative kernels drift by a
/// few ulps elsewhere (FMA contraction), so replays compare at 1e-9.
const REPLAY_TOL: f64 = 1e-9;

/// Fresh canonical `models.multiblock.mb_pls` prediction on the fixture `x_test` (see its use below).
/// Methods 1.7.0 Westerhuis MB-PLS; R multiblock 0.8.10 `mbpls` with its defaults agrees within 1.4e-15.
const MBPLS_FRESH_CANONICAL_PREDICT: [f64; 12] = [
    0.3188047872442812,
    1.9709732563778952,
    -1.0974421973267598,
    -3.2579020409447264,
    1.8392436009527648,
    -2.5780590222663866,
    0.10930332073476778,
    2.5258236554359517,
    0.4239700653850149,
    1.4071116028609347,
    1.8831249522228934,
    0.2419769677052903,
];

fn close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{label}[{i}]: {a} vs {e}"
        );
    }
}

/// Parameters from fixture JSON, typed by the native manifest.
fn params_for(ctx: &Context, method_id: &str, values: &Value) -> Params {
    let info = roles::method_info(method_id).unwrap();
    let mut params = Params::new(ctx, method_id).unwrap();
    for (name, value) in values.as_object().expect("params") {
        let declared = info.params.iter().find(|p| &p.name == name).unwrap();
        let typed = match declared.param_type {
            ParamType::Int => ParamValue::Int(value.as_i64().unwrap()),
            ParamType::Double => ParamValue::Double(value.as_f64().unwrap()),
            ParamType::Bool => ParamValue::Bool(value.as_bool().unwrap()),
            ParamType::Enum => ParamValue::Enum(value.as_str().unwrap().to_owned()),
            ParamType::IntArray => ParamValue::IntArray(ints(value)),
            ParamType::DoubleArray => ParamValue::DoubleArray(floats(value)),
        };
        params.set(name, &typed).unwrap();
    }
    params
}

/// Optional fit inputs of the fixture, added by their manifest names.
struct ExtraInputs {
    feature_groups: Vec<i64>,
    blocks: Vec<i64>,
    axis: Vec<f64>,
    groups: Vec<i64>,
    fold_ids: Vec<i64>,
    x_target: Dense,
    y_train: Dense,
}
impl ExtraInputs {
    fn new(fx: &Value) -> Self {
        Self {
            feature_groups: ints(&fx["feature_groups"]),
            blocks: ints(&fx["blocks"]),
            axis: floats(&fx["axis"]),
            groups: ints(&fx["groups"]),
            fold_ids: fx.get("fold_ids").map_or_else(Vec::new, ints),
            x_target: Dense::new(&fx["x_target"]),
            y_train: Dense::new(&fx["y_train"]),
        }
    }
    fn add<'a>(
        &'a self,
        mut inputs: FitInputs<'a>,
        names: &Value,
        labels: Option<&'a [i64]>,
    ) -> FitInputs<'a> {
        for name in names.as_array().unwrap() {
            inputs = match name.as_str().unwrap() {
                "feature_groups" => inputs.feature_groups(&self.feature_groups),
                "blocks" => inputs.blocks(&self.blocks),
                "axis" => inputs.axis(&self.axis),
                "X_target" => inputs.x_target(self.x_target.view()),
                "y" => inputs.y(self.y_train.view()),
                "groups" => inputs.groups(&self.groups),
                "labels" => inputs.labels(labels.expect("fixture procedure labels")),
                "fold_ids" => inputs.fold_ids(&self.fold_ids),
                other => panic!("fixture input {other}"),
            };
        }
        inputs
    }
}

fn regression_data() -> (Vec<f64>, Vec<f64>) {
    let (n, p) = (24, 8);
    let x: Vec<f64> = (0..n * p)
        .map(|k| {
            let (i, j) = ((k / p) as f64, (k % p) as f64);
            (0.37 * i + 0.11 * j).sin() + 0.05 * (1.3 * i * j).cos() + 1.0
        })
        .collect();
    let y = (0..n)
        .map(|i| x[i * p] - 0.5 * x[i * p + 3] + 0.25 * x[i * p + 6])
        .collect();
    (x, y)
}

#[test]
fn manifest_is_typed_and_matches_json() {
    let json = roles::manifest_json().unwrap();
    let manifest: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(manifest["abi"], {
        let (major, minor, patch) = n4m::runtime_abi_version().unwrap();
        format!("{}.{}.{}", major, minor, patch)
    });
    let methods = roles::methods().unwrap();
    let manifest_methods = manifest["methods"].as_array().unwrap();
    assert_eq!(manifest_methods.len(), methods.len());
    assert_eq!(
        manifest_methods
            .iter()
            .map(|method| method["method_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        methods
            .iter()
            .map(|method| method.method_id.as_str())
            .collect::<BTreeSet<_>>()
    );
    let cppls = roles::method_info("models.pls.cppls").unwrap();
    assert_eq!(cppls.kind, MethodKind::Estimator);
    assert_ne!(cppls.roles & roles::ROLE_REGRESSOR, 0);
    assert_eq!(cppls.input(FitInput::Y), InputRequirement::Required);
    assert_eq!(cppls.input(FitInput::Groups), InputRequirement::None);
    assert!(cppls.required_when.is_empty());
    let epo = roles::method_info("preprocessing.orthogonalization.epo").unwrap();
    assert_eq!(epo.input(FitInput::Y), InputRequirement::Optional);
    assert_eq!(
        epo.required_when,
        vec![
            roles::InputCondition {
                input: FitInput::Y,
                parameter: "differences".into(),
                values: vec![
                    ParamValue::Enum("regression".into()),
                    ParamValue::Enum("design".into())
                ],
            },
            roles::InputCondition {
                input: FitInput::Groups,
                parameter: "differences".into(),
                values: vec![ParamValue::Enum("groups".into())],
            },
        ]
    );
    let entry = |id: &str| {
        manifest_methods
            .iter()
            .find(|m| m["method_id"] == id)
            .unwrap()
    };
    let transfer = entry("utilities.transfer_metrics");
    assert_eq!(
        transfer["target_domain_alignment"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        entry("augmentation.environmental.temperature")["axis_unit_required"],
        "nm"
    );
    assert_eq!(
        entry("models.multiblock.rosa")["selection_outputs"],
        serde_json::json!(["selected_block_per_component"])
    );
    let n_components = cppls
        .params
        .iter()
        .find(|p| p.name == "n_components")
        .unwrap();
    assert_eq!(n_components.param_type, ParamType::Int);
    assert!(matches!(n_components.default, Some(ParamValue::Int(_))));

    let pls = roles::method_info("models.pls.pls_regression").unwrap();
    let solver = pls.params.iter().find(|p| p.name == "solver").unwrap();
    assert_eq!(solver.param_type, ParamType::Enum);
    match &solver.default {
        Some(ParamValue::Enum(label)) => assert!(solver.choices.contains(label)),
        other => panic!("solver default {other:?}"),
    }
    let ks = roles::method_info("splitters.kennard_stone").unwrap();
    assert_eq!(
        (ks.kind, ks.roles),
        (MethodKind::Procedure, roles::ROLE_SPLITTER)
    );

    let err = roles::method_info("models.pls.missing").unwrap_err();
    assert_eq!(err.kind, ErrorKind::InvalidArgument);
    assert!(err.message.contains("models.pls.missing"), "{err}");
}

#[test]
fn two_block_pls_roles_replay_their_outputs() {
    let ctx = Context::new().unwrap();
    let x = [
        3., 0., 0., -3., 0., 0., 0., 2., 0., 0., -2., 0., 0., 0., 1., 0., 0., -1.,
    ];
    let y = [3., 0., -3., 0., 0., 2., 0., -2., 0., 0., 0., 0.];
    let fit = FitInputs::new(MatrixRef::row_major(&x, 6, 3).unwrap())
        .y(MatrixRef::row_major(&y, 6, 2).unwrap());
    let query = MatrixRef::row_major(&[1., -2., 4.], 1, 3).unwrap();
    for id in ["models.pls.pls_canonical", "models.pls.pls_svd"] {
        let mut params = Params::new(&ctx, id).unwrap();
        params.set_bool("scale_x", false).unwrap();
        params.set_bool("scale_y", false).unwrap();
        let mut model = Estimator::new(&ctx, id, Some(&params)).unwrap();
        model.fit(&ctx, &fit).unwrap();
        let state = model.to_n4me(&ctx, false).unwrap();
        let replay = Estimator::from_n4me(&ctx, &state).unwrap();
        let scores = model.transform(&ctx, query).unwrap();
        assert_eq!(scores, replay.transform(&ctx, query).unwrap());
        assert!((scores.data[0] - 1.).abs() < 1e-12 && (scores.data[1] + 2.).abs() < 1e-12);
        if id == "models.pls.pls_canonical" {
            assert_eq!(
                model.predict(&ctx, query).unwrap(),
                replay.predict(&ctx, query).unwrap()
            );
        } else {
            assert_eq!(model.capabilities().unwrap() & roles::CAP_PREDICT, 0);
            assert!(model.predict(&ctx, query).is_err());
        }
    }
}

#[test]
fn regressor_fit_predict_and_n4me_round_trip() {
    let ctx = Context::new().unwrap();
    let (x, y) = regression_data();
    let (xv, yv) = (
        MatrixRef::row_major(&x, 24, 8).unwrap(),
        MatrixRef::row_major(&y, 24, 1).unwrap(),
    );
    let mut params = Params::new(&ctx, "models.pls.cppls").unwrap();
    params.set_int("n_components", 3).unwrap();
    let mut est = Estimator::new(&ctx, "models.pls.cppls", Some(&params)).unwrap();
    assert!(!est.is_fitted().unwrap());
    assert_eq!(
        est.predict(&ctx, xv).unwrap_err().kind,
        ErrorKind::NotFitted
    );
    est.fit(&ctx, &FitInputs::new(xv).y(yv)).unwrap();
    assert!(est.is_fitted().unwrap());
    assert_eq!(est.method_id().unwrap(), "models.pls.cppls");
    assert_eq!(
        (est.n_features_in().unwrap(), est.n_outputs().unwrap()),
        (8, 1)
    );
    assert_ne!(est.capabilities().unwrap() & roles::CAP_PREDICT, 0);
    assert_eq!(
        est.params(&ctx)
            .unwrap()
            .int_values("n_components")
            .unwrap(),
        vec![3]
    );
    let predicted = est.predict(&ctx, xv).unwrap();
    assert_eq!((predicted.rows, predicted.cols), (24, 1));
    let rmse = (predicted
        .data
        .iter()
        .zip(&y)
        .map(|(p, t)| (p - t).powi(2))
        .sum::<f64>()
        / 24.0)
        .sqrt();
    assert!(rmse < 0.1, "rmse {rmse}");

    // A column-major copy of X, read through strides, predicts identically.
    let col_major: Vec<f64> = (0..8)
        .flat_map(|j| (0..24).map(move |i| (i, j)))
        .map(|(i, j)| x[i * 8 + j])
        .collect();
    let strided = MatrixRef::strided(&col_major, 24, 8, 1, 24).unwrap();
    assert_eq!(est.predict(&ctx, strided).unwrap(), predicted);
    assert!(MatrixRef::strided(&col_major, 24, 8, 1, 25).is_err());

    let bytes = est.to_n4me(&ctx, false).unwrap();
    assert_eq!(&bytes[..4], b"N4ME");
    let restored = Estimator::from_n4me(&ctx, &bytes).unwrap();
    assert_eq!(restored.predict(&ctx, xv).unwrap(), predicted);
    assert_eq!(restored.to_n4me(&ctx, false).unwrap(), bytes);
    assert_eq!(
        restored
            .params(&ctx)
            .unwrap()
            .int_values("n_components")
            .unwrap(),
        vec![3]
    );

    // Roles and inputs are enforced natively.
    assert_eq!(
        est.transform(&ctx, xv).unwrap_err().kind,
        ErrorKind::Unsupported
    );
    let groups = vec![1i64; 24];
    let err = est
        .fit(&ctx, &FitInputs::new(xv).y(yv).groups(&groups))
        .unwrap_err();
    assert!(err.message.contains("not used"), "{err}");
    let err = Estimator::new(&ctx, "models.sparse.group_sparse_pls", None)
        .unwrap()
        .fit(&ctx, &FitInputs::new(xv).y(yv))
        .unwrap_err();
    assert!(err.message.contains("feature_groups"), "{err}");
    let mut bogus = Params::new(&ctx, "models.pls.pls_regression").unwrap();
    let err = bogus.set_enum("solver", "bogus").err().unwrap();
    assert!(err.message.contains("solver"), "{err}");
    let err = bogus.set_int("no_such_parameter", 1).err().unwrap();
    assert!(err.message.contains("no_such_parameter"), "{err}");
    ctx.set_max_state_bytes(8).unwrap();
    assert!(Estimator::from_n4me(&ctx, &bytes).is_err());
}

#[test]
fn standard_scale_preserves_train_population_and_native_replay() {
    let ctx = Context::new().unwrap();
    let training = [1., 4., 3., 4., 5., 4.];
    let heldout = [7., 4.];
    let training_view = MatrixRef::row_major(&training, 3, 2).unwrap();
    let heldout_view = MatrixRef::row_major(&heldout, 1, 2).unwrap();
    let mut estimator = Estimator::new(&ctx, "preprocessing.scaling.standard_scale", None).unwrap();
    estimator.fit(&ctx, &FitInputs::new(training_view)).unwrap();
    let transformed = estimator.transform(&ctx, heldout_view).unwrap();
    // Independent constants: train mean=3, population variance=8/3;
    // the constant second column stays zero and heldout never refits.
    close(
        &transformed.data,
        &[2.449489742783178, 0.],
        1e-12,
        "population scale",
    );
    let state = estimator.to_n4me(&ctx, false).unwrap();
    let restored = Estimator::from_n4me(&ctx, &state).unwrap();
    assert_eq!(restored.transform(&ctx, heldout_view).unwrap(), transformed);
    assert_eq!(restored.to_n4me(&ctx, false).unwrap(), state);
}

#[test]
fn transformer_selector_classifier_and_filter() {
    let ctx = Context::new().unwrap();
    let fx = fixture();
    let x_train = Dense::new(&fx["x_train"]);
    let x_test = Dense::new(&fx["x_test"]);
    let y_train = Dense::new(&fx["y_train"]);
    let y_test = Dense::new(&fx["y_test"]);
    let labels = ints(&fx["labels_train"]);

    let mut snv = Estimator::new(&ctx, "preprocessing.scatter.snv", None).unwrap();
    snv.fit(&ctx, &FitInputs::new(x_train.view())).unwrap();
    let out = snv.transform(&ctx, x_test.view()).unwrap();
    assert_eq!((out.rows, out.cols), (x_test.rows, x_test.cols));
    for row in out.data.chunks(out.cols) {
        let mean = row.iter().sum::<f64>() / row.len() as f64;
        assert!(mean.abs() < 1e-12);
    }
    assert_eq!(
        snv.predict(&ctx, x_test.view()).unwrap_err().kind,
        ErrorKind::Unsupported
    );

    let mut params = Params::new(&ctx, "filters.correlation").unwrap();
    params.set_int("top_k", 4).unwrap();
    let mut selector = Estimator::new(&ctx, "filters.correlation", Some(&params)).unwrap();
    selector
        .fit(&ctx, &FitInputs::new(x_train.view()).y(y_train.view()))
        .unwrap();
    let selected = selector.selected_indices().unwrap();
    assert_eq!(selected.len(), 4);
    let mut ascending = selected.clone();
    ascending.sort_unstable();
    let subset = selector.transform(&ctx, x_test.view()).unwrap();
    assert_eq!(subset.cols, 4);
    for (row, out_row) in subset.data.chunks(4).enumerate() {
        let expected: Vec<f64> = ascending
            .iter()
            .map(|&j| x_test.data[row * x_test.cols + j as usize])
            .collect();
        assert_eq!(out_row, &expected[..]);
    }

    let mut qda = Estimator::new(&ctx, "models.classification.pls_qda", None).unwrap();
    qda.fit(&ctx, &FitInputs::new(x_train.view()).labels(&labels))
        .unwrap();
    let classes = qda.classes().unwrap();
    let distinct: Vec<i64> = labels
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(classes, distinct);
    let proba = qda.predict_proba(&ctx, x_test.view()).unwrap();
    assert_eq!(proba.cols, classes.len());
    let predicted = qda.predict_labels(&ctx, x_test.view()).unwrap();
    for (row, label) in proba.data.chunks(proba.cols).zip(&predicted) {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let best = (0..row.len()).fold(0, |b, k| if row[k] > row[b] { k } else { b });
        assert_eq!(classes[best], *label);
    }
    assert_eq!(
        qda.decision_function(&ctx, x_test.view()).unwrap().cols,
        classes.len()
    );

    let mut filter = Estimator::new(&ctx, "filters.high_leverage", None).unwrap();
    filter.fit(&ctx, &FitInputs::new(x_train.view())).unwrap();
    let mask = filter
        .apply_mask(&ctx, x_test.view(), Some(y_test.view()))
        .unwrap();
    assert_eq!(mask.len(), x_test.rows);
    assert_eq!(filter.apply_mask(&ctx, x_test.view(), None).unwrap(), mask);
}

#[test]
fn recorded_draws_replace_the_seeded_stream_of_a_stochastic_selector() {
    // BVE draws exactly one record: the calibration permutation of 0..n-1 (ABI 2.29).
    let ctx = Context::new().unwrap();
    let (rows, cols) = (20usize, 8usize);
    let x: Vec<f64> = (0..rows * cols)
        .map(|k| ((k * 37 % 101) as f64 * 0.13).sin() + 0.01 * k as f64)
        .collect();
    let y: Vec<f64> = (0..rows)
        .map(|i| x[i * cols] + 0.5 * x[i * cols + 3])
        .collect();
    let xv = MatrixRef::row_major(&x, rows, cols).unwrap();
    let yv = MatrixRef::row_major(&y, rows, 1).unwrap();
    let mut params = Params::new(&ctx, "selection.bve").unwrap();
    params.set_int("n_components", 2).unwrap();
    params.set_double("ratio", 0.75).unwrap();
    params.set_double("vip_threshold", 1.0).unwrap();

    let identity: Vec<f64> = (0..rows).map(|i| i as f64).collect();
    let records: [&[f64]; 1] = [&identity];
    let mut est = Estimator::new(&ctx, "selection.bve", Some(&params)).unwrap();
    est.fit(&ctx, &FitInputs::new(xv).y(yv).draws(&records))
        .unwrap();
    assert!(!est.selected_indices().unwrap().is_empty());

    let short: [&[f64]; 1] = [&identity[1..]];
    let mut refused = Estimator::new(&ctx, "selection.bve", Some(&params)).unwrap();
    let err = refused
        .fit(&ctx, &FitInputs::new(xv).y(yv).draws(&short))
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::ShapeMismatch, "{}", err.message);
    assert!(err.message.contains("draws"), "{}", err.message);
}

#[test]
fn procedures_split_augment_and_run() {
    let ctx = Context::new().unwrap();
    let fx = fixture();
    let x_train = Dense::new(&fx["x_train"]);
    let x_predictions = Dense::new(&fx["x_predictions"]);
    let y_train = Dense::new(&fx["y_train"]);

    let split = roles::run_procedure(
        &ctx,
        "splitters.kennard_stone",
        None,
        &FitInputs::new(x_train.view()),
    )
    .unwrap();
    let folds = split.folds().unwrap();
    assert_eq!(folds.len(), 1);
    let mut rows: Vec<i64> = folds[0]
        .train
        .iter()
        .chain(&folds[0].test)
        .copied()
        .collect();
    rows.sort_unstable();
    assert_eq!(rows, (0..x_train.rows as i64).collect::<Vec<_>>());

    let mut params = Params::new(&ctx, "augmentation.noise.gaussian_noise").unwrap();
    params.set_int("seed", 3).unwrap();
    let augment = |params: &Params| {
        roles::run_procedure(
            &ctx,
            "augmentation.noise.gaussian_noise",
            Some(params),
            &FitInputs::new(x_train.view()),
        )
        .unwrap()
        .double_matrix("X")
        .unwrap()
    };
    let noisy = augment(&params);
    assert_eq!((noisy.rows, noisy.cols), (x_train.rows, x_train.cols));
    assert_ne!(noisy.data, x_train.data);
    assert_eq!(augment(&params), noisy);

    let metrics = roles::run_procedure(
        &ctx,
        "diagnostics.regression_metrics",
        None,
        &FitInputs::new(x_predictions.view()).y(y_train.view()),
    )
    .unwrap();
    let entries = metrics.entries().unwrap();
    assert!(entries.iter().all(|e| e.kind == ResultEntryKind::Scalar));
    let rmse = metrics.scalar("rmse").unwrap();
    let expected = &fx["procedures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["method_id"] == "diagnostics.regression_metrics")
        .unwrap()["outputs"]["rmse"];
    close(&[rmse], &[expected.as_f64().unwrap()], 1e-12, "rmse");
    assert!(metrics
        .scalar("missing")
        .unwrap_err()
        .message
        .contains("missing"));
    assert_eq!(
        roles::run_procedure(
            &ctx,
            "models.pls.cppls",
            None,
            &FitInputs::new(x_train.view())
        )
        .err()
        .unwrap()
        .kind,
        ErrorKind::InvalidArgument
    );
}

#[test]
fn replays_the_cross_language_fixture() {
    let ctx = Context::new().unwrap();
    let fresh_path = std::env::var_os("N4M_ROLE_FIXTURE");
    if fresh_path.is_some() {
        let mode = if cfg!(feature = "dynamic") {
            "dynamic"
        } else {
            "linked"
        };
        println!("N4M_BINDING_RUNTIME {mode} {}", env!("CARGO_PKG_VERSION"));
    }
    let fx = fresh_path.as_ref().map_or_else(fixture, |path| {
        serde_json::from_slice(&std::fs::read(path).expect("fresh fixture")).expect("fresh JSON")
    });
    let refits: Value = if fresh_path.is_none() {
        serde_json::from_str(include_str!(
            "../../../../parity/fixtures/estimator_roles_refits.json"
        ))
        .expect("canonical refit fixture")
    } else {
        Value::Null
    };
    let x_train = Dense::new(&fx["x_train"]);
    let x_test = Dense::new(&fx["x_test"]);
    let y_train = Dense::new(&fx["y_train"]);
    let y_test = Dense::new(&fx["y_test"]);
    let labels = ints(&fx["labels_train"]);
    let extra = ExtraInputs::new(&fx);
    let (xt, xtest) = (x_train.view(), x_test.view());

    let cases = fx["cases"].as_array().unwrap();
    let procedures = fx["procedures"].as_array().unwrap();
    let methods = roles::methods().unwrap();
    let listed: BTreeSet<_> = cases
        .iter()
        .chain(procedures)
        .map(|case| case["method_id"].as_str().unwrap())
        .collect();
    let declared: BTreeSet<_> = methods
        .iter()
        .map(|method| method.method_id.as_str())
        .collect();
    if fresh_path.is_some() {
        assert_eq!(
            listed, declared,
            "the current fixture covers every manifest method"
        );
    } else {
        assert!(
            listed.is_subset(&declared),
            "the historical fixture refers to known methods"
        );
    }

    let close = |actual: &[f64], expected: &[f64], tol: f64, label: &str| {
        close(actual, expected, tol, label);
        if fresh_path.is_some() {
            let maximum = actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).abs() / (1.0 + e.abs()))
                .fold(0.0, f64::max);
            println!(
                "BINDING_ROLE_OPERAND {}",
                serde_json::json!({
                    "label": label,
                    "samples": actual.len(),
                    "max_scaled_error": maximum,
                    "tolerance": tol,
                    "actual": actual,
                    "reference": expected,
                })
            );
        }
    };
    let check = |est: &Estimator, case: &Value, tol: f64, label: &str, evaluate: MatrixRef<'_>| {
        let caps = est.capabilities().unwrap();
        assert_eq!(
            case.get("predict").is_some(),
            caps & roles::CAP_PREDICT != 0,
            "{label}"
        );
        if let Some(expected) = case.get("predict") {
            close(
                &est.predict(&ctx, evaluate).unwrap().data,
                &floats(expected),
                tol,
                label,
            );
        } else {
            assert_eq!(
                est.predict(&ctx, evaluate).unwrap_err().kind,
                ErrorKind::Unsupported
            );
        }
        assert_eq!(
            case.get("transform").is_some(),
            caps & roles::CAP_TRANSFORM != 0,
            "{label}"
        );
        if let Some(expected) = case.get("transform") {
            close(
                &est.transform(&ctx, evaluate).unwrap().data,
                &floats(expected),
                tol,
                label,
            );
        }
        if let Some(expected) = case.get("selected_indices") {
            assert_eq!(est.selected_indices().unwrap(), ints(expected), "{label}");
        }
        if let Some(expected) = case.get("mask") {
            let mask: Vec<f64> = est
                .apply_mask(&ctx, evaluate, Some(y_test.view()))
                .unwrap()
                .into_iter()
                .map(|keep| f64::from(u8::from(keep)))
                .collect();
            close(&mask, &floats(expected), 0.0, &format!("{label} mask"));
        }
        if let Some(expected) = case.get("classes") {
            assert_eq!(est.classes().unwrap(), ints(expected), "{label}");
            assert_eq!(
                est.predict_labels(&ctx, evaluate).unwrap(),
                ints(&case["predict_labels"]),
                "{label}"
            );
            close(
                &est.decision_function(&ctx, evaluate).unwrap().data,
                &floats(&case["decision_function"]),
                tol,
                label,
            );
            match case.get("predict_proba") {
                Some(expected) => close(
                    &est.predict_proba(&ctx, evaluate).unwrap().data,
                    &floats(expected),
                    tol,
                    label,
                ),
                None => assert_eq!(
                    est.predict_proba(&ctx, evaluate).unwrap_err().kind,
                    ErrorKind::Unsupported,
                    "{label} must not define probabilities"
                ),
            }
        }
    };

    let mut imported = 0;
    for case in cases {
        let method_id = case["method_id"].as_str().unwrap();
        let control = &refits[method_id];
        let params = params_for(
            &ctx,
            method_id,
            control.get("params").unwrap_or(&case["params"]),
        );
        let mut fitted = Estimator::new(&ctx, method_id, Some(&params)).unwrap();
        let train = control.get("x_train").map(Dense::new);
        let evaluate = control.get("x_test").map(Dense::new);
        let x_fit = train.as_ref().map_or(xt, Dense::view);
        let x_eval = evaluate.as_ref().map_or(xtest, Dense::view);
        let response = control.get("y_train").map(Dense::new).or_else(|| {
            case.get("y")
                .map(|name| Dense::new(&fx[name.as_str().unwrap()]))
        });
        let base = if case.get("classes").is_some() {
            FitInputs::new(x_fit).labels(&labels)
        } else if let Some(response) = &response {
            FitInputs::new(x_fit).y(response.view())
        } else {
            FitInputs::new(x_fit).y(y_train.view())
        };
        fitted
            .fit(&ctx, &extra.add(base, &case["fit_inputs"], None))
            .unwrap_or_else(|e| panic!("{method_id} fit: {e}"));
        // Fresh MBPLS is the canonical scale_x = 0 configuration; the frozen `case["predict"]` is the
        // LEGACY expectation and stays only for the old-packet replay below. The fresh reference is
        // the Methods 1.7.0 Westerhuis MB-PLS prediction, checked against R `multiblock::mbpls`.
        let fresh_case;
        let fresh: &Value = if fresh_path.is_none() && method_id == "models.multiblock.mb_pls" {
            let mut with_literal = case.clone();
            with_literal["predict"] = serde_json::json!(MBPLS_FRESH_CANONICAL_PREDICT);
            fresh_case = with_literal;
            &fresh_case
        } else if [
            "predict",
            "mask",
            "predict_labels",
            "decision_function",
            "selected_indices",
            "transform",
        ]
        .iter()
        .any(|field| control.get(field).is_some())
        {
            // A refit control replaces the stored outputs whose fresh fit changed.
            let mut with_literal = case.clone();
            for field in [
                "predict",
                "mask",
                "predict_labels",
                "decision_function",
                "selected_indices",
                "transform",
            ] {
                if let Some(value) = control.get(field) {
                    with_literal[field] = value.clone();
                }
            }
            fresh_case = with_literal;
            &fresh_case
        } else {
            case
        };
        check(
            &fitted,
            fresh,
            1e-9,
            &format!("{method_id} Rust fit"),
            x_eval,
        );

        let Some(encoded) = case["n4me_base64"].as_str() else {
            if fresh_path.is_some() {
                println!("BINDING_ROLE_PASS {method_id} fit");
            }
            continue; // train-only filter without a serializable state
        };
        let payload = STANDARD.decode(encoded).unwrap();
        let est = Estimator::from_n4me(&ctx, &payload).unwrap();
        assert_eq!(est.method_id().unwrap(), method_id);
        check(&est, case, REPLAY_TOL, method_id, xtest);
        let reexported = est.to_n4me(&ctx, true).unwrap();
        if fresh_path.is_some() {
            assert!(payload == reexported, "{method_id} changed on re-export");
            println!("BINDING_ROLE_PASS {method_id} fit_and_replay");
        } else {
            let writer: Vec<u32> = case["writer_abi"]
                .as_str()
                .unwrap_or("2.15.0")
                .split('.')
                .map(|v| v.parse().unwrap())
                .collect();
            n4me_compat::assert_reexport_equivalent_from(
                &ctx,
                &payload,
                &reexported,
                method_id,
                (writer[0], writer[1], writer[2]),
            );
        }
        imported += 1;
    }

    let (mut folds, mut augmented, mut runs) = (0, 0, 0);
    for case in procedures {
        let method_id = case["method_id"].as_str().unwrap();
        let x = Dense::new(&fx[case["x"].as_str().unwrap()]);
        let labels = case.get("labels").map(ints);
        let params = case.get("params").map(|p| params_for(&ctx, method_id, p));
        let target = case["y"].as_str().map(|name| Dense::new(&fx[name]));
        let mut inputs = extra.add(FitInputs::new(x.view()), &case["inputs"], labels.as_deref());
        if let Some(target) = &target {
            inputs = inputs.y(target.view());
        }
        let result = roles::run_procedure(&ctx, method_id, params.as_ref(), &inputs)
            .unwrap_or_else(|e| panic!("{method_id}: {e}"));
        if let Some(expected) = case.get("folds") {
            let got: Vec<(Vec<i64>, Vec<i64>)> = result
                .folds()
                .unwrap()
                .into_iter()
                .map(|f| (f.train, f.test))
                .collect();
            let want: Vec<(Vec<i64>, Vec<i64>)> = expected
                .as_array()
                .unwrap()
                .iter()
                .map(|f| (ints(&f[0]), ints(&f[1])))
                .collect();
            assert_eq!(got.len(), want.len(), "{method_id} fold count");
            for (i, ((train, test), (expected_train, expected_test))) in
                got.iter().zip(&want).enumerate()
            {
                for (phase, actual, expected) in [
                    ("train", train, expected_train),
                    ("test", test, expected_test),
                ] {
                    // This fixture contains at most 48 rows, so all indices are exact in binary64.
                    let numeric = |indices: &[i64]| {
                        indices
                            .iter()
                            .map(|&index| index as f64)
                            .collect::<Vec<_>>()
                    };
                    close(
                        &numeric(actual),
                        &numeric(expected),
                        0.0,
                        &format!("{method_id} fold {i} {phase}"),
                    );
                }
            }
            folds += 1;
        }
        if let Some(expected) = case.get("X") {
            let got = result.double_matrix("X").unwrap();
            assert_eq!((got.rows, got.cols), (x.rows, x.cols));
            close(&got.data, &floats(expected), REPLAY_TOL, method_id);
            augmented += 1;
        }
        if let Some(expected) = case.get("outputs") {
            let expected = expected.as_object().unwrap();
            let entries = result.entries().unwrap();
            assert_eq!(
                entries
                    .iter()
                    .map(|e| e.name.as_str())
                    .collect::<BTreeSet<_>>(),
                expected.keys().map(String::as_str).collect::<BTreeSet<_>>(),
                "{method_id} outputs"
            );
            for entry in entries {
                let name = &entry.name;
                let got: Vec<f64> = match entry.kind {
                    ResultEntryKind::DoubleMatrix => result.double_matrix(name).unwrap().data,
                    ResultEntryKind::IntVector => result
                        .int_vector(name)
                        .unwrap()
                        .into_iter()
                        .map(f64::from)
                        .collect(),
                    ResultEntryKind::Int64Vector => result
                        .int64_vector(name)
                        .unwrap()
                        .into_iter()
                        .map(|v| v as f64)
                        .collect(),
                    ResultEntryKind::Scalar => vec![result.scalar(name).unwrap()],
                    ResultEntryKind::StringVector => {
                        let want: Vec<&str> = expected[name]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|item| item.as_str().unwrap())
                            .collect();
                        assert_eq!(
                            result.string_vector(name).unwrap(),
                            want,
                            "{method_id}.{name}"
                        );
                        continue;
                    }
                };
                let mut want = floats(&expected[name]);
                let mut got = got;
                if let Some(mask) = case.get("nan_masks").and_then(|m| m.get(name)) {
                    let mask = floats(mask);
                    let actual: Vec<_> = got.iter().map(|x| f64::from(x.is_nan())).collect();
                    close(&actual, &mask, 0.0, &format!("{name} NaN mask"));
                    assert_eq!(want.len(), mask.len());
                    got.retain(|v| !v.is_nan());
                    want = want
                        .into_iter()
                        .zip(mask)
                        .filter_map(|(v, m)| (m == 0.0).then_some(v))
                        .collect();
                }
                close(&got, &want, 1e-9, &format!("{method_id}.{name}"));
            }
            runs += 1;
        }
        if fresh_path.is_some() {
            println!("BINDING_ROLE_PASS {method_id} run");
        }
    }
    assert_eq!(folds + augmented + runs, procedures.len());
    println!(
        "estimator roles: {} estimators ({imported} N4ME states) and {} procedures \
         ({folds} splitters, {augmented} augmenters, {runs} generic) reproduced in Rust",
        cases.len(),
        procedures.len()
    );
}

#[test]
fn ragged_summary_matches_independent_population_statistics() {
    let context = Context::new().unwrap();
    let values = vec![1., 2., 3., 4., 6., 8.];
    let x = MatrixRef::row_major(&values, 3, 2).unwrap();
    let mut params = Params::new(&context, "utilities.ragged_summary").unwrap();
    params
        .set("offsets", &ParamValue::IntArray(vec![0, 2, 3]))
        .unwrap();
    params
        .set(
            "time_coordinates",
            &ParamValue::DoubleArray(vec![0., 0.25, 0.]),
        )
        .unwrap();
    let result = roles::run_procedure(
        &context,
        "utilities.ragged_summary",
        Some(&params),
        &FitInputs::new(x),
    )
    .unwrap();
    let output = result.double_matrix("features").unwrap();
    assert_eq!((output.rows, output.cols), (2, 11));
    assert_eq!(
        output.data,
        vec![
            2., 1., 1., 3., 3., 1., 2., 4., 2., 0.25, 1., 6., 0., 6., 6., 8., 0., 8., 8., 1., 0.,
            1.
        ]
    );
}

/// Mixtures, samplers, detector noise, ATR and the normal law of the augmenters postdate the frozen
/// fixture. The stored references come from SciPy, NumPy and tmm (`parity/synthesis_reference.py`).
#[test]
fn synthesis_methods_give_the_stored_references() {
    let ctx = Context::new().unwrap();
    let doc: Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/synthesis_v1.json"
    ))
    .unwrap();
    for (name, case) in doc["cases"].as_object().unwrap() {
        let id = case["method_id"].as_str().unwrap();
        let params = params_for(&ctx, id, &case["params"]);
        let x = Dense::new(&case["X"]);
        let axis = case.get("axis").map_or_else(Vec::new, floats);
        let mut inputs = FitInputs::new(x.view());
        if !axis.is_empty() {
            inputs = inputs.axis(&axis);
        }
        let actual = match case["output"].as_str().unwrap() {
            "transform" => {
                let mut model = Estimator::new(&ctx, id, Some(&params)).unwrap();
                model.fit(&ctx, &inputs).unwrap();
                let out = model.transform(&ctx, x.view()).unwrap();
                let state = model.to_n4me(&ctx, false).unwrap();
                let replay = Estimator::from_n4me(&ctx, &state).unwrap();
                assert_eq!(replay.transform(&ctx, x.view()).unwrap(), out);
                out.data
            }
            "labels" => {
                let result = roles::run_procedure(&ctx, id, Some(&params), &inputs).unwrap();
                let labels = result.int64_vector("labels").unwrap();
                labels.iter().map(|v| *v as f64).collect()
            }
            output => {
                let result = roles::run_procedure(&ctx, id, Some(&params), &inputs).unwrap();
                let entry = if output == "augment" { "X" } else { output };
                result.double_matrix(entry).unwrap().data
            }
        };
        let (expected, tolerance) = (floats(&case["expected"]), floats(&case["tolerance"]));
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (a, e) in actual.iter().zip(&expected) {
            assert!(
                (a - e).abs() <= tolerance[0] + tolerance[1] * e.abs(),
                "{name}: {a} vs {e}"
            );
        }
    }
}

/// The stored intervals come from `scipy.stats.bootstrap`.
#[test]
fn paired_bootstrap_gives_the_stored_intervals() {
    let ctx = Context::new().unwrap();
    let id = "diagnostics.paired_bootstrap";
    let doc: Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/paired_bootstrap_v1.json"
    ))
    .unwrap();
    let tolerance = doc["tolerance"].as_f64().unwrap();
    for (name, case) in doc["cases"].as_object().unwrap() {
        let params = params_for(&ctx, id, &case["params"]);
        let x = Dense::new(&case["X"]);
        let y = case.get("y").map(Dense::new);
        let groups = case.get("groups").map(ints);
        let mut inputs = FitInputs::new(x.view());
        if let Some(y) = &y {
            inputs = inputs.y(y.view());
        }
        if let Some(groups) = &groups {
            inputs = inputs.groups(groups);
        }
        let result = roles::run_procedure(&ctx, id, Some(&params), &inputs).unwrap();
        let interval = result.double_matrix("interval").unwrap().data;
        let expected = floats(&case["interval"]);
        let scalar = |entry: &str| (result.scalar(entry).unwrap(), floats(&case[entry])[0]);
        for (found, stored) in [
            scalar("difference"),
            scalar("standard_error"),
            (interval[0], expected[0]),
            (interval[1], expected[1]),
        ] {
            assert!(
                (found - stored).abs() <= tolerance,
                "{name}: {found} vs {stored}"
            );
        }
    }
}

/// AOM-PLS-DA postdates the frozen fixture. Its stored reference is an enumeration by
/// `pls::simpls.fit` and scikit-learn.
#[test]
fn aom_pls_da_gives_the_enumerated_selection_and_probabilities() {
    let ctx = Context::new().unwrap();
    let doc: Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/aom_pls_da_v1.json"
    ))
    .unwrap();
    let ints = |value: &Value| -> Vec<i64> { serde_json::from_value(value.clone()).unwrap() };
    for (name, case) in doc["cases"].as_object().unwrap() {
        let data = &doc["data"][case["data"].as_str().unwrap()];
        let (x, held) = (Dense::new(&data["X"]), Dense::new(&data["X_new"]));
        let mut params = Params::new(&ctx, "aom_pop.aom_pls_da").unwrap();
        let selection = case["selection"].as_str().unwrap().to_owned();
        let mut set = |key: &str, value: ParamValue| {
            params.set(key, &value).unwrap();
        };
        set("selection", ParamValue::Enum(selection));
        for key in ["n_components", "max_components"] {
            set(key, ParamValue::Int(case[key].as_i64().unwrap()));
        }
        set("C", ParamValue::Double(case["C"].as_f64().unwrap()));
        if case["n_operators"] == 1 {
            set("op_kinds", ParamValue::IntArray(vec![0]));
            set("param_offsets", ParamValue::IntArray(vec![0, 0]));
            set("op_params", ParamValue::DoubleArray(vec![]));
        }
        let mut model = Estimator::new(&ctx, "aom_pop.aom_pls_da", Some(&params)).unwrap();
        let (labels, folds) = (ints(&data["y"]), ints(&case["fold_ids"]));
        let mut inputs = FitInputs::new(x.view()).labels(&labels);
        if case["default_folds"] == false {
            inputs = inputs.fold_ids(&folds);
        }
        model.fit(&ctx, &inputs).unwrap();
        let probabilities = model.predict_proba(&ctx, held.view()).unwrap();
        let expected = Dense::new(&case["probabilities"]);
        for (actual, expected) in probabilities.data.iter().zip(&expected.data) {
            assert!((actual - expected).abs() < 2e-8, "{name}");
        }
        assert_eq!(
            model.predict_labels(&ctx, held.view()).unwrap(),
            ints(&case["labels"]),
            "{name}"
        );
        let state = model.to_n4me(&ctx, false).unwrap();
        let replay = Estimator::from_n4me(&ctx, &state).unwrap();
        assert_eq!(
            replay.predict_proba(&ctx, held.view()).unwrap(),
            probabilities
        );
    }
}

/// The AOM-Ridge classifier postdates the frozen fixture. Its stored reference is an
/// enumeration by scikit-learn.
#[test]
fn aom_ridge_classifier_gives_the_enumerated_penalty_and_probabilities() {
    let ctx = Context::new().unwrap();
    let doc: Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/aom_ridge_classifier_v1.json"
    ))
    .unwrap();
    let ints = |value: &Value| -> Vec<i64> { serde_json::from_value(value.clone()).unwrap() };
    for (name, case) in doc["cases"].as_object().unwrap() {
        let data = &doc["data"][case["data"].as_str().unwrap()];
        let (x, held) = (Dense::new(&data["X"]), Dense::new(&data["X_new"]));
        let mut params = Params::new(&ctx, "aom_pop.aom_ridge_classifier").unwrap();
        let mut set = |key: &str, value: ParamValue| {
            params.set(key, &value).unwrap();
        };
        for (i, key) in ["alpha_grid_low", "alpha_grid_high"].iter().enumerate() {
            set(key, ParamValue::Double(case["grid"][i].as_f64().unwrap()));
        }
        let size = case["grid"][2].as_i64().unwrap();
        set("alpha_grid_size", ParamValue::Int(size));
        set("C", ParamValue::Double(case["C"].as_f64().unwrap()));
        if case["n_operators"] == 1 {
            set("op_kinds", ParamValue::IntArray(vec![0]));
            set("param_offsets", ParamValue::IntArray(vec![0, 0]));
            set("op_params", ParamValue::DoubleArray(vec![]));
        }
        let mut model =
            Estimator::new(&ctx, "aom_pop.aom_ridge_classifier", Some(&params)).unwrap();
        let (labels, folds) = (ints(&data["y"]), ints(&case["fold_ids"]));
        let mut inputs = FitInputs::new(x.view()).labels(&labels);
        if case["default_folds"] == false {
            inputs = inputs.fold_ids(&folds);
        }
        model.fit(&ctx, &inputs).unwrap();
        let probabilities = model.predict_proba(&ctx, held.view()).unwrap();
        let expected = Dense::new(&case["probabilities"]);
        for (actual, expected) in probabilities.data.iter().zip(&expected.data) {
            assert!((actual - expected).abs() < 1e-9, "{name}");
        }
        assert_eq!(
            model.predict_labels(&ctx, held.view()).unwrap(),
            ints(&case["labels"]),
            "{name}"
        );
        let state = model.to_n4me(&ctx, false).unwrap();
        let replay = Estimator::from_n4me(&ctx, &state).unwrap();
        assert_eq!(
            replay.predict_proba(&ctx, held.view()).unwrap(),
            probabilities
        );
    }
}

/// Koopman PLS postdates the frozen fixture. Its stored reference is scikit-learn for the PLS and
/// PyDMD for the dynamics.
#[test]
fn koopman_pls_gives_the_forecasts_of_the_reference() {
    let ctx = Context::new().unwrap();
    let doc: Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/koopman_pls_v1.json"
    ))
    .unwrap();
    for (name, case) in doc["cases"].as_object().unwrap() {
        let (x, y) = (Dense::new(&case["X"]), Dense::new(&case["y"]));
        let held = Dense::new(&case["X_new"]);
        let mut params = Params::new(&ctx, "models.specialized.koopman_pls").unwrap();
        for (key, value) in case["params"].as_object().unwrap() {
            let value = match value {
                Value::Bool(flag) => ParamValue::Bool(*flag),
                Value::String(choice) => ParamValue::Enum(choice.clone()),
                Value::Number(number) if number.is_i64() => {
                    ParamValue::Int(number.as_i64().unwrap())
                }
                number => ParamValue::Double(number.as_f64().unwrap()),
            };
            params.set(key, &value).unwrap();
        }
        let mut model =
            Estimator::new(&ctx, "models.specialized.koopman_pls", Some(&params)).unwrap();
        let groups: Vec<i64> = serde_json::from_value(case["groups"].clone()).unwrap();
        let time = floats(&case["time"]);
        let inputs = FitInputs::new(x.view())
            .y(y.view())
            .groups(&groups)
            .external_parameter(&time);
        model.fit(&ctx, &inputs).unwrap();
        let predictions = model.predict(&ctx, held.view()).unwrap();
        let expected = Dense::new(&case["predictions"]);
        for (actual, expected) in predictions.data.iter().zip(&expected.data) {
            assert!((actual - expected).abs() < 1e-9, "{name}");
        }
        let state = model.to_n4me(&ctx, false).unwrap();
        let replay = Estimator::from_n4me(&ctx, &state).unwrap();
        assert_eq!(replay.predict(&ctx, held.view()).unwrap(), predictions);
    }
}

/// OPLS (`models.pls.opls`) postdates the frozen fixture. Same contract as the accepted JS and C++
/// checks: surface and effective flags, native N4ME replay of predictions, scores and bytes. Its
/// kernel fixture oracle stays in the native `models_pls` suite (not duplicated here).
#[test]
fn opls_role_surface_and_native_state_replay() {
    let ctx = Context::new().unwrap();
    let fx = fixture();
    let (x_train, x_test) = (Dense::new(&fx["x_train"]), Dense::new(&fx["x_test"]));
    let y_train = Dense::new(&fx["y_train"]);

    // OPLS has no solver parameter.
    let mut refused = Params::new(&ctx, "models.pls.opls").unwrap();
    assert!(refused
        .set("solver", &ParamValue::Enum("nipals".to_owned()))
        .is_err());

    let mut params = Params::new(&ctx, "models.pls.opls").unwrap();
    params.set("n_components", &ParamValue::Int(3)).unwrap();
    params.set("scale_x", &ParamValue::Bool(false)).unwrap();
    params.set("scale_y", &ParamValue::Bool(false)).unwrap();
    let mut opls = Estimator::new(&ctx, "models.pls.opls", Some(&params)).unwrap();
    opls.fit(&ctx, &FitInputs::new(x_train.view()).y(y_train.view()))
        .unwrap();
    assert_eq!(opls.method_id().unwrap(), "models.pls.opls");
    let caps = opls.capabilities().unwrap();
    assert!(caps & roles::CAP_PREDICT != 0 && caps & roles::CAP_TRANSFORM != 0);
    assert_eq!(opls.transform_cols().unwrap(), 3);
    let effective =
        |est: &Estimator, name: &str| est.params(&ctx).unwrap().int_values(name).unwrap();
    for (name, value) in [
        ("n_components", 3),
        ("center_x", 1),
        ("scale_x", 0),
        ("center_y", 1),
        ("scale_y", 0),
    ] {
        assert_eq!(effective(&opls, name), vec![value], "{name}");
    }

    let predictions = opls.predict(&ctx, x_test.view()).unwrap();
    let scores = opls.transform(&ctx, x_test.view()).unwrap();
    assert_eq!(scores.cols, 3);
    let state = opls.to_n4me(&ctx, false).unwrap();
    let replay = Estimator::from_n4me(&ctx, &state).unwrap();
    assert_eq!(replay.method_id().unwrap(), "models.pls.opls");
    for (name, value) in [("n_components", 3), ("scale_x", 0), ("scale_y", 0)] {
        assert_eq!(effective(&replay, name), vec![value], "replay {name}");
    }
    assert_eq!(replay.predict(&ctx, x_test.view()).unwrap(), predictions);
    assert_eq!(replay.transform(&ctx, x_test.view()).unwrap(), scores);
    assert_eq!(replay.to_n4me(&ctx, false).unwrap(), state);
}

/// `utilities.finite_column_quantiles` (generic procedure/result contract) postdates the frozen
/// fixture; the literals are those of the accepted JS/WASM check (`run_finite_column_quantiles.mjs`).
#[test]
fn finite_column_quantiles_literal_contract() {
    let ctx = Context::new().unwrap();
    let id = "utilities.finite_column_quantiles";
    let run = |probabilities: &[f64],
               data: &[f64],
               rows: usize,
               cols: usize|
     -> Result<roles::MethodResult, n4m::Error> {
        let mut params = Params::new(&ctx, id)?;
        params.set(
            "probabilities",
            &ParamValue::DoubleArray(probabilities.to_vec()),
        )?;
        let x = MatrixRef::row_major(data, rows, cols)?;
        roles::run_procedure(&ctx, id, Some(&params), &FitInputs::new(x))
    };
    let counts = |result: &roles::MethodResult| -> Vec<i64> {
        result.int64_vector("finite_counts").unwrap_or_else(|_| {
            result
                .int_vector("finite_counts")
                .unwrap()
                .into_iter()
                .map(i64::from)
                .collect()
        })
    };
    let same = |actual: &[f64], expected: &[f64], label: &str| {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{label}[{i}]: {a} vs NaN");
            } else {
                assert!((a - e).abs() < 1e-12, "{label}[{i}]: {a} vs {e}");
            }
        }
    };
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let x = [
        3., 7., nan, inf, 1., inf, nan, 2., 4., -inf, inf, nan, 2., nan, -inf, 6.,
    ];
    let probabilities = [0.1, 0.5, 0.9, 0., 1., 0.5];
    let result = run(&probabilities, &x, 4, 4).unwrap();
    assert_eq!(counts(&result), vec![4, 1, 0, 2]);
    let quantiles = result.double_matrix("quantiles").unwrap();
    assert_eq!((quantiles.rows, quantiles.cols), (6, 4));
    same(
        &quantiles.data,
        &[
            1.3, 7., nan, 2.4, 2.5, 7., nan, 4., 3.7, 7., nan, 5.6, 1., 7., nan, 2., 4., 7., nan,
            6., 2.5, 7., nan, 4.,
        ],
        "quantiles",
    );
    // Later runs own their buffers; a singleton column and the endpoints are exact.
    let single = run(&probabilities, &[9., nan], 1, 2).unwrap();
    assert_eq!(counts(&single), vec![1, 0]);
    let single_q = single.double_matrix("quantiles").unwrap();
    assert_eq!((single_q.rows, single_q.cols), (6, 2));
    for row in single_q.data.chunks(2) {
        assert_eq!(row[0], 9.);
        assert!(row[1].is_nan());
    }
    let ends = run(&[1., 0.], &[-f64::MAX, f64::MAX], 2, 1).unwrap();
    assert_eq!(
        ends.double_matrix("quantiles").unwrap().data,
        vec![f64::MAX, -f64::MAX]
    );
    assert_eq!(counts(&ends), vec![2]);
    assert_eq!(counts(&result), vec![4, 1, 0, 2]);
    assert_eq!(quantiles.data[4], 2.5);
    // Invalid probabilities are refused; so are missing and empty ones.
    for bad in [&[-0.1][..], &[1.1], &[nan], &[inf], &[-inf], &[0.5, nan]] {
        assert!(run(bad, &x, 4, 4).is_err(), "{bad:?}");
    }
    assert_eq!(
        run(&[], &x, 4, 4)
            .err()
            .expect("empty probabilities must be refused")
            .kind,
        ErrorKind::InvalidArgument
    );
    let view = MatrixRef::row_major(&x, 4, 4).unwrap();
    assert_eq!(
        roles::run_procedure(&ctx, id, None, &FitInputs::new(view))
            .err()
            .expect("missing probabilities must be refused")
            .kind,
        ErrorKind::InvalidArgument
    );
}

#[test]
fn replays_intrinsic_diagnostics_fixture() {
    let ctx = Context::new().unwrap();
    let fixture = intrinsic_fixture();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let method_id = case["method_id"].as_str().unwrap();
        let x = Dense::new(&case["X"]);
        let target = case
            .get("X_target")
            .filter(|v| !v.is_null())
            .map(Dense::new);
        let params = params_for(&ctx, method_id, &case["parameters"]);
        let mut inputs = FitInputs::new(x.view());
        if let Some(target) = &target {
            inputs = inputs.x_target(target.view());
        }
        let result = roles::run_procedure(&ctx, method_id, Some(&params), &inputs)
            .unwrap_or_else(|e| panic!("{method_id}: {e}"));
        let expected = case["expected"].as_object().unwrap();
        let entries = result.entries().unwrap();
        assert_eq!(
            entries
                .iter()
                .map(|e| e.name.as_str())
                .collect::<BTreeSet<_>>(),
            expected.keys().map(String::as_str).collect::<BTreeSet<_>>(),
            "{method_id} outputs"
        );
        for entry in entries {
            let name = &entry.name;
            let label = format!("{method_id}.{name}");
            match entry.kind {
                ResultEntryKind::IntVector => {
                    let actual = result.int_vector(name).unwrap();
                    let wanted: Vec<i32> = ints(&expected[name])
                        .into_iter()
                        .map(|v| i32::try_from(v).unwrap())
                        .collect();
                    assert_eq!(actual, wanted, "{label}");
                }
                ResultEntryKind::Int64Vector => assert_eq!(
                    result.int64_vector(name).unwrap(),
                    ints(&expected[name]),
                    "{label}"
                ),
                ResultEntryKind::DoubleMatrix => close(
                    &result.double_matrix(name).unwrap().data,
                    &floats(&expected[name]),
                    REPLAY_TOL,
                    &label,
                ),
                ResultEntryKind::Scalar => close(
                    &[result.scalar(name).unwrap()],
                    &floats(&expected[name]),
                    REPLAY_TOL,
                    &label,
                ),
                ResultEntryKind::StringVector => assert_eq!(
                    result.string_vector(name).unwrap(),
                    expected[name]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|value| value.as_str().unwrap())
                        .collect::<Vec<_>>(),
                    "{label}"
                ),
            }
        }
    }
}

#[test]
fn moment_stack_fixed_roles() {
    fixed_stack_roles("moment_stack_fixed_roles_v1");
}

#[test]
fn linear_ridge_stack_fixed_roles() {
    fixed_stack_roles("linear_ridge_stack_fixed_roles_v1");
}

fn fixed_stack_roles(profile: &str) {
    let source = std::fs::read_to_string(format!(
        "{}/../../../parity/fixtures/{profile}.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let case: Value = serde_json::from_str(&source).unwrap();
    let ctx = Context::new().unwrap();
    let x = Dense::new(&case["x_train"]);
    let y = Dense::new(&case["y_train"]);
    let query = Dense::new(&case["x_test"]);
    let folds = ints(&case["fold_ids"]);
    let base_specs = case["base_models"].as_array().unwrap();
    let mut oof = vec![0.; x.rows * base_specs.len()];
    let mut query_bases = vec![0.; query.rows * base_specs.len()];
    for (column, base) in base_specs.iter().enumerate() {
        let id = base["method_id"].as_str().unwrap();
        let params = params_for(&ctx, id, &base["params"]);
        let mut model = Estimator::new(&ctx, id, Some(&params)).unwrap();
        model
            .fit(&ctx, &FitInputs::new(x.view()).y(y.view()).fold_ids(&folds))
            .unwrap();
        let result = model.fit_result().unwrap().unwrap();
        assert_eq!(
            result
                .int_vector("fold_ids")
                .unwrap()
                .iter()
                .map(|&f| i64::from(f))
                .collect::<Vec<_>>(),
            folds
        );
        let prediction = result.double_matrix("oof_predictions").unwrap();
        assert_eq!((prediction.rows, prediction.cols), (x.rows, 1));
        for (row, value) in prediction.data.into_iter().enumerate() {
            oof[row * base_specs.len() + column] = value;
        }
        let prediction = model.predict(&ctx, query.view()).unwrap();
        assert_eq!((prediction.rows, prediction.cols), (query.rows, 1));
        for (row, value) in prediction.data.into_iter().enumerate() {
            query_bases[row * base_specs.len() + column] = value;
        }
    }
    let spec = &case["meta_model"];
    let id = spec["method_id"].as_str().unwrap();
    let params = params_for(&ctx, id, &spec["params"]);
    let mut meta = Estimator::new(&ctx, id, Some(&params)).unwrap();
    let oof_view = MatrixRef::row_major(&oof, x.rows, base_specs.len()).unwrap();
    meta.fit(&ctx, &FitInputs::new(oof_view).y(y.view()))
        .unwrap();
    let query_view = MatrixRef::row_major(&query_bases, query.rows, base_specs.len()).unwrap();
    let prediction = meta.predict(&ctx, query_view).unwrap();
    for (label, actual) in [
        ("oof_predictions", oof.as_slice()),
        ("base_predictions", query_bases.as_slice()),
        ("predictions", prediction.data.as_slice()),
    ] {
        let expected = floats(&case[label]);
        close(actual, &expected, 2e-8, label);
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0., f64::max);
        println!(
            "{} {label} {max_error:.17e}",
            if cfg!(feature = "dynamic") {
                "rust_dynamic"
            } else {
                "rust_linked"
            }
        );
    }
}

#[test]
fn linear_ridge_grid_uses_only_the_supplied_training_trace() {
    let context = Context::new().unwrap();
    let method = "aom_pop.linear_ridge_grid";
    for (column_major, rows, cols, scale) in [
        (
            &[10., 12., 16., 4., -8., -1., 2., 4., 0., 2., 0., 3.][..],
            4,
            3,
            41.125,
        ),
        (&[10., 16., -8., 2., 0., 0.][..], 2, 3, 34.0),
        (&[1.0; 15][..], 3, 5, 1e-12),
    ] {
        let x = MatrixRef::strided(column_major, rows, cols, 1, rows).unwrap();
        let grid = roles::run_procedure(&context, method, None, &FitInputs::new(x)).unwrap();
        assert_eq!(grid.scalar("scale").unwrap(), scale);
        let alphas = grid.double_matrix("alphas").unwrap();
        assert_eq!((alphas.rows, alphas.cols), (1, 50));
        for (index, actual) in alphas.data.into_iter().enumerate() {
            let expected = scale * 10_f64.powf(-6.0 + 12.0 * index as f64 / 49.0);
            assert!((actual / expected - 1.0).abs() <= 1e-13);
        }
    }
    let x = MatrixRef::row_major(&[f64::INFINITY], 1, 1).unwrap();
    assert_eq!(
        roles::run_procedure(&context, method, None, &FitInputs::new(x))
            .err()
            .expect("nonfinite input must be refused")
            .kind,
        ErrorKind::InvalidArgument,
    );
}

/// A catalog preset resolves in the core: reflectance_from_references
/// preset "plantcv" equals the explicit clip="unit_interval".
#[test]
fn preset_reproduces_the_explicit_option() {
    let ctx = Context::new().unwrap();
    let id = "preprocessing.signal_conversion.reflectance_from_references";
    let x = [
        -0.5, 1.0, 2.0, 3.0, 9.0, 0.5, 1.25, 2.0, 2.75, 3.5, 1.2, 2.9, 3.4, 4.5, 1.0,
    ];
    let view = MatrixRef::row_major(&x, 3, 5).unwrap();
    let run = |name: &str, value: &str| {
        let mut params = Params::new(&ctx, id).unwrap();
        params
            .set_double_array("white_reference", &[1.0, 2.0, 3.0, 4.0, 5.0])
            .unwrap()
            .set_double_array("dark_reference", &[0.0, 0.5, 1.0, 1.5, 2.0])
            .unwrap()
            .set_enum(name, value)
            .unwrap();
        let mut est = Estimator::new(&ctx, id, Some(&params)).unwrap();
        est.fit(&ctx, &FitInputs::new(view)).unwrap();
        est.transform(&ctx, view).unwrap()
    };
    let clipped = run("clip", "unit_interval");
    assert!(clipped.data.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(clipped.data.contains(&0.0) && clipped.data.contains(&1.0));
    assert_eq!(run("preset", "plantcv"), clipped);
}

#[test]
fn crop_reports_zero_based_input_positions() {
    let ctx = Context::new().unwrap();
    let x = Dense::new(&fixture()["x_train"]);
    let id = "preprocessing.resampling.crop";
    let params = params_for(&ctx, id, &serde_json::json!({"start": 1, "end": 3}));
    let mut op = Estimator::new(&ctx, id, Some(&params)).unwrap();
    op.fit(&ctx, &FitInputs::new(x.view())).unwrap();
    let result = op.fit_result().unwrap().unwrap();
    let positions = result.double_matrix("axis_positions").unwrap();
    assert_eq!((positions.rows, positions.cols), (1, 2));
    assert_eq!(positions.data, vec![1.0, 2.0]);
}

#[test]
fn explicit_campaign_banks() {
    let ctx = Context::new().unwrap();
    let data = fixture();
    let x = Dense::new(&data["x_train"]);
    let y = Dense::new(&data["y_train"]);
    for id in [
        "aom_pop.aom_chain_screen_refit",
        "aom_pop.aom_staged_chain_campaign",
    ] {
        let mut p = Params::new(&ctx, id).unwrap();
        p.set("chain_offsets", &ParamValue::IntArray(vec![0, 1, 2]))
            .unwrap();
        p.set("op_kinds", &ParamValue::IntArray(vec![0, 7]))
            .unwrap();
        p.set("param_offsets", &ParamValue::IntArray(vec![0, 0, 1]))
            .unwrap();
        p.set("chain_params", &ParamValue::DoubleArray(vec![1.0]))
            .unwrap();
        if id.contains("staged") {
            p.set("stage_offsets", &ParamValue::IntArray(vec![0, 1, 2]))
                .unwrap();
        }
        let mut est = Estimator::new(&ctx, id, Some(&p)).unwrap();
        est.fit(&ctx, &FitInputs::new(x.view()).y(y.view()))
            .unwrap();
        let result = est.fit_result().unwrap().unwrap();
        assert_eq!(result.double_matrix("exact_scores").unwrap().cols, 5);
        assert_eq!(est.predict(&ctx, x.view()).unwrap().rows, x.view().rows());
    }
}

#[test]
fn the_column_scalers_give_their_input_back() {
    let ctx = Context::new().unwrap();
    // The last column is constant: it comes back to its constant.
    let values = [
        1.0, 200.0, 5.0, 2.0, 400.0, 5.0, 4.0, 100.0, 5.0, 3.0, 50.0, 5.0,
    ];
    let x = MatrixRef::row_major(&values, 4, 3).unwrap();
    for id in ["standard_scale", "simple_scale", "normalize", "baseline"] {
        let id = format!("preprocessing.scaling.{id}");
        let capabilities = roles::method_info(&id).unwrap().capabilities;
        assert_ne!(capabilities & roles::CAP_INVERSE_TRANSFORM, 0, "{id}");
        let mut est = Estimator::new(&ctx, &id, None).unwrap();
        est.fit(&ctx, &FitInputs::new(x)).unwrap();
        let imported = Estimator::from_n4me(&ctx, &est.to_n4me(&ctx, false).unwrap()).unwrap();
        for est in [&est, &imported] {
            let scaled = est.transform(&ctx, x).unwrap();
            let scaled = MatrixRef::row_major(&scaled.data, 4, 3).unwrap();
            let back = est.inverse_transform(&ctx, scaled).unwrap();
            for (got, expected) in back.data.iter().zip(&values) {
                assert!((got - expected).abs() <= 1e-12 * expected, "{id}");
            }
        }
    }
    let mut snv = Estimator::new(&ctx, "preprocessing.scatter.snv", None).unwrap();
    snv.fit(&ctx, &FitInputs::new(x)).unwrap();
    assert!(snv.inverse_transform(&ctx, x).is_err());
}

#[test]
fn a_method_tells_its_number_of_columns_before_a_fit() {
    use roles::OutputColumns;
    let ctx = Context::new().unwrap();
    let columns = |id: &str, set: &[(&str, i64)], n: usize| {
        let mut params = roles::Params::new(&ctx, id).unwrap();
        for (name, value) in set {
            params.set_int(name, *value).unwrap();
        }
        params.output_columns(&ctx, n)
    };
    let pls = "models.pls.pls_regression";
    assert_eq!(
        columns("preprocessing.scatter.snv", &[], 80).unwrap(),
        OutputColumns::Exact(80)
    );
    assert_eq!(
        columns(pls, &[("n_components", 5)], 80).unwrap(),
        OutputColumns::Exact(5)
    );
    assert_eq!(
        columns("filters.variance", &[], 80).unwrap(),
        OutputColumns::AtMost(80)
    );
    assert_eq!(
        columns("models.regularized.ridge", &[], 80).unwrap(),
        OutputColumns::Unknown
    );
    let error = columns(pls, &[("n_components", 50)], 20).unwrap_err();
    assert!(error
        .to_string()
        .contains("n_components upper bound is 20; got 50"));
}

/// X'X = 4 I and y = 2a - b: the unit PLS weight is (2, -1) / sqrt(5).
#[test]
fn importance_of_a_pls_model_follows_its_formulas() {
    use n4m::explain::{aggregate_profile, Importance, ProfileAggregation};
    let ctx = Context::new().unwrap();
    let x = [1., 0., 0., 1., -1., 0., 0., -1.].repeat(2);
    let y = [2., -1., -2., 1.].repeat(2);
    let x = MatrixRef::row_major(&x, 8, 2).unwrap();
    let id = "models.pls.pls_regression";
    let mut params = Params::new(&ctx, id).unwrap();
    params.set_int("n_components", 1).unwrap();
    params.set_bool("scale_x", false).unwrap();
    params.set_bool("scale_y", false).unwrap();
    let mut model = Estimator::new(&ctx, id, Some(&params)).unwrap();
    model
        .fit(
            &ctx,
            &FitInputs::new(x).y(MatrixRef::row_major(&y, 8, 1).unwrap()),
        )
        .unwrap();
    let deviation = (4.0_f64 / 7.).sqrt();
    for (kind, expected) in [
        (Importance::Vip, [2. * 0.4_f64.sqrt(), 0.4_f64.sqrt()]),
        (Importance::SelectivityRatio, [4., 0.25]),
        (
            Importance::StandardizedCoefficients,
            [2. * deviation, -deviation],
        ),
    ] {
        let found = model.importance(&ctx, x, kind, 0).unwrap();
        assert_eq!(found.len(), 2);
        for (a, b) in found.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{kind:?}: {found:?}");
        }
    }
    assert!(model
        .importance(&ctx, x, Importance::SelectivityRatio, 1)
        .is_err());
    let grouping: (&[i64], usize) = (&[0, 0, 1], 2);
    let joined = |rule| aggregate_profile(&ctx, &[1., -3., f64::INFINITY], grouping, rule).unwrap();
    assert_eq!(joined(ProfileAggregation::MeanAbs), [2., f64::INFINITY]);
    assert_eq!(joined(ProfileAggregation::Sum), [-2., f64::INFINITY]);
}
