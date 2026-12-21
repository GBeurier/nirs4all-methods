//! Statistics, clustering and assignment procedure roles through the Rust host: each role gives,
//! bit for bit, the outputs of the dedicated function of the same kernel, and refuses unused or
//! missing inputs and kernel-domain violations.

use n4m::diagnostics::{self, PermanovaAdjustment};
use n4m::roles::{self, FitInputs, MethodResult, ParamValue, Params};
use n4m::{Context, ErrorKind, MatrixRef};

fn grid(rows: usize, cols: usize, salt: usize) -> Vec<f64> {
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (a, b) = (r + salt, c + 3 * salt);
            data.push(0.5 + ((a * 7919 + b * 104729 + 13 + a * b * 31) % 1000) as f64 / 1000.0);
        }
    }
    data
}

fn run(
    ctx: &Context,
    id: &str,
    set: &[(&str, ParamValue)],
    inputs: &FitInputs,
) -> Result<MethodResult, n4m::Error> {
    let mut params = Params::new(ctx, id)?;
    for (name, value) in set {
        params.set(name, value)?;
    }
    roles::run_procedure(ctx, id, Some(&params), inputs)
}

fn ints(result: &MethodResult, name: &str) -> Vec<i64> {
    result.int64_vector(name).unwrap_or_else(|_| {
        result
            .int_vector(name)
            .unwrap()
            .into_iter()
            .map(i64::from)
            .collect()
    })
}

#[test]
fn adjustments_follow_the_dedicated_functions() {
    let ctx = Context::new().unwrap();
    let p = [0.01, 0.04, 0.03, 0.2, 0.0, 1.0, 0.5, 0.04];
    let x = MatrixRef::row_major(&p, 8, 1).unwrap();
    let bh = run(&ctx, "diagnostics.bh_adjust", &[], &FitInputs::new(x)).unwrap();
    assert_eq!(
        bh.double_matrix("adjusted").unwrap().data,
        diagnostics::bh_adjust(&ctx, &p).unwrap()
    );
    let holm = run(&ctx, "diagnostics.holm_adjust", &[], &FitInputs::new(x)).unwrap();
    assert_eq!(
        holm.double_matrix("adjusted").unwrap().data,
        diagnostics::holm_adjust(&ctx, &p).unwrap()
    );
    for bad in [1.5, -0.1, f64::NAN, 1e-310] {
        let mut q = p;
        q[2] = bad;
        let view = MatrixRef::row_major(&q, 8, 1).unwrap();
        assert!(
            run(&ctx, "diagnostics.bh_adjust", &[], &FitInputs::new(view)).is_err(),
            "{bad}"
        );
    }
    let unused = run(&ctx, "diagnostics.bh_adjust", &[], &FitInputs::new(x).y(x))
        .err()
        .unwrap();
    assert_eq!(unused.kind, ErrorKind::InvalidArgument);
    assert!(unused.message.contains("not used"), "{unused}");
    let wide = grid(8, 2, 0);
    let view = MatrixRef::row_major(&wide, 8, 2).unwrap();
    assert!(run(&ctx, "diagnostics.holm_adjust", &[], &FitInputs::new(view)).is_err());
}

#[test]
fn regression_scores_preserve_extreme_squared_moments() {
    let ctx = Context::new().unwrap();
    let forecast = [0.0; 2];
    let x = MatrixRef::row_major(&forecast, 2, 1).unwrap();
    for scale in [1e-200, 3.2e-162, 1e200, f64::from_bits(16)] {
        let actual = [0.0, scale];
        let y = MatrixRef::row_major(&actual, 2, 1).unwrap();
        let scores = diagnostics::regression_scores(&ctx, &actual, &forecast).unwrap();
        assert_eq!(scores.r2_significand, -1.0);
        assert_eq!(scores.r2_exponent, 0);
        assert_eq!(scores.mae, scale / 2.0);
        let metrics = run(
            &ctx,
            "diagnostics.regression_metrics",
            &[],
            &FitInputs::new(x).y(y),
        )
        .unwrap();
        assert_eq!(metrics.scalar("r2").unwrap(), -1.0);
    }
}

#[test]
fn descriptive_regression_metrics_preserve_signed_association_and_conventions() {
    let ctx = Context::new().unwrap();
    let method = "diagnostics.regression_metrics";
    let truth = [1.0, 2.0, 2.0, 4.0, 6.0];
    let prediction = [8.0, 5.0, 5.0, 2.0, 1.0];
    let y = MatrixRef::row_major(&truth, 5, 1).unwrap();
    let x = MatrixRef::row_major(&prediction, 5, 1).unwrap();
    let inputs = FitInputs::new(x).y(y);
    let extended_param = [("conventions", ParamValue::Enum("extended".into()))];
    let descriptive_param = [("conventions", ParamValue::Enum("descriptive".into()))];
    let standard = run(&ctx, method, &[], &inputs).unwrap();
    let extended = run(&ctx, method, &extended_param, &inputs).unwrap();
    let result = run(&ctx, method, &descriptive_param, &inputs).unwrap();

    // SSE = 96, target SS = 16, centred residual SS = 88.8, and prediction SS = 30.8.
    let references = [
        ("mse", 96.0 / 5.0),
        ("max_error", 7.0),
        ("median_ae", 3.0),
        ("mape", (7.0 + 1.5 + 1.5 + 0.5 + 5.0 / 6.0) / 5.0),
        ("explained_variance", 1.0 - 88.8 / 16.0),
        ("consistency", 1.0 - (96.0_f64 / 16.0).sqrt()),
        ("nmse", 96.0 / 16.0),
        ("nmae", 4.0 / 5.0),
        ("nrmse_range", (96.0_f64 / 5.0).sqrt() / 5.0),
        ("pearson_r", -21.0 / (16.0_f64 * 30.8).sqrt()),
        ("spearman_r", -1.0),
    ];
    for (name, expected) in references {
        let actual = result.scalar(name).unwrap();
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{name}: {actual} vs {expected}"
        );
        assert!(extended.scalar(name).is_err(), "{name}");
    }
    let extended_entries = extended.entries().unwrap();
    assert_eq!(
        result.entries().unwrap().len(),
        extended_entries.len() + references.len()
    );
    for (earlier, later) in [(&standard, &extended), (&extended, &result)] {
        for entry in earlier.entries().unwrap() {
            assert_eq!(
                earlier.scalar(&entry.name).unwrap().to_bits(),
                later.scalar(&entry.name).unwrap().to_bits(),
                "{}",
                entry.name
            );
        }
    }

    let flat = [0.1; 3];
    let flat = MatrixRef::row_major(&flat, 3, 1).unwrap();
    let constant = run(
        &ctx,
        method,
        &descriptive_param,
        &FitInputs::new(flat).y(flat),
    )
    .unwrap();
    assert_eq!(constant.scalar("explained_variance").unwrap(), 1.0);
    assert_eq!(constant.scalar("consistency").unwrap(), 0.0);
    for name in ["nmse", "nmae", "nrmse_range"] {
        assert_eq!(constant.scalar(name).unwrap(), f64::INFINITY, "{name}");
    }
    for name in ["pearson_r", "spearman_r"] {
        assert!(constant.scalar(name).unwrap().is_nan(), "{name}");
    }

    let wide = [0.0; 10];
    let wide = MatrixRef::row_major(&wide, 5, 2).unwrap();
    let error = run(&ctx, method, &descriptive_param, &FitInputs::new(wide).y(y))
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::ShapeMismatch);
    assert!(error.message.contains("one prediction column"), "{error}");
    let invalid = [("conventions", ParamValue::Enum("unknown".into()))];
    assert!(run(&ctx, method, &invalid, &inputs).is_err());
}

#[test]
fn scores_partitions_and_assignment_follow_the_dedicated_functions() {
    let ctx = Context::new().unwrap();
    let (actual, forecast) = (grid(17, 1, 2), grid(17, 1, 5));
    let x = MatrixRef::row_major(&forecast, 17, 1).unwrap();
    let y = MatrixRef::row_major(&actual, 17, 1).unwrap();
    let scores = run(
        &ctx,
        "diagnostics.regression_scores",
        &[],
        &FitInputs::new(x).y(y),
    )
    .unwrap();
    let dedicated = diagnostics::regression_scores(&ctx, &actual, &forecast).unwrap();
    assert_eq!(scores.scalar("rmse").unwrap(), dedicated.rmse);
    assert_eq!(scores.scalar("mae").unwrap(), dedicated.mae);
    assert_eq!(
        scores.scalar("r2_significand").unwrap(),
        dedicated.r2_significand
    );
    assert_eq!(
        scores.scalar("r2_exponent").unwrap(),
        f64::from(dedicated.r2_exponent)
    );
    assert!(run(
        &ctx,
        "diagnostics.regression_scores",
        &[],
        &FitInputs::new(x)
    )
    .is_err());

    let a = [0i64, 0, 1, 1, 2, 2, -1, 0, 1];
    let b = [0i64, 1, 1, 1, 0, -1, 0, 0, 1];
    let table = grid(9, 1, 0);
    let view = MatrixRef::row_major(&table, 9, 1).unwrap();
    let ari = run(
        &ctx,
        "diagnostics.adjusted_rand_index",
        &[],
        &FitInputs::new(view).labels(&a).groups(&b),
    )
    .unwrap();
    assert_eq!(
        ari.scalar("ari").unwrap(),
        diagnostics::adjusted_rand_index(&ctx, &a, &b).unwrap()
    );
    let missing = run(
        &ctx,
        "diagnostics.adjusted_rand_index",
        &[],
        &FitInputs::new(view).labels(&a),
    )
    .err()
    .unwrap();
    assert!(missing.message.contains("groups"), "{missing}");

    let cost = [
        4.0,
        1.0,
        3.0,
        2.0,
        0.0,
        5.0,
        3.0,
        2.0,
        2.0,
        f64::INFINITY,
        7.0,
        1.0,
    ];
    let cost_view = MatrixRef::row_major(&cost, 4, 3).unwrap();
    let assigned = run(
        &ctx,
        "diagnostics.linear_sum_assignment",
        &[],
        &FitInputs::new(cost_view),
    )
    .unwrap();
    let (rows, cols) = diagnostics::linear_sum_assignment(&ctx, cost_view, false).unwrap();
    assert_eq!(ints(&assigned, "row_ind"), rows);
    assert_eq!(ints(&assigned, "col_ind"), cols);
    let mut bad = cost;
    bad[5] = f64::NAN;
    let bad_view = MatrixRef::row_major(&bad, 4, 3).unwrap();
    assert!(run(
        &ctx,
        "diagnostics.linear_sum_assignment",
        &[],
        &FitInputs::new(bad_view)
    )
    .is_err());
}

#[test]
fn group_tests_follow_the_dedicated_functions() {
    let ctx = Context::new().unwrap();
    let n = 24;
    let mut table = grid(n, 3, 2);
    for (i, value) in table.iter_mut().enumerate() {
        *value += 0.3 * ((i / 3) % 3) as f64;
    }
    let x = MatrixRef::row_major(&table, n, 3).unwrap();
    let term: Vec<i64> = (0..n).map(|i| [-9, 7, 1_000_007][i % 3]).collect();
    let strata: Vec<i64> = (0..n).map(|i| [-5, 40, 41, 1000][i / 6]).collect();
    let dense: Vec<i64> = (0..n).map(|i| (i % 3) as i64).collect();
    let dense_strata: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let settings = |scheme: &str| {
        vec![
            ("scheme", ParamValue::Enum(scheme.to_string())),
            ("n_permutations", ParamValue::Int(99)),
            ("seed", ParamValue::Int(5)),
        ]
    };

    let free = run(
        &ctx,
        "diagnostics.permanova",
        &settings("unrestricted"),
        &FitInputs::new(x).labels(&term),
    )
    .unwrap();
    let dedicated =
        diagnostics::permanova(&ctx, x, &dense, PermanovaAdjustment::Unrestricted, 99, 5).unwrap();
    assert_eq!(free.scalar("pseudo_f").unwrap(), dedicated.pseudo_f);
    assert_eq!(free.scalar("p_value").unwrap(), dedicated.p_value);
    assert_eq!(free.scalar("ss_term").unwrap(), dedicated.ss_term);
    assert_eq!(
        free.scalar("exceedances").unwrap(),
        dedicated.exceedances as f64
    );

    let within = run(
        &ctx,
        "diagnostics.permanova",
        &settings("stratified"),
        &FitInputs::new(x).labels(&term).groups(&strata),
    )
    .unwrap();
    let dedicated = diagnostics::permanova(
        &ctx,
        x,
        &dense,
        PermanovaAdjustment::Strata(&dense_strata),
        99,
        5,
    )
    .unwrap();
    assert_eq!(within.scalar("pseudo_f").unwrap(), dedicated.pseudo_f);
    assert_eq!(within.scalar("p_value").unwrap(), dedicated.p_value);

    let refused = run(
        &ctx,
        "diagnostics.permanova",
        &settings("unrestricted"),
        &FitInputs::new(x).labels(&term).groups(&strata),
    )
    .err()
    .unwrap();
    assert!(refused.message.contains("groups"), "{refused}");
    let refused = run(
        &ctx,
        "diagnostics.permanova",
        &settings("stratified"),
        &FitInputs::new(x).labels(&term),
    )
    .err()
    .unwrap();
    assert!(refused.message.contains("groups"), "{refused}");

    let ids = [30i64, 10, 30, 20, 10, 20, 30, 10, 20, 30, 10, 20];
    let dense_ids: Vec<i64> = ids.iter().map(|id| id / 10 - 1).collect();
    let values = grid(12, 3, 5);
    let view = MatrixRef::row_major(&values, 12, 3).unwrap();
    let means = run(
        &ctx,
        "diagnostics.group_means",
        &[],
        &FitInputs::new(view).groups(&ids),
    )
    .unwrap();
    let (matrix, counts) = diagnostics::group_means(&ctx, view, &dense_ids, 3).unwrap();
    assert_eq!(means.double_matrix("means").unwrap().data, matrix.data);
    assert_eq!(ints(&means, "counts"), counts);
    assert_eq!(ints(&means, "group_ids"), vec![10, 20, 30]);
}

#[test]
fn preflight_procedures() {
    let ctx = Context::new().unwrap();
    let data = grid(6, 3, 0);
    let x = MatrixRef::row_major(&data, 6, 3).unwrap();
    let pca = run(&ctx, "diagnostics.preflight_pca", &[], &FitInputs::new(x)).unwrap();
    assert_eq!(pca.double_matrix("scores").unwrap().data.len(), 12);
    let repeated = run(
        &ctx,
        "diagnostics.preflight_repeatability",
        &[],
        &FitInputs::new(x).groups(&[0, 0, 1, 1, 2, 2]),
    )
    .unwrap();
    assert_eq!(ints(&repeated, "n_complete_groups"), [3; 3]);
}

#[test]
fn classification_metrics_follow_sparse_label_counts() {
    let ctx = Context::new().unwrap();
    let method = "diagnostics.classification_metrics";
    let top = 9_007_199_254_740_991.0;
    let truth = [3.0, 10.0, 3.0, 3.0, top, 3.0, 10.0, 3.0, 10.0, 3.0];
    let mut predicted = [3.0, 10.0, 3.0, 10.0, 10.0, 7.0, 10.0, 3.0, 3.0, 3.0];
    let y = MatrixRef::row_major(&truth, 10, 1).unwrap();
    let x = MatrixRef::row_major(&predicted, 10, 1).unwrap();
    let metrics = run(&ctx, method, &[], &FitInputs::new(x).y(y)).unwrap();

    // Sorted union: 3, 7, 10, top. The two zero recalls enter macro recall;
    // only top enters balanced accuracy, because label 7 is absent from truth.
    for (name, expected) in [
        ("accuracy", 0.6),
        ("balanced_accuracy", 4.0 / 9.0),
        ("recall_macro", 1.0 / 3.0),
        ("cohen_kappa", 18.0 / 58.0),
        ("matthews_corrcoef", 18.0 / (58.0 * 54.0_f64).sqrt()),
    ] {
        let actual = metrics.scalar(name).unwrap();
        assert!((actual - expected).abs() < 1e-14, "{name}: {actual}");
    }
    assert!(metrics.scalar("specificity_binary").unwrap().is_nan());

    predicted[0] = 3.25;
    let invalid = MatrixRef::row_major(&predicted, 10, 1).unwrap();
    let error = run(&ctx, method, &[], &FitInputs::new(invalid).y(y))
        .err()
        .unwrap();
    assert_eq!(error.kind, ErrorKind::InvalidArgument);
    assert!(error.message.contains("class codes"), "{error}");
}

#[test]
fn classification_score_modes_keep_ties_and_transport_nan_auc() {
    let ctx = Context::new().unwrap();
    let method = "diagnostics.classification_metrics";
    let truth = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let probability = [0.0, 0.5, 0.5, 1.0, 0.75, 0.0];
    let raw = probability.map(|p| 8.0 * p - 3.0);
    let y = MatrixRef::row_major(&truth, 6, 1).unwrap();
    let scores = MatrixRef::row_major(&raw, 6, 1).unwrap();
    let x = MatrixRef::row_major(&probability, 6, 1).unwrap();
    let raw_mode = [("prediction_kind", ParamValue::Enum("binary_scores".into()))];
    let probability_mode = [("prediction_kind", ParamValue::Enum("probabilities".into()))];
    let raw_result = run(&ctx, method, &raw_mode, &FitInputs::new(scores).y(y)).unwrap();
    let probability_result = run(&ctx, method, &probability_mode, &FitInputs::new(x).y(y)).unwrap();
    // Five winning pairs after the two ties have each contributed half a win.
    assert!((raw_result.scalar("roc_auc").unwrap() - 5.0 / 9.0).abs() < 1e-14);
    assert!((probability_result.scalar("roc_auc").unwrap() - 5.0 / 9.0).abs() < 1e-14);
    assert!(raw_result.scalar("log_loss").is_err());
    let expected_loss =
        -(2.0 * 0.5_f64.ln() + 0.25_f64.ln() + f64::EPSILON.ln() + 2.0 * (-f64::EPSILON).ln_1p())
            / 6.0;
    assert!((probability_result.scalar("log_loss").unwrap() - expected_loss).abs() < 1e-14);

    let one_class = [0.0; 6];
    let y = MatrixRef::row_major(&one_class, 6, 1).unwrap();
    let undefined = run(&ctx, method, &probability_mode, &FitInputs::new(x).y(y)).unwrap();
    assert!(undefined.scalar("roc_auc").unwrap().is_nan());
    assert!(undefined.scalar("log_loss").unwrap().is_finite());
}
