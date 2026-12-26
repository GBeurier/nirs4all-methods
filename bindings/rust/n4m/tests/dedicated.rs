#[path = "dedicated/fanova.rs"]
mod fanova_witness;
#[path = "dedicated/hdbscan.rs"]
mod hdbscan;
#[path = "dedicated/mixed_effects.rs"]
mod mixed_effects_witness;
#[path = "dedicated/model_shap.rs"]
mod model_shap_witness;
#[path = "dedicated/preflight.rs"]
mod preflight_witness;
#[path = "dedicated/transfer_choice.rs"]
mod transfer_choice;
#[path = "dedicated/tree_shap.rs"]
mod tree_shap_witness;
#[path = "dedicated/variance_components.rs"]
mod variance_components;

use n4m::decomposition::{SpectralEncoder, SpectralEncodingKind, SpectralEncodingOptions};
use n4m::ranking::{paired_relative_gain, rank, RankingMethod, RankingOptions};
use n4m::MatrixRef;

fn print_runtime() {
    // When both flags are set the crate selects its dynamic implementation.
    let route = if cfg!(feature = "dynamic") {
        "rust_dynamic"
    } else {
        "rust_linked"
    };
    println!("N4M_DEDICATED_RUNTIME {route}");
}

#[test]
fn spectral_encoding() {
    print_runtime();
    // Noncontiguous views of a rank-one training design and distinct query rows.
    let train = [
        1., 2., 4., 0., 2., 4., 8., 0., 3., 6., 12., 0., 4., 8., 16., 0.,
    ];
    let query = [2.5, 5., 10., 0., 5., 10., 20., 0.];
    let x = MatrixRef::strided(&train, 4, 3, 4, 1).unwrap();
    let test = MatrixRef::strided(&query, 2, 3, 4, 1).unwrap();
    let mut lvse = SpectralEncoder::new(SpectralEncodingOptions {
        rank: 1,
        width: 3,
        standardize: false,
        ..SpectralEncodingOptions::new(SpectralEncodingKind::Lvse)
    })
    .unwrap();
    assert!(lvse.transform(test).is_err());
    lvse.fit(x).unwrap();
    assert_eq!(lvse.output_cols().unwrap(), 1);
    let z = lvse.transform(test).unwrap();
    let (a, b) = lvse.export_affine().unwrap();
    assert_eq!((a.rows, a.cols), (1, 3));
    assert!(z.data[0].abs() < 1e-12);
    assert!((z.data[1].abs() - 2.5 * 21_f64.sqrt()).abs() < 1e-12);
    for (row, value) in query.chunks_exact(4).zip(&z.data) {
        let affine = b[0] + row.iter().zip(&a.data).map(|(x, w)| x * w).sum::<f64>();
        assert!((affine - value).abs() < 1e-12);
    }
    let invalid = MatrixRef::row_major(&[f64::NAN; 12], 4, 3).unwrap();
    assert!(lvse.fit(invalid).is_err());
    assert_eq!(lvse.transform(test).unwrap(), z);

    let mut gcu = SpectralEncoder::new(SpectralEncodingOptions {
        rank: 1,
        ..SpectralEncodingOptions::new(SpectralEncodingKind::Gcu)
    })
    .unwrap();
    gcu.fit(x).unwrap();
    let z = gcu.transform(test).unwrap();
    let first = MatrixRef::row_major(&query[..3], 1, 3).unwrap();
    assert_eq!((z.rows, z.cols), (2, 1));
    assert!(z.data.iter().all(|&v| v.is_finite() && v > 0.0));
    assert!((z.data[1] / z.data[0] - 4.0 / 1.5).abs() < 1e-10);
    assert_eq!(gcu.transform(first).unwrap().data, z.data[..1]);
    assert!(gcu.export_affine().is_err());
}

#[test]
fn relative_gain() {
    print_runtime();
    let a = [2., 2., f64::NAN];
    let b = [1., 1., f64::NAN];
    let present = [1, 1, 0];
    let variances = [1e-16, 1., f64::NAN];
    let gain = paired_relative_gain(&a, &b, &present, Some(&variances)).unwrap();
    assert_eq!(gain.n, 2);
    assert_eq!(gain.mean_gain, Some(0.5));
    assert_eq!(gain.sample_sd, Some(0.));
    assert_eq!(gain.pooled_gain, Some(0.5));
    assert!((gain.standard_error.unwrap() / 1e-8 - 1.0).abs() < 1e-14);
    assert_eq!(
        (gain.tau_squared, gain.q, gain.i_squared),
        (Some(0.), Some(0.), Some(0.))
    );
    assert_eq!(
        paired_relative_gain(&a, &b, &present, None)
            .unwrap()
            .pooled_gain,
        None
    );
    assert!(paired_relative_gain(&a, &b, &[1, 1, 1], None).is_err());
    assert!(paired_relative_gain(&a, &b, &[1, 2, 0], None).is_err());
    assert!(paired_relative_gain(&a, &b, &present[..2], None).is_err());
}

#[test]
fn ranking() {
    print_runtime();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/ranking_reference_v1.json"
    ))
    .unwrap();
    let mut max_delta = 0.0_f64;
    let mut compare = |actual: f64, expected: f64| {
        let delta = (actual - expected).abs();
        max_delta = max_delta.max(delta);
        assert!(
            delta <= 2e-8 + 2e-9 * expected.abs(),
            "{actual} differs from {expected}"
        );
    };
    for case in fixture["cases"].as_array().unwrap() {
        let rows: Vec<Vec<f64>> = serde_json::from_value(case["scores"].clone()).unwrap();
        let mask: Vec<Vec<u8>> = serde_json::from_value(case["present"].clone()).unwrap();
        let cols = rows[0].len();
        let data = rows
            .iter()
            .flat_map(|row| row.iter().copied().chain([f64::NAN]))
            .collect::<Vec<_>>();
        let scores = MatrixRef::strided(&data, rows.len(), cols, cols + 1, 1).unwrap();
        let mask = mask.concat();
        for (reference, method) in [
            ("trueskill", RankingMethod::TrueSkill1v1),
            ("openskill", RankingMethod::WengLinBradleyTerry),
            ("bradley_terry", RankingMethod::BradleyTerry),
        ] {
            let options = RankingOptions::new(method).unwrap();
            let result = rank(scores, &mask, &options).unwrap();
            assert!(result.converged, "{} {reference}", case["name"]);
            let expected = case[reference].as_array().unwrap();
            assert_eq!(expected.len(), result.candidates.len());
            for (candidate, expected) in result.candidates.iter().zip(expected) {
                if let Some(expected) = expected.as_array() {
                    compare(candidate.score.unwrap(), expected[0].as_f64().unwrap());
                    compare(
                        candidate.posterior_sd.unwrap(),
                        expected[1].as_f64().unwrap(),
                    );
                } else {
                    compare(candidate.score.unwrap(), expected.as_f64().unwrap());
                    assert!(candidate.posterior_sd.is_none());
                }
            }
        }
    }

    let case = &fixture["friedman"];
    let rows: Vec<Vec<f64>> = serde_json::from_value(case["scores"].clone()).unwrap();
    let data = rows.concat();
    let scores = MatrixRef::row_major(&data, rows.len(), rows[0].len()).unwrap();
    let options = RankingOptions::new(RankingMethod::AverageRank).unwrap();
    let ranked = rank(scores, &vec![1; data.len()], &options).unwrap();
    compare(
        ranked.friedman_statistic.unwrap(),
        case["statistic"].as_f64().unwrap(),
    );
    compare(
        ranked.friedman_p_value.unwrap(),
        case["p_value"].as_f64().unwrap(),
    );
    assert_eq!(ranked.complete_blocks, rows.len());
    assert!(rank(scores, &[1, 1], &options).is_err());
    let partial = MatrixRef::row_major(&[1., 2., f64::NAN], 1, 3).unwrap();
    let result = rank(partial, &[1, 1, 0], &options).unwrap();
    assert_eq!(result.complete_blocks, 0);
    assert_eq!(result.candidates[2].observations, 0);
    assert!(result
        .candidates
        .iter()
        .all(|candidate| candidate.global_rank.is_none()));
    assert!(rank(partial, &[1, 1, 2], &options).is_err());
    println!("N4M_RANKING_REFERENCE_MAX_ABS {max_delta}");
}

fn diagnostic_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../parity/fixtures/diagnostic_statistics_v1.json"
    ))
    .unwrap()
}

fn run_adjustment(
    method: &str,
    key: &str,
    adjust: impl Fn(&n4m::Context, &[f64]) -> Result<Vec<f64>, n4m::Error>,
) {
    print_runtime();
    let fixture = diagnostic_fixture();
    let p_values = fixture["p_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_f64().unwrap())
        .collect::<Vec<_>>();
    let expected = fixture[key].as_array().unwrap();
    let ctx = n4m::Context::new().unwrap();
    let adjusted = adjust(&ctx, &p_values).unwrap();
    assert_eq!(adjusted.len(), expected.len());
    let max_error = adjusted
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            let error = (actual - expected.as_f64().unwrap()).abs();
            assert!(error < 1e-15);
            error
        })
        .fold(0.0, f64::max);
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.{method} {max_error:.17e}");
    assert!(adjust(&ctx, &[0.1, 1.1]).is_err());
    assert!(adjust(&ctx, &[]).is_err());
}

#[test]
fn bh_adjust() {
    run_adjustment("bh_adjust", "bh_adjusted", n4m::diagnostics::bh_adjust);
}

#[test]
fn holm_adjust() {
    run_adjustment(
        "holm_adjust",
        "holm_adjusted",
        n4m::diagnostics::holm_adjust,
    );
}

#[test]
fn adjusted_rand_index() {
    print_runtime();
    use n4m::diagnostics::adjusted_rand_index;
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let mut max_error: f64 = 0.0;
    for case in fixture["partitions"].as_array().unwrap() {
        let labels = |key: &str| {
            case[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|label| label.as_i64().unwrap())
                .collect::<Vec<_>>()
        };
        let actual = adjusted_rand_index(&ctx, &labels("a"), &labels("b")).unwrap();
        let expected = case["adjusted_rand"].as_f64().unwrap();
        assert_eq!(actual, expected);
        max_error = max_error.max((actual - expected).abs());
    }
    assert_eq!(
        adjusted_rand_index(
            &ctx,
            &[i64::MIN, i64::MIN, 9, 9],
            &[-1, i64::MAX, -1, i64::MAX]
        )
        .unwrap(),
        -0.5,
    );
    assert!(adjusted_rand_index(&ctx, &[1], &[1]).unwrap().is_nan());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index {max_error:.17e}");
    assert!(adjusted_rand_index(&ctx, &[1, 2], &[1]).is_err());
}

#[test]
fn cluster_jaccard_matrix() {
    print_runtime();
    use n4m::diagnostics::cluster_jaccard_matrix;
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let case = &fixture["cluster_overlap"];
    let labels = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap())
            .collect::<Vec<_>>()
    };
    let a = labels("labels_a");
    let b = labels("labels_b");
    let sizes_a = labels("sizes_a");
    let sizes_b = labels("sizes_b");
    let actual = cluster_jaccard_matrix(&ctx, &a, &b, sizes_a.len(), sizes_b.len()).unwrap();
    assert_eq!(
        (actual.jaccard.rows, actual.jaccard.cols),
        (sizes_a.len(), sizes_b.len())
    );
    assert_eq!(actual.sizes_a, sizes_a);
    assert_eq!(actual.sizes_b, sizes_b);
    let flatten = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        actual.intersections,
        flatten("intersections")
            .iter()
            .map(|value| value.as_i64().unwrap())
            .collect::<Vec<_>>()
    );
    let mut max_error: f64 = 0.0;
    for ((value, expected), defined) in actual
        .jaccard
        .data
        .iter()
        .zip(flatten("jaccard"))
        .zip(flatten("defined"))
    {
        if defined.as_bool().unwrap() {
            assert_eq!(*value, expected.as_f64().unwrap());
            max_error = max_error.max((value - expected.as_f64().unwrap()).abs());
        } else {
            assert!(value.is_nan());
        }
    }
    assert!(cluster_jaccard_matrix(&ctx, &[3], &[0], 3, 4).is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.cluster_jaccard_matrix {max_error:.17e}");
}

#[test]
fn linear_sum_assignment() {
    print_runtime();
    use n4m::diagnostics::linear_sum_assignment;
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let case = &fixture["assignment"];
    let row_major: Vec<f64> = case["cost"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .map(|x| x.as_f64().unwrap())
        .collect();
    let by_column = [
        row_major[0],
        row_major[3],
        row_major[1],
        row_major[4],
        row_major[2],
        row_major[5],
    ];
    let cost = MatrixRef::strided(&by_column, 2, 3, 1, 2).unwrap();
    let indices = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap())
            .collect::<Vec<_>>()
    };
    let mut max_error = 0;
    for (maximize, key) in [(false, "min_columns"), (true, "max_columns")] {
        let (rows, cols) = linear_sum_assignment(&ctx, cost, maximize).unwrap();
        let expected_rows = indices("rows");
        let expected_cols = indices(key);
        assert_eq!(rows, expected_rows);
        assert_eq!(cols, expected_cols);
        for (actual, expected) in rows
            .iter()
            .chain(&cols)
            .zip(expected_rows.iter().chain(&expected_cols))
        {
            max_error = max_error.max((actual - expected).abs());
        }
    }
    let impossible = MatrixRef::row_major(&[f64::INFINITY, f64::INFINITY, 0.0, 1.0], 2, 2).unwrap();
    assert!(linear_sum_assignment(&ctx, impossible, false).is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.linear_sum_assignment {max_error}");
}

#[test]
fn group_means() {
    print_runtime();
    use n4m::diagnostics::group_means;
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let case = &fixture["group_means"];
    let flatten = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap())
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let counts = case["counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_i64().unwrap())
        .collect::<Vec<_>>();
    let groups = case["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_i64().unwrap())
        .collect::<Vec<_>>();
    let padded = flatten("x")
        .chunks_exact(3)
        .flat_map(|row| [row[0], row[1], row[2], f64::NAN])
        .collect::<Vec<_>>();
    let x = MatrixRef::strided(&padded, groups.len(), 3, 4, 1).unwrap();
    let (means, actual_counts) = group_means(&ctx, x, &groups, counts.len()).unwrap();
    assert_eq!((means.rows, means.cols), (counts.len(), 3));
    assert_eq!(actual_counts, counts);
    let error = means
        .data
        .iter()
        .zip(flatten("means"))
        .map(|(a, b)| {
            assert_eq!(*a, b);
            (a - b).abs()
        })
        .fold(0.0, f64::max);
    assert!(group_means(&ctx, x, &groups, counts.len() + 1).is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.group_means {error:.17e}");
}

#[test]
fn regression_scores() {
    print_runtime();
    use n4m::diagnostics::regression_scores;
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let case = &fixture["regression_scores"];
    let list = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let scores = regression_scores(&ctx, &list("actual"), &list("forecast")).unwrap();
    let values = [
        scores.rmse,
        scores.mae,
        scores.r2_significand,
        f64::from(scores.r2_exponent),
    ];
    let error = values
        .into_iter()
        .zip(list("expected"))
        .map(|(a, b)| {
            assert!((a - b).abs() <= 1e-14);
            (a - b).abs()
        })
        .fold(0.0, f64::max);
    let small = 2.0_f64.powi(case["scaled_y_exponent"].as_i64().unwrap() as i32);
    let large = 2.0_f64.powi(case["scaled_forecast_exponent"].as_i64().unwrap() as i32);
    let scaled = regression_scores(&ctx, &[0.0, small], &[large, large]).unwrap();
    assert_eq!(
        [scaled.r2_significand, f64::from(scaled.r2_exponent)],
        list("scaled_r2").as_slice()
    );
    let imperfect = regression_scores(&ctx, &[1.0, 1.0], &[2.0, 2.0]).unwrap();
    assert_eq!((imperfect.r2_significand, imperfect.r2_exponent), (0.0, 0));
    let perfect = regression_scores(&ctx, &[1.0, 1.0], &[1.0, 1.0]).unwrap();
    assert_eq!((perfect.r2_significand, perfect.r2_exponent), (1.0, 0));
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.regression_scores {error:.17e}");
}

#[test]
fn correlation_test() {
    print_runtime();
    use n4m::diagnostics::{correlation_test, CorrelationMethod};
    let ctx = n4m::Context::new().unwrap();
    let fixture = diagnostic_fixture();
    let profile = &fixture["correlation_test"];
    let vector = |key: &str| {
        profile[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let x = vector("x");
    let y = vector("y");
    let draws = profile["draws"].as_i64().unwrap() as i32;
    let mut max_error: f64 = 0.0;
    for case in profile["cases"].as_array().unwrap() {
        let method = match case["method"].as_str().unwrap() {
            "pearson" => CorrelationMethod::Pearson,
            "spearman" => CorrelationMethod::Spearman,
            other => panic!("unknown method {other}"),
        };
        let seed = case["seed"].as_str().unwrap().parse::<u64>().unwrap();
        let actual = correlation_test(&ctx, &x, &y, method, draws, seed).unwrap();
        let exceedances = case["exceedances"].as_i64().unwrap();
        assert_eq!(actual.exceedances, exceedances);
        assert_eq!(actual.permutations_executed, i64::from(draws));
        assert_eq!(actual.distinct_x, profile["distinct_x"].as_i64().unwrap());
        assert_eq!(actual.distinct_y, profile["distinct_y"].as_i64().unwrap());
        for (observed, expected) in [
            (actual.coefficient, case["coefficient"].as_f64().unwrap()),
            (
                actual.log10_permutation_bound,
                profile["log10_distinct_permutations"].as_f64().unwrap(),
            ),
            (
                actual.p_value,
                (exceedances + 1) as f64 / (draws + 1) as f64,
            ),
        ] {
            let error = (observed - expected).abs();
            assert!(error <= 1e-14);
            max_error = max_error.max(error);
        }
    }
    let constant = correlation_test(
        &ctx,
        &[1.0; 6],
        &y,
        CorrelationMethod::Spearman,
        draws,
        u64::MAX,
    )
    .unwrap();
    assert!(constant.coefficient.is_nan() && constant.p_value.is_nan());
    assert_eq!(constant.permutations_executed, 0);
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.correlation_test {max_error:.17e}");
}

#[test]
fn composite_filter() {
    print_runtime();
    use n4m::filters::{CompositeFilter, Exclude, FilterSpec, LeverageOptions, QualityOptions};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../parity/fixtures/composite_filter_v1.json"
    ))
    .unwrap();
    let matrix = |key: &str| {
        fixture[key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap())
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let train = matrix("train");
    let probe = matrix("probe");
    let train_view = MatrixRef::row_major(&train, train.len() / 3, 3).unwrap();
    let probe_view = MatrixRef::row_major(&probe, probe.len() / 3, 3).unwrap();
    let filters = [
        FilterSpec::Leverage(LeverageOptions {
            absolute_threshold: fixture["absolute_threshold"].as_f64(),
            ..Default::default()
        }),
        FilterSpec::Quality(QualityOptions {
            max_zero_ratio: fixture["max_zero_ratio"].as_f64().unwrap(),
            ..Default::default()
        }),
    ];
    let mut max_error: f64 = 0.0;
    for (mode, members, expectation) in [
        (Exclude::Any, &filters[..], "any_keep"),
        (Exclude::All, &filters[..], "all_keep"),
        (Exclude::Any, &filters[..1], "leverage_keep"),
        (Exclude::Any, &filters[1..], "quality_keep"),
    ] {
        let expected = fixture[expectation]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_bool().unwrap())
            .collect::<Vec<_>>();
        let composite = CompositeFilter::fit(mode, members, train_view).unwrap();
        let (actual, stats) = composite.apply(probe_view).unwrap();
        assert_eq!(actual, expected);
        let kept = expected.iter().filter(|&&keep| keep).count() as i64;
        let samples = expected.len() as i64;
        assert_eq!(
            (stats.n_samples, stats.n_kept, stats.n_excluded),
            (samples, kept, samples - kept)
        );
        let error = (stats.exclusion_rate - (samples - kept) as f64 / samples as f64).abs();
        assert!(error <= 1e-14);
        max_error = max_error.max(error);
    }
    let empty = CompositeFilter::fit(Exclude::All, &[], train_view).unwrap();
    assert_eq!(empty.apply(probe_view).unwrap().0, [true; 4]);
    println!("N4M_DIAGNOSTIC_DELTA filters.composite {max_error:.17e}");
}

#[test]
fn factor_association_exact() {
    use n4m::diagnostics::factor_association_exact;

    print_runtime();
    let fixture = diagnostic_fixture();
    let factor = &fixture["factor_association_exact"];
    let groups: Vec<i64> = factor["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|code| code.as_i64().unwrap())
        .collect();
    let ctx = n4m::Context::new().unwrap();
    let mut max_error: f64 = 0.0;
    for case in factor["cases"].as_array().unwrap() {
        let target: Vec<f64> = case["target"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        let categorical = case["categorical"].as_bool().unwrap();
        let actual = factor_association_exact(&ctx, &groups, &target, categorical, 6).unwrap();
        let values = [
            actual.arrangements as f64,
            actual.p_value,
            actual.minimum_p_value,
            actual.maximum_statistic,
        ];
        for (value, expected) in values.iter().zip(case["expected"].as_array().unwrap()) {
            let error = (value - expected.as_f64().unwrap()).abs();
            assert!(error <= 1e-14);
            max_error = max_error.max(error);
        }
        let error = factor_association_exact(&ctx, &groups, &target, categorical, 5).unwrap_err();
        assert_eq!(error.kind, n4m::ErrorKind::Unsupported);
    }
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.factor_association_exact {max_error:.17e}");
}

#[test]
fn normalize_loss() {
    use n4m::diagnostics::normalize_loss;

    print_runtime();
    let fixture = diagnostic_fixture();
    let case = &fixture["normalize_loss"];
    let vector = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let actual = normalize_loss(&vector("losses"), &vector("baselines")).unwrap();
    let expected = vector("expected");
    assert_eq!(actual, expected);
    let max_error = actual
        .iter()
        .zip(expected)
        .map(|(value, expected)| (value - expected).abs())
        .fold(0.0, f64::max);
    assert!(normalize_loss(&[1.0], &[0.0]).is_err());
    assert!(normalize_loss(&[1e308], &[1e-308]).is_err());
    println!("N4M_DIAGNOSTIC_DELTA model_selection.normalize_loss {max_error:.17e}");
}

#[test]
fn energy_distance() {
    use n4m::diagnostics::energy_distance;

    print_runtime();
    let fixture = diagnostic_fixture();
    let case = &fixture["energy_distance"];
    let matrix_values = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter())
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let x = matrix_values("x");
    let groups: Vec<i64> = case["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_i64().unwrap())
        .collect();
    let ctx = n4m::Context::new().unwrap();
    let result = energy_distance(
        &ctx,
        MatrixRef::row_major(&x, groups.len(), 2).unwrap(),
        &groups,
        2,
        case["draws"].as_i64().unwrap().try_into().unwrap(),
        case["seed"].as_str().unwrap().parse().unwrap(),
    )
    .unwrap();
    assert!(result.energy_bounds.data.iter().all(|value| *value >= 0.0));
    assert!(result.statistic_bound >= 0.0);
    assert_eq!(
        result.conservative_p_value,
        case["p_value"].as_f64().unwrap()
    );
    for (count, expect) in [
        result.exceedances,
        result.permutations_executed,
        result.undecidable,
    ]
    .into_iter()
    .zip(case["counts"].as_array().unwrap())
    {
        assert_eq!(count, expect.as_i64().unwrap());
    }
    let mut max_error: f64 = 0.0;
    for (values, key) in [
        (result.energy.data, "energy"),
        (result.mean_distances.data, "mean_distances"),
    ] {
        for (value, expected) in values.iter().zip(matrix_values(key)) {
            let error = (value - expected).abs();
            assert!(error <= 1e-14);
            max_error = max_error.max(error);
        }
    }
    for (value, key) in [
        (result.statistic, "statistic"),
        (result.log10_permutation_bound, "log10_permutation_bound"),
        (result.p_value, "p_value"),
    ] {
        let error = (value - case[key].as_f64().unwrap()).abs();
        assert!(error <= 1e-14);
        max_error = max_error.max(error);
    }
    let wide = [1.0, 2_f64.powi(33)];
    let outside = MatrixRef::row_major(&wide, 2, 1).unwrap();
    let error = energy_distance(&ctx, outside, &[0, 1], 2, 0, 0).unwrap_err();
    assert_eq!(error.kind, n4m::ErrorKind::Unsupported);
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.energy_distance {max_error:.17e}");
}

#[test]
fn linear_shap() {
    use n4m::explain::linear_shap;

    fn numbers(node: &serde_json::Value, out: &mut Vec<f64>) {
        if let Some(items) = node.as_array() {
            for item in items {
                numbers(item, out);
            }
        } else {
            out.push(node.as_f64().unwrap());
        }
    }

    print_runtime();
    let fixture = diagnostic_fixture();
    let case = &fixture["linear_shap"];
    let vector = |key: &str| {
        let mut out = Vec::new();
        numbers(&case[key], &mut out);
        out
    };
    let x = vector("x");
    let coefficients = vector("coefficients");
    let x = MatrixRef::row_major(&x, 2, 3).unwrap();
    let coef = MatrixRef::row_major(&coefficients, 3, 2).unwrap();
    let reference = vector("reference");
    let intercept = vector("intercept");
    let groups = case["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|code| code.as_i64().unwrap())
        .collect::<Vec<_>>();
    let ctx = n4m::Context::new().unwrap();
    let actual = linear_shap(
        &ctx,
        x,
        coef,
        &reference,
        Some(&intercept),
        Some((&groups, 2)),
    )
    .unwrap();
    assert_eq!(actual.n_groups, 2);
    assert_eq!((actual.expected.rows, actual.expected.cols), (2, 2));
    assert_eq!((actual.predictions.rows, actual.predictions.cols), (2, 2));
    let mut max_error: f64 = 0.0;
    for (values, key) in [
        (actual.attributions, "attributions"),
        (actual.expected.data, "expected"),
        (actual.predictions.data, "predictions"),
    ] {
        let expected = vector(key);
        assert_eq!(values, expected);
        for (value, wanted) in values.iter().zip(expected) {
            max_error = max_error.max((value - wanted).abs());
        }
    }
    assert!(linear_shap(&ctx, x, coef, &reference, None, Some((&[0, 0, 2], 3))).is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.explain.linear_shap {max_error:.17e}");
}

#[test]
fn pca_monitor() {
    use n4m::diagnostics::pca_monitor;

    print_runtime();
    let fixture = diagnostic_fixture();
    let pca = &fixture["pca_monitor"];
    let vector = |key: &str| {
        pca[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let column = |key: &str| {
        pca[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row[0].as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let reference = column("reference");
    let monitored = column("monitored");
    let reference = MatrixRef::row_major(&reference, reference.len(), 1).unwrap();
    let monitored = MatrixRef::row_major(&monitored, monitored.len(), 1).unwrap();
    let ctx = n4m::Context::new().unwrap();
    let k = pca["max_components"].as_i64().unwrap().try_into().unwrap();
    let folds = pca["folds"].as_i64().unwrap().try_into().unwrap();
    let alpha = pca["alpha"].as_f64().unwrap();
    let result = pca_monitor(&ctx, reference, monitored, k, folds, alpha).unwrap();
    assert_eq!(
        i64::from(result.effective_components),
        pca["effective_components"].as_i64().unwrap()
    );
    for (values, key) in [
        (result.above_counts, "above_counts"),
        (result.undetermined_counts, "undetermined_counts"),
    ] {
        for (value, wanted) in values.iter().zip(pca[key].as_array().unwrap()) {
            assert_eq!(*value, wanted.as_i64().unwrap());
        }
    }
    let summary = vec![
        result.t2_limit,
        result.q_limit,
        result.reference_variance,
        result.monitored_variance,
        result.centroid_distance,
        result.centroid_in_subspace,
        result.centroid_residual,
        result.centroid_t2,
        result.retained_fraction,
        result.tolerance,
        result.condition_number,
        result.q_tolerance_scale,
        result.eigenvalue_resolution,
    ];
    let mut max_error: f64 = 0.0;
    for (values, key) in [
        (result.eigenvalues, "eigenvalues"),
        (result.reference_t2, "reference_t2"),
        (result.reference_q, "reference_q"),
        (result.monitored_t2, "monitored_t2"),
        (result.monitored_q, "monitored_q"),
        (summary, "summary"),
    ] {
        let expected = vector(key);
        assert_eq!(values.len(), expected.len());
        for (value, expected) in values.iter().zip(expected) {
            let error = (value - expected).abs();
            assert!(error <= 1e-14);
            max_error = max_error.max(error);
        }
    }
    assert!(pca_monitor(&ctx, reference, monitored, 1, 1, alpha).is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.pca_monitor {max_error:.17e}");
}

#[test]
fn permdisp() {
    use n4m::diagnostics::permdisp;

    print_runtime();
    let fixture = diagnostic_fixture();
    let case = &fixture["permdisp"];
    let vector = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let x = case["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row[0].as_f64().unwrap())
        .collect::<Vec<_>>();
    let groups = case["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|code| code.as_i64().unwrap())
        .collect::<Vec<_>>();
    let ctx = n4m::Context::new().unwrap();
    let draws = case["draws"].as_i64().unwrap().try_into().unwrap();
    let seed = case["seed"].as_str().unwrap().parse().unwrap();
    let result = permdisp(
        &ctx,
        MatrixRef::row_major(&x, x.len(), 1).unwrap(),
        &groups,
        draws,
        seed,
    )
    .unwrap();
    assert_eq!(result.df_between, case["df"][0].as_i64().unwrap());
    assert_eq!(result.df_within, case["df"][1].as_i64().unwrap());
    assert_eq!(result.exceedances, case["exceedances"].as_i64().unwrap());
    assert_eq!(result.permutations_executed, i64::from(draws));
    assert_eq!(result.distance_exponent, 0);
    assert_eq!(result.numerically_unresolved, Some(false));
    assert!(result.resolution_ratio >= 0.0);
    let mut actual = result.distances;
    actual.extend(result.group_mean_distances);
    actual.extend([result.f, result.log10_permutation_bound, result.p_value]);
    let mut expected = vector("distances");
    expected.extend(vector("means"));
    expected
        .extend(["f", "log10_permutation_bound", "p_value"].map(|key| case[key].as_f64().unwrap()));
    assert_eq!(actual.len(), expected.len());
    let mut max_error: f64 = 0.0;
    for (value, wanted) in actual.iter().zip(expected) {
        let error = (value - wanted).abs();
        assert!(error <= 1e-14);
        max_error = max_error.max(error);
    }
    let spread = [1.0, 2_f64.powi(33)];
    let outside = MatrixRef::row_major(&spread, 2, 1).unwrap();
    let error = permdisp(&ctx, outside, &[0, 1], 0, 0).unwrap_err();
    assert_eq!(error.kind, n4m::ErrorKind::Unsupported);
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.permdisp {max_error:.17e}");
}

#[test]
fn permanova() {
    use n4m::diagnostics::{permanova, PermanovaAdjustment};

    print_runtime();
    let fixture = diagnostic_fixture();
    let case = &fixture["permanova"];
    let labels = |key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap())
            .collect::<Vec<_>>()
    };
    let x = case["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row[0].as_f64().unwrap())
        .collect::<Vec<_>>();
    let groups = labels("groups");
    let strata = labels("strata");
    let conditions = case["conditions"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|code| code.as_i64().unwrap())
        .collect::<Vec<_>>();
    let x = MatrixRef::row_major(&x, x.len(), 1).unwrap();
    let ctx = n4m::Context::new().unwrap();
    let draws = case["draws"].as_i64().unwrap().try_into().unwrap();
    let seed = case["seed"].as_str().unwrap().parse().unwrap();
    let cases = [
        (
            "stratified",
            PermanovaAdjustment::Strata(&strata),
            (Some(2), Some(2), None),
        ),
        (
            "freedman_lane",
            PermanovaAdjustment::Conditions {
                codes: &conditions,
                factors: 2,
            },
            (None, None, Some(2)),
        ),
    ];
    let mut max_error: f64 = 0.0;
    for (name, adjustment, design) in cases {
        let result = permanova(&ctx, x, &groups, adjustment, draws, seed).unwrap();
        let wanted = &case[name];
        assert_eq!(
            (result.n_strata, result.n_term_levels, result.reduced_rank),
            design
        );
        assert_eq!(result.df_term, case["df"][0].as_i64().unwrap());
        assert_eq!(result.df_residual, case["df"][1].as_i64().unwrap());
        assert_eq!(result.exceedances, wanted["exceedances"].as_i64().unwrap());
        assert_eq!(result.permutations_executed, i64::from(draws));
        assert_eq!(result.ss_exponent, 0);
        assert_eq!(result.numerically_unresolved, Some(false));
        assert!(result.resolution_ratio >= 0.0);
        let values = [
            result.ss_total,
            result.ss_covariates,
            result.ss_term,
            result.ss_residual,
            result.r_squared,
            result.partial_r_squared,
            result.pseudo_f,
            result.log10_permutation_bound,
            result.p_value,
        ];
        let expected = case["summary"]
            .as_array()
            .unwrap()
            .iter()
            .chain([&wanted["log10_bound"], &wanted["p_value"]])
            .map(|value| value.as_f64().unwrap());
        for (value, wanted) in values.iter().zip(expected) {
            let error = (value - wanted).abs();
            assert!(error <= 1e-14);
            max_error = max_error.max(error);
        }
    }
    assert!(permanova(
        &ctx,
        x,
        &groups,
        PermanovaAdjustment::Conditions {
            codes: &strata,
            factors: 2
        },
        0,
        0
    )
    .is_err());
    println!("N4M_DIAGNOSTIC_DELTA diagnostics.permanova {max_error:.17e}");
}
#[test]
fn ranking_native_witness() {
    use serde_json::json;

    print_runtime();
    let mut fields =
        include_str!("../../../../parity/fixtures/ranking_binding_v1.txt").split_whitespace();
    while let Some(id) = fields.next() {
        let method = match fields.next().unwrap() {
            "0" => RankingMethod::AverageRank,
            "1" => RankingMethod::Elo,
            "2" => RankingMethod::BradleyTerry,
            "3" => RankingMethod::TrueSkill1v1,
            "4" => RankingMethod::WengLinBradleyTerry,
            _ => panic!("invalid ranking fixture method"),
        };
        let higher = fields.next().unwrap() == "1";
        let rows: usize = fields.next().unwrap().parse().unwrap();
        let cols: usize = fields.next().unwrap().parse().unwrap();
        let values = fields
            .by_ref()
            .take(rows * cols)
            .map(|value| value.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        let mask: Vec<u8> = fields
            .by_ref()
            .take(rows * cols)
            .map(|value| value.parse().unwrap())
            .collect();
        let data = values
            .chunks_exact(cols)
            .zip(mask.chunks_exact(cols))
            .flat_map(|(row, present)| {
                row.iter()
                    .zip(present)
                    .map(
                        |(&value, &available)| {
                            if available == 1 {
                                value
                            } else {
                                f64::NAN
                            }
                        },
                    )
                    .chain([f64::NAN])
            })
            .collect::<Vec<_>>();
        let view = MatrixRef::strided(&data, rows, cols, cols + 1, 1).unwrap();
        let mut options = RankingOptions::new(method).unwrap();
        options.set_higher_is_better(higher);
        let result = rank(view, &mask, &options).unwrap();
        let candidates: Vec<_> = result
            .candidates
            .iter()
            .flat_map(|row| {
                [
                    json!(row.score),
                    json!(row.posterior_sd),
                    json!(row.mean_rank),
                    json!(row.observations),
                    json!(row.matches),
                    json!(row.connected_component),
                    json!(row.wins),
                    json!(row.ties),
                    json!(row.losses),
                    json!(row.global_rank),
                ]
            })
            .collect();
        println!(
            "N4M_RANKING_ROUTE_ROW {}",
            json!({
                "id": id, "candidates": candidates, "summary": [
                    json!(result.blocks), json!(result.complete_blocks), json!(result.pair_count),
                    json!(result.components), json!(result.friedman_statistic),
                    json!(result.friedman_degrees_of_freedom), json!(u8::from(result.converged)),
                    json!(result.iterations), json!(result.friedman_p_value),
                ],
            })
        );
    }
}
