use n4m::decomposition::{SpectralEncoder, SpectralEncodingKind, SpectralEncodingOptions};
use n4m::ranking::paired_relative_gain;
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
