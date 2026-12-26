use n4m::{
    explain::{
        affine_form, background_rows, default_group_width, groups_by_source, linear_shap,
        model_agnostic_shap, ShapBaseline, ShapMethod, ShapOptions, AFFINE_TOLERANCE,
    },
    Context, Error, ErrorKind, Matrix, MatrixRef,
};

fn predict(batch: &Matrix) -> Result<Matrix, Error> {
    let data = batch
        .data
        .chunks_exact(3)
        .flat_map(|x| [x[0] * x[2] + 2. * x[1] + 7., 3. * x[2] - 2. * x[0]])
        .collect();
    Ok(Matrix {
        rows: batch.rows,
        cols: 2,
        data,
    })
}

#[test]
fn native_witness() {
    super::print_runtime();
    let ctx = Context::new().unwrap();
    let x = MatrixRef::strided(&[2., -1., 3., 2., 4., -3.], 2, 3, 1, 2).unwrap();
    let bg = MatrixRef::row_major(&[0., 0., 0., 1., 1., 1.], 2, 3).unwrap();
    let grouping = Some((&[0, 0, 1][..], 2));
    let mut options = ShapOptions {
        n_outputs: 2,
        n_permutations: 4,
        seed: 19,
        max_batch_rows: 3,
        ..ShapOptions::default()
    };
    for (name, method) in [
        ("exact", ShapMethod::Exact),
        ("permutation", ShapMethod::Permutation),
        ("kernel", ShapMethod::Kernel),
    ] {
        options.method = method;
        let mut batches = 0;
        let result = model_agnostic_shap(&ctx, x, bg, grouping, options, |batch| {
            assert!(batch.rows <= options.max_batch_rows);
            batches += 1;
            predict(batch)
        })
        .unwrap();
        assert!(batches > 1);
        assert_eq!(result.expected.data, [8.5, 0.5, 8.5, 0.5]);
        assert_eq!(result.predictions.data, [21., 8., 14., -7.]);
        for (observed, expected) in result
            .attributions
            .iter()
            .zip([8.25, -3., 4.25, 10.5, 4.75, 3., 0.75, -10.5])
        {
            assert!((observed - expected).abs() < 1e-12);
        }
        assert_eq!(
            result.std_error.is_some(),
            method == ShapMethod::Permutation
        );
        print!("MODELSHAP {name}");
        for value in result
            .attributions
            .into_iter()
            .chain(result.expected.data)
            .chain(result.predictions.data)
            .chain(result.std_error.into_iter().flatten())
        {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
    options.method = ShapMethod::Exact;
    let error = Error {
        kind: ErrorKind::Cancelled,
        status: 17,
        message: "callback aborted".into(),
    };
    assert_eq!(
        model_agnostic_shap(&ctx, x, bg, grouping, options, |_| Err(error.clone())).unwrap_err(),
        error,
    );
    let error = model_agnostic_shap(&ctx, x, bg, grouping, options, |batch| {
        let mut predictions = predict(batch)?;
        predictions.data[0] = f64::NAN;
        Ok(predictions)
    })
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::NumericalFailure);
    assert!(error.message.contains("nonfinite"));
    let error = model_agnostic_shap(&ctx, x, bg, grouping, options, |batch| {
        let mut predictions = predict(batch)?;
        predictions.data.pop();
        Ok(predictions)
    })
    .unwrap_err();
    assert!(error.message.contains("prediction shape"));
    let wide_data = [0.; 17];
    let wide = MatrixRef::row_major(&wide_data, 1, 17).unwrap();
    assert_eq!(
        model_agnostic_shap(&ctx, wide, wide, None, options, |_| unreachable!())
            .unwrap_err()
            .kind,
        ErrorKind::Unsupported,
    );
    options.baseline = ShapBaseline::Interpolate;
    let empty = MatrixRef::row_major(&[], 0, 3).unwrap();
    assert!(model_agnostic_shap(&ctx, x, empty, grouping, options, predict).is_ok());
    let disjoint = Some((&[0, 1, 0][..], 2));
    assert!(
        model_agnostic_shap(&ctx, x, empty, disjoint, options, |_| unreachable!())
            .unwrap_err()
            .message
            .contains("contiguous")
    );
}

/// The rows come from Python: sorted by `hashlib.sha256(f"{seed}:{row}").digest()`.
#[test]
fn background_and_groups() {
    let ctx = Context::new().unwrap();
    let rows = (0..100).rev().collect::<Vec<_>>();
    let drawn = background_rows(&ctx, &rows, 7, 12345).unwrap();
    assert_eq!(drawn, [3, 15, 31, 40, 50, 53, 92]);
    assert_eq!(background_rows(&ctx, &[9, 2], 5, 1).unwrap(), [2, 9]);
    assert!(background_rows(&ctx, &[], 5, 1).is_err());

    let width = |method, features| default_group_width(&ctx, method, features).unwrap();
    assert_eq!(width(None, 700), 1);
    assert_eq!(width(Some(ShapMethod::Exact), 161), 11);
    assert_eq!(width(Some(ShapMethod::Permutation), 21), 20);
    assert_eq!(
        groups_by_source(&ctx, 9, 3, &[0, 5, 5]).unwrap(),
        (vec![0, 0, 0, 1, 1, 2, 2, 2, 3], 4),
    );
    assert_eq!(
        groups_by_source(&ctx, 5, 4, &[]).unwrap(),
        (vec![0, 0, 0, 0, 1], 2)
    );
    let error = groups_by_source(&ctx, 5, 4, &[1]).unwrap_err();
    assert!(error.message.contains("source_starts"), "{error:?}");
}

/// The coefficients of a known model, and the attributions `(x - mean) . B` of its form.
#[test]
fn affine_form_of_predictions() {
    let ctx = Context::new().unwrap();
    // Column-major storage of [[1, 2, 0], [5, 2, 0]].
    let x = MatrixRef::strided(&[1., 5., 2., 2., 0., 0.], 2, 3, 1, 2).unwrap();
    let bg = MatrixRef::row_major(&[0., 2., 0., 2., 2., 0.], 2, 3).unwrap();
    let model = |bend: f64| {
        move |batch: &Matrix| {
            assert!(batch.rows <= 3);
            let rows = batch.data.chunks_exact(3);
            let outputs = |z: &[f64]| {
                [
                    3. * z[0] - z[1] + 0.5 * z[2] + 7.,
                    z[0] + bend * z[0] * z[0],
                ]
            };
            Ok(Matrix {
                data: rows.flat_map(outputs).collect(),
                rows: batch.rows,
                cols: 2,
            })
        }
    };
    let form = affine_form(&ctx, x, bg, AFFINE_TOLERANCE, 3, model(0.)).unwrap();
    let form = form.unwrap();
    assert_eq!(form.coefficients.data, [3., 1., -1., 0., 0.5, 0.]);
    assert_eq!((form.coefficients.rows, form.coefficients.cols), (3, 2));
    assert_eq!(form.intercept, [7., 0.]);
    assert_eq!(form.reference, [1., 2., 0.]);
    let bent = affine_form(&ctx, x, bg, AFFINE_TOLERANCE, 3, model(1.)).unwrap();
    assert_eq!(bent, None);

    let coefficients = MatrixRef::row_major(&form.coefficients.data, 3, 2).unwrap();
    let shap = linear_shap(
        &ctx,
        x,
        coefficients,
        &form.reference,
        Some(&form.intercept),
        None,
    )
    .unwrap();
    assert_eq!(shap.expected.data, [8., 1., 8., 1.]);
    assert_eq!(shap.attributions[6..], [12., 4., 0., 0., 0., 0.]);

    let missing = MatrixRef::row_major(&[f64::NAN, 2., 0.], 1, 3).unwrap();
    let error = affine_form(&ctx, missing, bg, AFFINE_TOLERANCE, 3, model(0.)).unwrap_err();
    assert_eq!(error.kind, ErrorKind::NumericalFailure);
}

/// Occlusion of the case of `native_witness`, by hand: f(x) minus the mean of f with the
/// group of each background row.
#[test]
fn occlusion_by_hand() {
    let ctx = Context::new().unwrap();
    let x = MatrixRef::strided(&[2., -1., 3., 2., 4., -3.], 2, 3, 1, 2).unwrap();
    let bg = MatrixRef::row_major(&[0., 0., 0., 1., 1., 1.], 2, 3).unwrap();
    let options = ShapOptions {
        method: ShapMethod::Occlusion,
        n_outputs: 2,
        ..ShapOptions::default()
    };
    let grouping = Some((&[0, 0, 1][..], 2));
    let result = model_agnostic_shap(&ctx, x, bg, grouping, options, predict).unwrap();
    assert_eq!(
        result.attributions,
        [11., -3., 7., 10.5, 7.5, 3., 3.5, -10.5]
    );
    assert_eq!(result.expected.data, [8.5, 0.5, 8.5, 0.5]);
    assert_eq!(result.predictions.data, [21., 8., 14., -7.]);
    assert_eq!(result.std_error, None);
}

/// LIME against the normal equations of its published regression, on the masks that the
/// predictor receives: weight sqrt(exp(-d^2 / w^2)), d = 1 - sqrt(present / groups), and a
/// penalty on the two coefficients only.
#[test]
fn lime_by_normal_equations() {
    let ctx = Context::new().unwrap();
    let x = MatrixRef::row_major(&[2., 5.], 1, 2).unwrap();
    let bg = MatrixRef::row_major(&[0., 1., 0., 1.], 2, 2).unwrap();
    for (lime_kernel_width, lime_ridge) in [(0., 1.), (0.3, 0.), (0.8, 2.5)] {
        let options = ShapOptions {
            method: ShapMethod::Lime,
            baseline: ShapBaseline::Mean,
            n_coalitions: 60,
            max_batch_rows: 7,
            seed: 3,
            lime_kernel_width,
            lime_ridge,
            ..ShapOptions::default()
        };
        let mut samples = Vec::new();
        let result = model_agnostic_shap(&ctx, x, bg, None, options, |batch| {
            let mut data = Vec::new();
            for row in batch.data.chunks_exact(2) {
                let present = [row[0] == 2., row[1] == 5.];
                data.push(row[0] * row[1] + 3. * row[0]);
                samples.push((
                    present.map(|here| f64::from(u8::from(here))),
                    data[data.len() - 1],
                ));
            }
            Ok(Matrix {
                rows: batch.rows,
                cols: 1,
                data,
            })
        })
        .unwrap();
        assert_eq!(samples.len(), 60);
        assert_eq!(
            samples.iter().filter(|(mask, _)| *mask == [1., 1.]).count(),
            1
        );

        let width = if lime_kernel_width == 0. {
            0.75 * 2_f64.sqrt()
        } else {
            lime_kernel_width
        };
        let weight = |mask: &[f64; 2]| {
            let distance = 1. - ((mask[0] + mask[1]) / 2.).sqrt();
            (-(distance / width).powi(2)).exp().sqrt()
        };
        // Weighted sums of the products of 1, z0, z1 and f.
        let mut sums = [[0.; 4]; 3];
        for (mask, value) in &samples {
            let terms = [1., mask[0], mask[1], *value];
            for (row, left) in sums.iter_mut().zip(terms) {
                for (sum, right) in row.iter_mut().zip(terms) {
                    *sum += weight(mask) * left * right;
                }
            }
        }
        sums[1][1] += lime_ridge;
        sums[2][2] += lime_ridge;
        // Cramer: the intercept, then the two coefficients.
        let determinant = |replaced: usize| {
            let m =
                |row: usize, column: usize| sums[row][if column == replaced { 3 } else { column }];
            m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
                - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
                + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
        };
        let observed = [
            result.expected.data[0],
            result.attributions[0],
            result.attributions[1],
        ];
        for (column, value) in observed.into_iter().enumerate() {
            let solved = determinant(column) / determinant(3);
            assert!((value - solved).abs() < 1e-11, "{column}: {value} {solved}");
        }
        assert_eq!(result.predictions.data, [16.]);
        assert_eq!(result.std_error, None);
    }
    let options = ShapOptions {
        method: ShapMethod::Lime,
        lime_ridge: -1.,
        ..ShapOptions::default()
    };
    let error = model_agnostic_shap(&ctx, x, bg, None, options, |_| unreachable!()).unwrap_err();
    assert!(error.message.contains("lime_ridge"), "{error:?}");
}
