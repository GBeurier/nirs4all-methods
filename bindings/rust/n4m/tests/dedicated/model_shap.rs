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
