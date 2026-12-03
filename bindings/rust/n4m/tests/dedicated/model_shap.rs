use n4m::{
    explain::{model_agnostic_shap, ShapBaseline, ShapMethod, ShapOptions},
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
