use n4m::{
    explain::{tree_shap, TreeDecision, TreeEnsemble},
    Context, MatrixRef,
};

#[test]
fn native_witness() {
    println!(
        "N4M_DEDICATED_RUNTIME {}",
        if cfg!(feature = "dynamic") {
            "rust_dynamic"
        } else {
            "rust_linked"
        }
    );
    let ctx = Context::new().unwrap();
    let x = [-1., 1., 0., 2., 1., 3., f64::NAN, f64::NAN];
    let x = MatrixRef::row_major(&x, 4, 2).unwrap();
    let mut ensemble = TreeEnsemble {
        tree_offsets: &[0, 3, 6],
        feature: &[0, -1, -1, 1, -1, -1],
        left: &[1, -1, -1, 1, -1, -1],
        right: &[2, -1, -1, 2, -1, -1],
        default_left: Some(&[1, 0, 0, 0, 0, 0]),
        threshold: &[0., 0., 0., 2., 0., 0.],
        cover: &[8., 2., 6., 8., 4., 4.],
        value: &[0., 0., 1., -2., 3., 4., 0., 0., -1., 2., 7., 6.],
        n_outputs: 2,
        decision: TreeDecision::LessOrEqual,
        base_offset: Some(&[0.25, -0.5]),
        tree_scale: 0.5,
    };
    let groups = [0, 0];
    for (id, decision, grouping) in [
        ("features_le", TreeDecision::LessOrEqual, None),
        (
            "grouped_lt",
            TreeDecision::StrictlyLess,
            Some((groups.as_slice(), 1)),
        ),
    ] {
        ensemble.decision = decision;
        let result = tree_shap(&ctx, x, ensemble, grouping).unwrap();
        for row in 0..4 {
            for out in 0..2 {
                let contributions = (0..result.n_groups)
                    .map(|g| result.attributions[(row * result.n_groups + g) * 2 + out])
                    .sum::<f64>();
                let index = row * 2 + out;
                assert!(
                    (contributions + result.expected.data[index] - result.predictions.data[index])
                        .abs()
                        < 1e-14
                );
            }
        }
        print!("TREESHAP {id}");
        let values = result
            .attributions
            .into_iter()
            .chain(result.expected.data)
            .chain(result.predictions.data);
        for value in values {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
    ensemble.tree_offsets = &[0, 3, 7];
    assert!(tree_shap(&ctx, x, ensemble, None).is_err());
}
