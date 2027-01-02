// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use n4m::roles::{Estimator, FitInputs};
use n4m::{Context, MatrixRef};

#[test]
fn seeded_projection_matches_other_hosts() {
    let ctx = Context::new().unwrap();
    let x: Vec<_> = (0..96)
        .map(|k| {
            let (i, j) = (k / 4, k % 4);
            f64::from(((i + 1) * (j + 3) * (j + 3) + i * i + 3 * j) % 37)
        })
        .collect();
    let inputs = FitInputs::new(MatrixRef::row_major(&x, 24, 4).unwrap());
    let mut fit = Estimator::new(&ctx, "preprocessing.feature_selection.umap", None).unwrap();
    fit.fit(&ctx, &inputs).unwrap();
    let query = MatrixRef::row_major(&[1., 4., 9., 16., 7., 2., 11., 1.], 2, 4).unwrap();
    let projected = fit.transform(&ctx, query).unwrap();
    assert_eq!(
        projected.data,
        [
            2.7112391355810948,
            -3.6971358554013514,
            2.509964951710539,
            -3.6994081114833
        ]
    );
    let replay = Estimator::from_n4me(&ctx, &fit.to_n4me(&ctx, true).unwrap()).unwrap();
    assert_eq!(replay.transform(&ctx, query).unwrap(), projected);
}
