// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use n4m::roles::{Estimator, FitInputs};
use n4m::{Context, MatrixRef};

#[test]
fn marker_roles_replay_training_selection_and_predictions() {
    let ctx = Context::new().unwrap();
    let x = [
        0.,
        0.,
        1.,
        0.,
        1.,
        f64::NAN,
        1.,
        0.,
        1.,
        1.,
        1.,
        0.,
        2.,
        1.,
        0.,
        2.,
        2.,
        2.,
        1.,
        0.,
        1.,
        0.,
        2.,
        0.,
        1.,
        1.,
        2.,
        2.,
        2.,
        2.,
    ];
    let panel: Vec<_> = x
        .chunks_exact(3)
        .flat_map(|r| [r[0], r[1], r[2], r[0], 1.])
        .collect();
    let view = MatrixRef::row_major(&panel, 10, 5).unwrap();
    for (id, indices) in [
        ("selection.genomic.marker_qc", vec![0, 1, 2, 3]),
        ("selection.genomic.ld_prune", vec![0, 1, 2]),
    ] {
        let mut fit = Estimator::new(&ctx, id, None).unwrap();
        let mut data = FitInputs::new(view);
        if id.ends_with("ld_prune") {
            data = data.feature_groups(&[1; 5]);
        }
        fit.fit(&ctx, &data).unwrap();
        assert_eq!(fit.selected_indices().unwrap(), indices);
        let replay = Estimator::from_n4me(&ctx, &fit.to_n4me(&ctx, false).unwrap()).unwrap();
        let probe = MatrixRef::row_major(&panel[..5], 1, 5).unwrap();
        assert_eq!(
            fit.transform(&ctx, probe).unwrap(),
            replay.transform(&ctx, probe).unwrap()
        );
    }
    let y = [1., 2., 5., 1., 4., 6., 3., 0., 2., 5.];
    let query = MatrixRef::row_major(&[0., 2., f64::NAN, 2., 0., 1.], 2, 3).unwrap();
    let data = FitInputs::new(MatrixRef::row_major(&x, 10, 3).unwrap())
        .y(MatrixRef::row_major(&y, 10, 1).unwrap());
    for (id, expected) in [
        (
            "models.genomic.gblup",
            [1.1275958495028804, 4.672404150497119],
        ),
        (
            "models.genomic.rkhs",
            [1.8006643291939177, 3.817084745871445],
        ),
    ] {
        let mut fit = Estimator::new(&ctx, id, None).unwrap();
        fit.fit(&ctx, &data).unwrap();
        let retained = id.ends_with("rkhs");
        if retained {
            assert!(fit.to_n4me(&ctx, false).is_err());
        }
        let replay = Estimator::from_n4me(&ctx, &fit.to_n4me(&ctx, retained).unwrap()).unwrap();
        let pred = fit.predict(&ctx, query).unwrap();
        assert_eq!(pred, replay.predict(&ctx, query).unwrap());
        for (v, w) in pred.data.iter().zip(expected) {
            assert!((v - w).abs() < 1e-9);
        }
    }
}
