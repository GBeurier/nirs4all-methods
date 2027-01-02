// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use n4m::roles::{run_procedure, Estimator, FitInputs, Params, RolePipeline};
use n4m::{Context, MatrixRef};

#[test]
fn restored_options() {
    let c = Context::new().unwrap();
    let data: Vec<_> = (0..288)
        .map(|i| (((i / 12 + 1) * (i % 12 + 1)) as f64 * 0.19).sin())
        .collect();
    let x = MatrixRef::row_major(&data, 24, 12).unwrap();
    let labels: Vec<i64> = (0..24).map(|i| i % 3).collect();
    for name in ["pls_da", "opls_da", "pls_lda"] {
        let id = format!("models.classification.{name}");
        let mut p = Params::new(&c, &id).unwrap();
        if name != "pls_lda" {
            p.set_enum("probability", "bayes").unwrap();
        }
        let mut pipe = RolePipeline::new(&c, &[(&id, Some(&p))]).unwrap();
        pipe.fit(&c, &FitInputs::new(x).labels(&labels)).unwrap();
        for row in pipe
            .predict_proba(&c, x, None)
            .unwrap()
            .data
            .chunks_exact(3)
        {
            assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    let y: Vec<_> = data.chunks_exact(12).map(|r| r[0] + r[1]).collect();
    for id in [
        "preprocessing.resampling.crop",
        "preprocessing.wavelets.wavelet",
        "selection.interval_select",
        "selection.cars",
        "selection.uve",
    ] {
        let mut p = Params::new(&c, id).unwrap();
        match id {
            "preprocessing.resampling.crop" => p.set_int("start", -4).unwrap().set_int("end", -1),
            "preprocessing.wavelets.wavelet" => p.set_enum("family", "db38"),
            "selection.interval_select" => p
                .set_bool("scale_x", true)
                .unwrap()
                .set_int("interval_width", 4),
            "selection.cars" => p.set_int("n_runs", 4),
            _ => p.set_enum("preset", "cai_li_shao_2008"),
        }
        .unwrap();
        let mut op = Estimator::new(&c, id, Some(&p)).unwrap();
        let mut inputs = FitInputs::new(x);
        if id.starts_with("selection.") {
            inputs = inputs.y(MatrixRef::row_major(&y, 24, 1).unwrap());
        }
        op.fit(&c, &inputs).unwrap();
        let z = op.transform(&c, x).unwrap();
        assert!(!z.data.is_empty() && z.data.iter().all(|v| v.is_finite()));
        if id.ends_with("crop") {
            assert_eq!(
                z.data,
                data.chunks_exact(12)
                    .flat_map(|r| r[8..11].iter().copied())
                    .collect::<Vec<_>>()
            );
        }
    }
    let axis: Vec<_> = (0..12).map(|i| 1400. + i as f64 * 10.).collect();
    for id in [
        "augmentation.environmental.temperature",
        "augmentation.scattering.dead_band",
        "augmentation.scattering.batch_effect",
    ] {
        let mut inputs = FitInputs::new(x);
        if !id.ends_with("dead_band") {
            inputs = inputs.axis(&axis);
        }
        let res = run_procedure(&c, id, None, &inputs).unwrap();
        assert_ne!(res.double_matrix("X").unwrap().data, data);
    }
    let id = "splitters.kennard_stone";
    let mut p = Params::new(&c, id).unwrap();
    p.set_double("pca_components", 0.75)
        .unwrap()
        .set_enum("metric", "mahalanobis")
        .unwrap();
    assert_eq!(
        run_procedure(&c, id, Some(&p), &FitInputs::new(x))
            .unwrap()
            .folds()
            .unwrap()
            .len(),
        1
    );
    let id = "diagnostics.model_comparison";
    let mut p = Params::new(&c, id).unwrap();
    p.set_enum("test", "wilcoxon").unwrap();
    let scores =
        MatrixRef::row_major(&[1., 0., 2., 0., 3., 0., 4., 0., 5., 0., 6., 0.], 6, 2).unwrap();
    assert_eq!(
        run_procedure(&c, id, Some(&p), &FitInputs::new(scores))
            .unwrap()
            .scalar("p_value")
            .unwrap(),
        1. / 32.
    );
}
