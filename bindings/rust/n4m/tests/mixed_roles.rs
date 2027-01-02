// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use n4m::roles::{Estimator, FitInputs, NamedInput, Params};
use n4m::{Context, MatrixRef};

#[test]
fn labelled_mixed_model() {
    let ctx = Context::new().unwrap();
    let id = "models.mixed.mixed_model";
    let mut params = Params::new(&ctx, id).unwrap();
    params.set_string("random", "~ g").unwrap();
    assert_eq!(params.get_string("random").unwrap(), "~ g");
    let mut fit = Estimator::new(&ctx, id, Some(&params)).unwrap();
    let y = [1., 2., 3., 4., 5., 6., 8., 9., 10., 12., 13., 14.];
    let groups = ["A", "B", "C", "D"].map(|v| [v; 3]).concat();
    let factor = [NamedInput::factor("g", &groups).unwrap()];
    fit.fit(
        &ctx,
        &FitInputs::without_x()
            .named(&factor)
            .y(MatrixRef::row_major(&y, 12, 1).unwrap()),
    )
    .unwrap();
    let check = |model: &Estimator| {
        let keys = [NamedInput::classify("g").unwrap()];
        let out = model
            .query(&ctx, "predict", &FitInputs::without_x().named(&keys))
            .unwrap();
        assert_eq!(out.string_vector("levels").unwrap(), ["A", "B", "C", "D"]);
        assert!((out.double_matrix("mean").unwrap().data[0] - 2.07636363636364).abs() < 1e-10);
        let expr = [NamedInput::formula("h2 ~ V1 / (V1 + V2)").unwrap()];
        let v = model
            .query(&ctx, "vpredict", &FitInputs::without_x().named(&expr))
            .unwrap();
        assert!((v.scalar("estimate").unwrap() - 271. / 283.).abs() < 1e-10);
    };
    check(&fit);
    check(&Estimator::from_n4me(&ctx, &fit.to_n4me(&ctx, false).unwrap()).unwrap());
    if let Ok(path) = std::env::var("N4M_MIXED_STATE") {
        check(&Estimator::from_n4me(&ctx, &std::fs::read(path).unwrap()).unwrap());
    }
}
