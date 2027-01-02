// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use n4m::roles::{run_procedure, Estimator, FitInputs, NamedInput, Params};
use n4m::{Context, MatrixRef};

#[test]
fn breeding_states() {
    let c = Context::new().unwrap();
    let y: Vec<_> = (0..16).map(|i| (i % 5) as f64).collect();
    for hybrid in [true, false] {
        let (id, name, cols) = if hybrid {
            ("models.genomic.hybrid_gblup", "hybrid", 4)
        } else {
            ("models.genomic.two_stage", "stage", 2)
        };
        let mut p = Params::new(&c, id).unwrap();
        let mut v = vec![];
        let mut a = vec![];
        let mut b = vec![];
        let mut block = vec![];
        for i in 0..16 {
            for j in 0..cols {
                v.push(2. * ((i >> (3 - j)) & 1) as f64);
            }
            a.push(["A", "B", "C", "D"][i / 4]);
            b.push(["a", "b", "c", "d"][if hybrid { i % 4 } else { i % 4 / 2 }]);
            block.push(["0", "1"][i % 2]);
        }
        let mut inputs = vec![
            NamedInput::factor(if hybrid { "mother" } else { "genotype" }, &a).unwrap(),
            NamedInput::factor(if hybrid { "father" } else { "trial" }, &b).unwrap(),
        ];
        if hybrid {
            p.set_double_array("variance", &[1., 2., 0.5, 1.]).unwrap();
        } else {
            inputs.push(NamedInput::factor("block", &block).unwrap());
            p.set_double_array("stage_variance", &[0.6, 1.]).unwrap();
            p.set_double_array("variance", &[1.]).unwrap();
        }
        let x = MatrixRef::row_major(&v, 16, cols).unwrap();
        let mut model = Estimator::new(&c, id, Some(&p)).unwrap();
        model
            .fit(
                &c,
                &FitInputs::new(x)
                    .named(&inputs)
                    .y(MatrixRef::row_major(&y, 16, 1).unwrap()),
            )
            .unwrap();
        let pred = model.predict(&c, x).unwrap();
        let expected = 1.875 - 6. / 17. + if hybrid { 4. / 11. - 10. / 9. } else { 0. };
        assert!((pred.data[0] - expected).abs() < 1e-10);
        assert!(model.to_n4me(&c, false).is_err());
        let mut states = vec![model.to_n4me(&c, true).unwrap()];
        if let Ok(root) = std::env::var("N4M_BREEDING_STATES") {
            states.push(std::fs::read(format!("{root}/{name}.n4me")).unwrap());
        }
        for state in states {
            let back = Estimator::from_n4me(&c, &state).unwrap();
            let q = back.query(&c, "predict", &FitInputs::new(x)).unwrap();
            assert_eq!(q.double_matrix("mean").unwrap().data, pred.data);
        }
    }
}

#[test]
fn breeding_procedures() {
    let c = Context::new().unwrap();
    let x = MatrixRef::row_major(&[1., 2., 2.], 3, 1).unwrap();
    let ids = [NamedInput::factor("id", &["a", "c", "b"]).unwrap()];
    let r = run_procedure(
        &c,
        "utilities.genomic.candidate_rank",
        None,
        &FitInputs::new(x).named(&ids),
    )
    .unwrap();
    assert_eq!(r.int64_vector("order").unwrap(), [2, 1, 0]);
    let x = MatrixRef::row_major(&[1., 0., 1., 0., 1., 1.], 2, 3).unwrap();
    let chr = [NamedInput::factor("chromosome", &["a", "a", "a"]).unwrap()];
    let r = run_procedure(
        &c,
        "diagnostics.genomic.panel_stability",
        None,
        &FitInputs::new(x).named(&chr),
    )
    .unwrap();
    assert_eq!(r.scalar("mean").unwrap(), 1. / 3.);
    let parents = [
        NamedInput::factor("mother", &["a", "a"]).unwrap(),
        NamedInput::factor("father", &["b", "c"]).unwrap(),
    ];
    let r = run_procedure(
        &c,
        "utilities.genomic.inbred_parents",
        None,
        &FitInputs::new(x).named(&parents),
    )
    .unwrap();
    assert_eq!(r.double_matrix("ambiguous").unwrap().data[2], 1.);
    let r = run_procedure(
        &c,
        "utilities.genomic.parent_probabilities",
        None,
        &FitInputs::new(x).named(&parents),
    )
    .unwrap();
    assert!((r.double_matrix("probability_0").unwrap().data[0] - 1076355. / 1793941.).abs() < 1e-12);
}

#[test]
fn relationships_without_x() {
    let c = Context::new().unwrap();
    // y is a selfed offspring of x.
    let rows = [
        NamedInput::factor("id", &["y", "x"]).unwrap(),
        NamedInput::factor("mother", &["x", "a"]).unwrap(),
        NamedInput::factor("father", &["x", "b"]).unwrap(),
    ];
    let inputs = FitInputs::without_x().named(&rows);
    let r = run_procedure(&c, "utilities.genomic.pedigree", None, &inputs).unwrap();
    let a = r.double_matrix("relationship").unwrap().data;
    assert_eq!(a[..4], [1.5, 1., 0.5, 0.5]);
    let kernels = [
        NamedInput::kernel(
            "A",
            MatrixRef::row_major(&a, 4, 4).unwrap(),
            &["y", "x", "a", "b"],
        )
        .unwrap(),
        NamedInput::kernel("G", MatrixRef::row_major(&[1.2], 1, 1).unwrap(), &["x"]).unwrap(),
    ];
    let mut p = Params::new(&c, "utilities.genomic.single_step").unwrap();
    p.set_bool("align", false).unwrap();
    let inputs = FitInputs::without_x().named(&kernels);
    let r = run_procedure(&c, "utilities.genomic.single_step", Some(&p), &inputs).unwrap();
    let h = r.double_matrix("relationship").unwrap().data;
    assert!((h[0] - 1.69).abs() < 1e-12 && (h[5] - 1.19).abs() < 1e-12);
}

#[test]
fn sparse_animal_model() {
    let c = Context::new().unwrap();
    let rows = [
        NamedInput::factor("id", &["y", "x"]).unwrap(),
        NamedInput::factor("mother", &["x", "a"]).unwrap(),
        NamedInput::factor("father", &["x", "b"]).unwrap(),
    ];
    let mut p = Params::new(&c, "utilities.genomic.pedigree").unwrap();
    p.set_bool("relationship", false).unwrap();
    p.set_bool("inverse", true).unwrap();
    let inputs = FitInputs::without_x().named(&rows);
    let r = run_procedure(&c, "utilities.genomic.pedigree", Some(&p), &inputs).unwrap();
    let inverse = r.double_matrix("inverse").unwrap();
    let id = "models.mixed.mixed_model";
    let mut p = Params::new(&c, id).unwrap();
    p.set_string("random", "vm(id,A)").unwrap();
    p.set_double_array("lower", &[1., 0.5]).unwrap();
    p.set_double_array("upper", &[1., 0.5]).unwrap();
    let mut model = Estimator::new(&c, id, Some(&p)).unwrap();
    let entries = MatrixRef::row_major(&inverse.data, inverse.data.len() / 3, 3).unwrap();
    let named = [
        NamedInput::factor("id", &["y", "x", "a", "b", "y", "x"]).unwrap(),
        NamedInput::precision("A", entries, &["y", "x", "a", "b"]).unwrap(),
    ];
    let y = MatrixRef::row_major(&[3., 1., 2., 5., 4., 2.], 6, 1).unwrap();
    model
        .fit(&c, &FitInputs::without_x().named(&named).y(y))
        .unwrap();
    let keys = [NamedInput::classify("id").unwrap()];
    let q = model
        .query(&c, "predict", &FitInputs::without_x().named(&keys))
        .unwrap();
    assert_eq!(q.string_vector("levels").unwrap(), ["a", "b", "x", "y"]);
    let mean = q.double_matrix("mean").unwrap().data;
    for (v, e) in mean.iter().zip([2.1, 4.1, 2.3, 3.1]) {
        assert!((v - e).abs() < 1e-12);
    }
}

#[test]
fn field_residuals() {
    let c = Context::new().unwrap();
    let id = "models.mixed.mixed_model";
    let v = [2., 0.5, 0.25];
    let mut p = Params::new(&c, id).unwrap();
    p.set_string("residual", "ar1(column):ar1(row)").unwrap();
    p.set_double_array("lower", &v).unwrap();
    p.set_double_array("upper", &v).unwrap();
    let mut model = Estimator::new(&c, id, Some(&p)).unwrap();
    let named = [
        NamedInput::factor("row", &["1", "2", "4", "1", "2", "4"]).unwrap(),
        NamedInput::factor("column", &["1", "1", "1", "2", "2", "2"]).unwrap(),
    ];
    let y = MatrixRef::row_major(&[3., 1., 2., 5., 4., 2.], 6, 1).unwrap();
    model
        .fit(&c, &FitInputs::without_x().named(&named).y(y))
        .unwrap();
    let out = model.fit_result().unwrap().unwrap();
    let mean = out.double_matrix("blue").unwrap().data[0];
    assert!((mean - 2.7938388625592414).abs() < 1e-12);
    let axes = out.string_vector("variogram_axes").unwrap();
    assert_eq!(axes, ["column", "row"]);
}

#[test]
fn shared_slopes() {
    if let Ok(root) = std::env::var("N4M_BREEDING_STATES") {
        let c = Context::new().unwrap();
        let state = std::fs::read(format!("{root}/slopes.n4me")).unwrap();
        let model = Estimator::from_n4me(&c, &state).unwrap();
        let keys = [NamedInput::classify("g").unwrap()];
        let q = model
            .query(&c, "predict", &FitInputs::without_x().named(&keys))
            .unwrap();
        assert!((q.double_matrix("mean").unwrap().data[0] - 1.6955042794507595).abs() < 1e-10);
        assert!((q.double_matrix("pev").unwrap().data[0] - 0.186002274278662).abs() < 1e-10);
    }
}
