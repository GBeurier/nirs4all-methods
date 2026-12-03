use n4m::{component_analysis::*, MatrixRef};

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
    let x = [0., 0., 0., 1., 1., 0., 1., 1.].repeat(8);
    let design = MatrixRef::row_major(&x, 32, 2).unwrap();
    let bounds = MatrixRef::row_major(&[0., 1., 0., 1.], 2, 2).unwrap();
    let mut options = FanovaOptions::new().unwrap();
    options.num_trees = 12;
    options.seed = 9_007_199_254_740_993;
    for (id, order) in [("main_only", 1), ("interaction", 2), ("constant", 2)] {
        options.max_order = order;
        let y = x
            .chunks_exact(2)
            .map(|row| match id {
                "main_only" => 2. * row[0] + row[1],
                "interaction" => 2. * row[0] + row[1] + 3. * row[0] * row[1],
                _ => 2.,
            })
            .collect::<Vec<_>>();
        let target = MatrixRef::row_major(&y, 32, 1).unwrap();
        let validation = (id != "constant").then(|| {
            (
                MatrixRef::row_major(&x[..8], 4, 2).unwrap(),
                MatrixRef::row_major(&y[..4], 4, 1).unwrap(),
            )
        });
        let fit = fanova(design, target, &[0, 2], bounds, validation, &options);
        if !fanova_available().unwrap() {
            assert_eq!(fit.unwrap_err().kind, n4m::ErrorKind::BackendUnavailable);
            println!("FANOVA backend_off 0000000000000000");
            return;
        }
        let fit = fit.unwrap();
        let d = fit.diagnostics;
        assert_eq!(d.fit_state, i32::from(id == "constant"));
        let diagnostics = [
            d.fit_state as f64,
            d.observations as f64,
            d.features as f64,
            d.trees as f64,
            d.informative_trees as f64,
            d.marginal_evaluations as f64,
            d.mean_tree_variance,
            d.remainder_fraction,
            d.train_rmse,
            d.validation_rmse,
            d.validation_r2,
        ];
        print!("FANOVA {id}");
        let values = fit
            .main_effects
            .into_iter()
            .flatten()
            .chain(fit.pair_effects.into_iter().flatten())
            .chain(diagnostics);
        for value in values {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
}
