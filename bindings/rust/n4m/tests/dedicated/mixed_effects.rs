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
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut groups = Vec::new();
    for (i, offset) in [-2., 0.5, 1.5, -1., 2., 0.].into_iter().enumerate() {
        for j in 0..4 {
            let z = j as f64 - 1.;
            x.extend([1., z]);
            y.push(3. + 2. * z + offset + (((i * 3 + j * 5) % 7) as f64 - 3.) / 8.);
            groups.push(9_007_199_254_740_993 + i as i64);
        }
    }
    let y_view = MatrixRef::row_major(&y, 24, 1).unwrap();
    let mut options = MixedEffectsOptions::new().unwrap();
    if !mixed_effects_available().unwrap() {
        let x_view = MatrixRef::row_major(&x, 24, 2).unwrap();
        assert_eq!(
            mixed_effects(x_view, y_view, &groups, 1, &options)
                .unwrap_err()
                .kind,
            n4m::ErrorKind::BackendUnavailable
        );
        println!("MIXED backend_off 0000000000000000");
        return;
    }
    for (id, reml) in [("ml", false), ("reml", true), ("rank_deficient", true)] {
        if id == "rank_deficient" {
            x.iter_mut()
                .skip(1)
                .step_by(2)
                .for_each(|value| *value = 1.);
        }
        options.set_reml(reml);
        let x_view = MatrixRef::row_major(&x, 24, 2).unwrap();
        let fit = mixed_effects(x_view, y_view, &groups, 1, &options).unwrap();
        let d = fit.diagnostics;
        assert_eq!(d.fit_state, if id == "rank_deficient" { 2 } else { 0 });
        let diagnostics = [
            d.fit_state as f64,
            d.reason as f64,
            d.converged as f64,
            d.singular as f64,
            d.boundary as f64,
            d.optimizer_status as f64,
            d.observations as f64,
            d.fixed_effects as f64,
            d.group_terms as f64,
            d.design_rank as f64,
            d.total_group_levels as f64,
            d.evaluations as f64,
            d.objective,
            d.log_likelihood,
            d.residual_df,
            d.condition_number,
        ];
        print!("MIXED {id}");
        let values = fit
            .beta
            .into_iter()
            .chain(fit.covariance.data)
            .chain(fit.standard_errors)
            .chain(fit.variances)
            .chain(diagnostics);
        for value in values {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
}
