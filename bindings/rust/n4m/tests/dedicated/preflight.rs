use n4m::{preflight, Context, MatrixRef};

fn emit(id: &str, values: impl IntoIterator<Item = f64>) {
    print!("PREFLIGHT {id}");
    for value in values {
        print!(" {:016x}", value.to_bits());
    }
    println!();
}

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
    let x = [1., 2., 0., 3., 5., 6., 9., 12.];
    for (id, rows, cols) in [("pca_tall", 4, 2), ("pca_wide", 2, 4)] {
        let strided: Vec<f64> = x
            .chunks_exact(cols)
            .flat_map(|row| row.iter().copied().chain([f64::NAN]))
            .collect();
        let pca = preflight::pca(
            &ctx,
            MatrixRef::strided(&strided, rows, cols, cols + 1, 1).unwrap(),
            2,
        )
        .unwrap();
        emit(
            id,
            pca.scores
                .data
                .into_iter()
                .chain(pca.loadings.data)
                .chain(pca.eigenvalues)
                .chain(pca.full_moments)
                .chain([pca.resolution])
                .chain(
                    pca.unresolved
                        .into_iter()
                        .map(|value| f64::from(u8::from(value))),
                ),
        );
    }
    let summary =
        preflight::summary(&ctx, &[-4., f64::NAN, 6., 9., 0.], Some(&[1, 0, 1, 0, 1])).unwrap();
    emit("summary", summary);
    assert!(preflight::summary(&ctx, &[], None).unwrap()[3].is_nan());
    assert!(preflight::summary(&ctx, &[1., 2., 3.], Some(&[1])).is_err());
    let values = [
        1., 2., 4., 6., 9., 2., 3., 5., 7., 11., 11., 12., 14., 17., 18., 12., 13., 16., 20., 21.,
    ];
    let x = MatrixRef::row_major(&values, 4, 5).unwrap();
    let groups = [0, 0, 1, 1];
    let mut valid = [1; 20];
    valid[17] = 0;
    let rep = preflight::repeatability(&ctx, x, &groups, Some(&valid)).unwrap();
    emit(
        "repeatability",
        rep.pooled_sd
            .into_iter()
            .chain(rep.icc)
            .chain(rep.n_complete_groups.into_iter().map(|count| count as f64))
            .chain(rep.band_status.into_iter().map(f64::from)),
    );
    let noise = preflight::noise_proxy(&ctx, x, 3, 1, Some(&valid)).unwrap();
    emit(
        "noise_proxy",
        noise
            .band_noise
            .into_iter()
            .chain(noise.band_counts.into_iter().map(|count| count as f64))
            .chain([noise.pooled, noise.gain]),
    );
    let snv = preflight::snv(&ctx, x, Some((&groups, 2))).unwrap();
    emit(
        "grouped_snv",
        snv.matrix.data.into_iter().chain(snv.error_bounds),
    );
    let near = preflight::nearest_neighbors(&ctx, x, x, 3, Some((&groups, &groups))).unwrap();
    emit(
        "nearest_neighbors",
        near.indices
            .iter()
            .map(|value| *value as f64)
            .chain(near.distances.data),
    );
    for (id, targets, categorical) in [
        ("contrast_continuous", [1., 4., 9., 15.], false),
        ("contrast_categorical", [0., 1., 1., 0.], true),
    ] {
        let c =
            preflight::local_contrast(&ctx, &targets, &near.indices, 3, Some(&groups), categorical)
                .unwrap();
        emit(
            id,
            [
                c.contrast,
                c.fraction_rows_with_neighbors,
                c.observed_same_class_fraction,
                c.expected_same_class_fraction,
            ],
        );
    }
    for (id, comparison) in [
        (
            "pairs_within",
            preflight::PairComparison::Within {
                groups: Some(&groups),
            },
        ),
        (
            "pairs_across",
            preflight::PairComparison::Across {
                reference: x,
                groups: Some((&groups, &groups)),
            },
        ),
    ] {
        let p = preflight::tolerance_pairs(&ctx, x, comparison, 18., 2).unwrap();
        emit(
            id,
            p.pairs
                .into_iter()
                .flatten()
                .map(|v| v as f64)
                .chain(p.distances)
                .chain(p.query_flags.into_iter().map(f64::from))
                .chain(p.reference_flags.into_iter().map(f64::from))
                .chain([p.total_pairs as f64, p.candidate_pairs as f64]),
        );
    }
    let factors = [-4, -4, 2, 2, 7, 7, 7, -4];
    for (id, targets, categorical) in [
        (
            "factor_continuous",
            [1., 4., 9., 15., 20., 25., 30., 2.],
            false,
        ),
        ("factor_categorical", [1., 0., 1., 1., 0., 0., 0., 1.], true),
    ] {
        let p = preflight::factor_association(
            &ctx,
            &factors,
            &targets,
            categorical,
            31,
            9_007_199_254_740_993,
        )
        .unwrap();
        emit(
            id,
            [
                p.effect_size,
                p.statistic,
                p.df1,
                p.df2,
                p.n_levels,
                p.n_target_values,
                p.log10_distinct_permutations,
                p.p_value,
                p.n_at_least_observed as f64,
                p.n_permutations_executed as f64,
            ],
        );
    }
}
