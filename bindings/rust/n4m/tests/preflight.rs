use n4m::{preflight, Context, MatrixRef};

fn emit(id: &str, values: impl IntoIterator<Item = f64>) {
    print!("PREFLIGHT {id}");
    for value in values {
        print!(" {:016x}", value.to_bits());
    }
    println!();
}

#[test]
fn pca_summary_native_witness() {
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
}
