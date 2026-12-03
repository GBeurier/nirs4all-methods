use n4m::diagnostics::{
    variance_component_intervals, variance_components, VarianceIntervalOptions,
};
use n4m::{Context, MatrixRef};

#[test]
fn variance_components_native_witness() {
    println!(
        "N4M_DEDICATED_RUNTIME {}",
        if cfg!(feature = "dynamic") {
            "rust_dynamic"
        } else {
            "rust_linked"
        }
    );
    let ctx = Context::new().unwrap();
    let mut fixture = include_str!(
        "../../../../../benchmarks/cross_binding/qualification_drivers/variance_inputs.txt"
    )
    .split_whitespace();
    while let Some(name) = fixture.next() {
        let header: Vec<i32> = fixture
            .by_ref()
            .take(5)
            .map(|v| v.parse().unwrap())
            .collect();
        let (rows, cols) = (header[0] as usize, header[1] as usize);
        let mut x = Vec::new();
        let mut groups = Vec::new();
        let mut clusters = Vec::new();
        let mut mask = Vec::new();
        for _ in 0..rows {
            groups.push(fixture.next().unwrap().parse().unwrap());
            clusters.push(fixture.next().unwrap().parse().unwrap());
            for _ in 0..cols {
                mask.push(fixture.next().unwrap().parse().unwrap());
                x.push(fixture.next().unwrap().parse().unwrap());
            }
        }
        let x = MatrixRef::row_major(&x, rows, cols).unwrap();
        assert!(variance_components(&ctx, x, &groups, Some(&[1])).is_err());
        let mask = (header[2] == 1).then_some(mask.as_slice());
        let result = variance_components(&ctx, x, &groups, mask).unwrap();
        let intervals = variance_component_intervals(
            &ctx,
            x,
            &groups,
            mask,
            VarianceIntervalOptions {
                clusters: (header[3] == 1).then_some(clusters.as_slice()),
                confidence: 0.95,
                bootstrap_draws: header[4],
                seed: 9_007_199_254_740_993,
            },
        )
        .unwrap();
        print!("VARIANCE {name}");
        for v in result.band_status {
            print!(" {v}");
        }
        for v in intervals.valid_replicates {
            print!(" {v}");
        }
        for v in result
            .estimates
            .into_iter()
            .chain(intervals.bounds)
            .flatten()
        {
            print!(" {:016x}", v.to_bits());
        }
        println!();
    }
}
