use std::collections::BTreeMap;

use n4m::diagnostics::{hdbscan, HdbscanOptions, HdbscanSelection};
use n4m::{Context, MatrixRef};
use serde_json::{json, Value};

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<String> {
    values
        .into_iter()
        .map(|value| format!("{:016x}", value.to_bits()))
        .collect()
}

#[test]
fn hdbscan_native_witness() {
    println!(
        "N4M_DEDICATED_RUNTIME {}",
        if cfg!(feature = "dynamic") {
            "rust_dynamic"
        } else {
            "rust_linked"
        }
    );
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../parity/fixtures/hdbscan_v1.json"
    ))
    .unwrap();
    let ctx = Context::new().unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let params = &case["params"];
        let options = HdbscanOptions {
            min_samples: params["min_samples"].as_i64().unwrap(),
            min_cluster_size: params["min_cluster_size"].as_i64().unwrap(),
            selection: match params["selection_method"].as_i64().unwrap() {
                0 => HdbscanSelection::ExcessOfMass,
                1 => HdbscanSelection::Leaf,
                _ => panic!("unsupported fixture selection method"),
            },
            allow_single_cluster: params["allow_single_cluster"].as_i64().unwrap() == 1,
        };
        let rows = case["rows"].as_u64().unwrap() as usize;
        let cols = case["cols"].as_u64().unwrap() as usize;
        let data = case["input_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()))
            .collect::<Vec<_>>();
        let strided = data
            .chunks_exact(cols)
            .flat_map(|row| row.iter().copied().chain([f64::NAN]))
            .collect::<Vec<_>>();
        let view = MatrixRef::strided(&strided, rows, cols, cols + 1, 1).unwrap();
        let actual = hdbscan(&ctx, view, options).unwrap();
        let expected: Vec<i64> = serde_json::from_value(case["labels"].clone()).unwrap();
        assert_eq!(actual.labels.len(), expected.len());
        let mut forward = BTreeMap::new();
        let mut reverse = BTreeMap::new();
        let mut cluster_sizes = vec![0; actual.persistence.len()];
        for (&observed, expected) in actual.labels.iter().zip(expected) {
            assert_eq!(observed == -1, expected == -1);
            if observed >= 0 {
                assert_eq!(*forward.entry(observed).or_insert(expected), expected);
                assert_eq!(*reverse.entry(expected).or_insert(observed), observed);
                cluster_sizes[observed as usize] += 1;
            }
        }
        assert_eq!(forward.len(), case["n_clusters"].as_u64().unwrap() as usize);
        assert_eq!(actual.membership.len(), rows);
        assert_eq!(actual.outlier_scores.len(), rows);
        let tree_size: Vec<_> = actual.tree.iter().map(|node| node.size).collect();
        assert_eq!(json!(tree_size), case["tree_size"]);
        println!(
            "N4M_HDBSCAN_ROUTE_ROW {}",
            json!({
                "id": case["name"], "labels": actual.labels, "cluster_sizes": cluster_sizes,
                "membership": bits(actual.membership),
                "outlier_scores": bits(actual.outlier_scores), "persistence": bits(actual.persistence),
                "tree_parent": actual.tree.iter().map(|node| node.parent).collect::<Vec<_>>(),
                "tree_size": tree_size,
                "tree_label": actual.tree.iter().map(|node| node.label).collect::<Vec<_>>(),
                "tree_lambda_birth": bits(actual.tree.iter().map(|node| node.lambda_birth)),
                "tree_lambda_death": bits(actual.tree.iter().map(|node| node.lambda_death)),
                "tree_stability": bits(actual.tree.iter().map(|node| node.stability)),
            })
        );
    }
    let options = HdbscanOptions {
        min_cluster_size: 2,
        min_samples: 2,
        selection: HdbscanSelection::ExcessOfMass,
        allow_single_cluster: false,
    };
    let invalid = MatrixRef::row_major(&[0., f64::NAN], 2, 1).unwrap();
    assert!(hdbscan(&ctx, invalid, options).is_err());
    let rows = vec![0.; 2_000_000];
    let oversized = MatrixRef::row_major(&rows, 2_000_000, 1).unwrap();
    assert_eq!(
        hdbscan(&ctx, oversized, options).unwrap_err().kind,
        n4m::ErrorKind::Unsupported
    );
}
