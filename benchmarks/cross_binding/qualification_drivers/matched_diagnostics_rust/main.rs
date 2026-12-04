//! Matched diagnostic host route through the public n4m Rust API.
//!
//! Reads the host case file written by `run_matched_diagnostic_hosts.py`,
//! calls the public `n4m::diagnostics` functions and prints each result as
//! IEEE-754 binary64 bit patterns. It contains no numerical code.
use std::{env, fs};

use n4m::{decomposition, diagnostics, filters, ranking, Context, MatrixRef};
use serde_json::Value;

fn hex_f64(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("hex string"), 16).expect("hex"))
}

fn hex_i64(value: &Value) -> i64 {
    u64::from_str_radix(value.as_str().expect("hex string"), 16).expect("hex") as i64
}

fn doubles(case: &Value, key: &str) -> Vec<f64> {
    case[key].as_array().expect(key).iter().map(hex_f64).collect()
}

fn labels(case: &Value, key: &str) -> Vec<i64> {
    case[key].as_array().expect(key).iter().map(hex_i64).collect()
}

fn count(case: &Value, key: &str) -> usize {
    case[key].as_u64().expect(key) as usize
}

/// The API reports undefined statistics as `None`; the shared layout holds them as NaN.
fn missing(value: Option<f64>) -> f64 {
    value.unwrap_or(f64::NAN)
}

fn emit(id: &str, rows: usize, cols: usize, values: &[f64]) {
    assert_eq!(rows * cols, values.len(), "{id}: inconsistent output shape");
    let bits: Vec<String> = values.iter().map(|v| format!("{:016x}", v.to_bits())).collect();
    println!("N4M_MATCHED\t{id}\t{rows}\t{cols}\t{}", bits.join(","));
}

fn run(ctx: &Context, case: &Value) -> Result<(usize, usize, Vec<f64>), n4m::Error> {
    let method = case["method"].as_str().unwrap();
    let matrix = || {
        let x = &case["x"];
        (doubles(x, "data"), count(x, "rows"), count(x, "cols"))
    };
    match method {
        "diagnostics.adjusted_rand_index" => {
            let score = diagnostics::adjusted_rand_index(
                ctx,
                &labels(case, "labels_a"),
                &labels(case, "labels_b"),
            )?;
            Ok((1, 1, vec![score]))
        }
        "diagnostics.bh_adjust" | "diagnostics.holm_adjust" => {
            // The p-values are the single column of X.
            let (p, rows, _) = matrix();
            let adjusted = if method == "diagnostics.bh_adjust" {
                diagnostics::bh_adjust(ctx, &p)?
            } else {
                diagnostics::holm_adjust(ctx, &p)?
            };
            Ok((rows, 1, adjusted))
        }
        "diagnostics.cluster_jaccard_matrix" => {
            let overlap = diagnostics::cluster_jaccard_matrix(
                ctx,
                &labels(case, "labels_a"),
                &labels(case, "labels_b"),
                count(case, "clusters_a"),
                count(case, "clusters_b"),
            )?;
            let mut values: Vec<f64> = overlap
                .jaccard
                .data
                .iter()
                .map(|v| if v.is_nan() { -1.0 } else { *v })
                .collect();
            values.extend(overlap.intersections.iter().map(|v| *v as f64));
            values.extend(overlap.sizes_a.iter().map(|v| *v as f64));
            values.extend(overlap.sizes_b.iter().map(|v| *v as f64));
            Ok((1, values.len(), values))
        }
        "diagnostics.group_means" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let codes = labels(case, "codes");
            let groups = count(case, "n_groups");
            let (means, counts) = diagnostics::group_means(ctx, x, &codes, groups)?;
            let mut values = Vec::with_capacity(groups * (cols + 1));
            for g in 0..groups {
                values.extend_from_slice(&means.data[g * cols..(g + 1) * cols]);
                values.push(counts[g] as f64);
            }
            Ok((groups, cols + 1, values))
        }
        "diagnostics.linear_sum_assignment" => {
            let (data, rows, cols) = matrix();
            let cost = MatrixRef::row_major(&data, rows, cols)?;
            let maximize = case["maximize"].as_bool().unwrap();
            let (r, c) = diagnostics::linear_sum_assignment(ctx, cost, maximize)?;
            let values = r.iter().zip(&c).flat_map(|(a, b)| [*a as f64, *b as f64]).collect();
            Ok((r.len(), 2, values))
        }
        "diagnostics.regression_scores" => {
            let (actual, _, _) = matrix();
            let s = diagnostics::regression_scores(ctx, &actual, &doubles(case, "target"))?;
            Ok((1, 4, vec![s.rmse, s.mae, s.r2_significand, f64::from(s.r2_exponent)]))
        }
        "diagnostics.factor_association_exact" => {
            let r = diagnostics::factor_association_exact(
                ctx,
                &labels(case, "groups"),
                &doubles(case, "target"),
                case["categorical"].as_bool().unwrap(),
                case["max_arrangements"].as_i64().unwrap(),
            )?;
            Ok((1, 4, vec![r.arrangements as f64, r.p_value, r.minimum_p_value, r.maximum_statistic]))
        }
        "diagnostics.correlation_test" => {
            let (x, _, _) = matrix();
            let kind = match case["correlation"].as_str().unwrap() {
                "pearson" => diagnostics::CorrelationMethod::Pearson,
                _ => diagnostics::CorrelationMethod::Spearman,
            };
            let seed = u64::from_str_radix(case["seed_hex"].as_str().unwrap(), 16).unwrap();
            let permutations = case["permutations"].as_i64().unwrap() as i32;
            let r = diagnostics::correlation_test(ctx, &x, &doubles(case, "target"), kind, permutations, seed)?;
            Ok((1, 7, vec![
                r.coefficient,
                r.distinct_x as f64,
                r.distinct_y as f64,
                r.log10_permutation_bound,
                r.p_value,
                r.exceedances as f64,
                r.permutations_executed as f64,
            ]))
        }
        "diagnostics.energy_distance" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let r = diagnostics::energy_distance(
                ctx,
                x,
                &labels(case, "codes"),
                case["n_groups"].as_i64().unwrap() as i32,
                case["permutations"].as_i64().unwrap() as i32,
                u64::from_str_radix(case["seed_hex"].as_str().unwrap(), 16).unwrap(),
            )?;
            let mut values = r.energy.data.clone();
            values.extend_from_slice(&r.mean_distances.data);
            values.extend([
                r.statistic,
                r.log10_permutation_bound,
                r.p_value,
                r.exceedances as f64,
                r.permutations_executed as f64,
            ]);
            Ok((1, values.len(), values))
        }
        "diagnostics.permdisp" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let r = diagnostics::permdisp(
                ctx,
                x,
                &labels(case, "codes"),
                case["permutations"].as_i64().unwrap() as i32,
                u64::from_str_radix(case["seed_hex"].as_str().unwrap(), 16).unwrap(),
            )?;
            // Distances are reported as value times 2^distance_exponent.
            let scale = 2f64.powi(r.distance_exponent);
            let mut values: Vec<f64> = r.distances.iter().map(|v| v * scale).collect();
            values.extend(r.group_mean_distances.iter().map(|v| v * scale));
            values.extend([
                r.f,
                r.df_between as f64,
                r.df_within as f64,
                r.group_mean_distances.len() as f64,
                r.log10_permutation_bound,
                r.p_value,
                r.exceedances as f64,
                r.permutations_executed as f64,
            ]);
            Ok((1, values.len(), values))
        }
        "diagnostics.permanova" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let strata = labels(case, "strata");
            let scheme = case["scheme"].as_str().unwrap();
            let adjustment = match scheme {
                "unrestricted" => diagnostics::PermanovaAdjustment::Unrestricted,
                "stratified" => diagnostics::PermanovaAdjustment::Strata(&strata),
                _ => diagnostics::PermanovaAdjustment::Conditions { codes: &strata, factors: 1 },
            };
            let r = diagnostics::permanova(
                ctx,
                x,
                &labels(case, "codes"),
                adjustment,
                case["permutations"].as_i64().unwrap() as i32,
                u64::from_str_radix(case["seed_hex"].as_str().unwrap(), 16).unwrap(),
            )?;
            // Sums of squares are reported as value times 2^ss_exponent.
            let scale = 2f64.powi(r.ss_exponent);
            let mut values: Vec<f64> = [r.ss_total, r.ss_covariates, r.ss_term, r.ss_residual]
                .iter()
                .map(|v| v * scale)
                .collect();
            values.extend([r.pseudo_f, r.df_term as f64, r.df_residual as f64]);
            match r.reduced_rank {
                Some(rank) => values.push(rank as f64),
                None => values.extend([r.n_term_levels.unwrap() as f64, r.n_strata.unwrap() as f64]),
            }
            values.extend([
                r.log10_permutation_bound,
                r.p_value,
                r.exceedances as f64,
                r.permutations_executed as f64,
            ]);
            Ok((1, values.len(), values))
        }
        "diagnostics.pca_monitor" => {
            let (data, rows, cols) = matrix();
            let reference = MatrixRef::row_major(&data, rows, cols)?;
            let m = &case["monitored"];
            let (mdata, mrows, mcols) = (doubles(m, "data"), count(m, "rows"), count(m, "cols"));
            let monitored = MatrixRef::row_major(&mdata, mrows, mcols)?;
            let r = diagnostics::pca_monitor(
                ctx,
                reference,
                monitored,
                case["max_components"].as_i64().unwrap() as i32,
                case["n_folds"].as_i64().unwrap() as i32,
                hex_f64(&case["alpha"][0]),
            )?;
            let mut values = r.eigenvalues.clone();
            for part in [&r.reference_t2, &r.reference_q, &r.monitored_t2, &r.monitored_q] {
                values.extend_from_slice(part);
            }
            values.extend([r.t2_limit, r.q_limit, r.reference_variance, r.monitored_variance, r.centroid_distance]);
            values.extend(r.above_counts.iter().map(|v| *v as f64));
            values.extend(r.undetermined_counts.iter().map(|v| *v as f64));
            values.push(f64::from(r.effective_components));
            Ok((1, values.len(), values))
        }
        "diagnostics.variance_components" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let groups = labels(case, "groups");
            let fit = diagnostics::variance_components(ctx, x, &groups, None)?;
            let options = diagnostics::VarianceIntervalOptions {
                clusters: None,
                confidence: 0.95,
                bootstrap_draws: 0,
                seed: 0,
            };
            let intervals = diagnostics::variance_component_intervals(ctx, x, &groups, None, options)?;
            // Per feature: between, within, ICC, exact within-SD lower and upper bounds.
            let values = fit
                .estimates
                .iter()
                .zip(&intervals.bounds)
                .flat_map(|(e, b)| [e[0], e[1], e[2], b[0], b[1]])
                .collect();
            Ok((cols, 5, values))
        }
        "diagnostics.explain.linear_shap" => {
            let (data, rows, cols) = matrix();
            let x = MatrixRef::row_major(&data, rows, cols)?;
            let c = &case["coefficients"];
            let (cdata, crows, ccols) = (doubles(c, "data"), count(c, "rows"), count(c, "cols"));
            let coefficients = MatrixRef::row_major(&cdata, crows, ccols)?;
            let groups = labels(case, "feature_group");
            let grouping = (!groups.is_empty()).then(|| (groups.as_slice(), count(case, "n_groups")));
            let intercept = doubles(case, "intercept");
            let r = n4m::explain::linear_shap(
                ctx,
                x,
                coefficients,
                &doubles(case, "reference"),
                Some(&intercept),
                grouping,
            )?;
            // Attributions are [row][group][output]; expected and predictions are row-major.
            let mut values = r.attributions.clone();
            values.extend_from_slice(&r.expected.data);
            values.extend_from_slice(&r.predictions.data);
            Ok((1, values.len(), values))
        }
        "model_selection.ranking" => {
            // Average rank over complete blocks: mean rank per candidate, Friedman statistic and p-value.
            let (data, rows, cols) = matrix();
            let options = ranking::RankingOptions::new(ranking::RankingMethod::AverageRank)?;
            let r = ranking::rank(MatrixRef::row_major(&data, rows, cols)?, &vec![1; rows * cols], &options)?;
            let mut values: Vec<f64> = r.candidates.iter().map(|c| missing(c.mean_rank)).collect();
            values.extend([missing(r.friedman_statistic), missing(r.friedman_p_value)]);
            Ok((1, values.len(), values))
        }
        "model_selection.relative_gain" => {
            // Columns: baseline loss, candidate loss, sampling variance.
            let (data, rows, _) = matrix();
            let column = |j: usize| -> Vec<f64> { (0..rows).map(|i| data[i * 3 + j]).collect() };
            let r = ranking::paired_relative_gain(&column(0), &column(1), &vec![1; rows], Some(&column(2)))?;
            Ok((1, 8, vec![
                r.n as f64,
                missing(r.mean_gain),
                missing(r.sample_sd),
                missing(r.pooled_gain),
                missing(r.standard_error),
                missing(r.tau_squared),
                missing(r.q),
                missing(r.i_squared),
            ]))
        }
        "filters.composite" => {
            let (data, rows, cols) = matrix();
            let q = &case["x_eval"];
            let (qdata, qrows, qcols) = (doubles(q, "data"), count(q, "rows"), count(q, "cols"));
            let mode = if case["mode"] == "all" { filters::Exclude::All } else { filters::Exclude::Any };
            let specs = [
                filters::FilterSpec::Leverage(filters::LeverageOptions {
                    absolute_threshold: Some(hex_f64(&case["absolute_threshold"])),
                    ..Default::default()
                }),
                filters::FilterSpec::Quality(filters::QualityOptions {
                    max_nan_ratio: hex_f64(&case["max_nan_ratio"]),
                    max_zero_ratio: hex_f64(&case["max_zero_ratio"]),
                    min_variance: hex_f64(&case["min_variance"]),
                    max_value: Some(hex_f64(&case["max_value"])),
                    min_value: Some(hex_f64(&case["min_value"])),
                    check_inf: true,
                }),
            ];
            let filter = filters::CompositeFilter::fit(mode, &specs, MatrixRef::row_major(&data, rows, cols)?)?;
            let (keep, stats) = filter.apply(MatrixRef::row_major(&qdata, qrows, qcols)?)?;
            let kept = keep.iter().filter(|k| **k).count();
            assert!(stats.n_samples as usize == keep.len() && stats.n_kept as usize == kept);
            Ok((keep.len(), 1, keep.iter().map(|k| f64::from(u8::from(*k))).collect()))
        }
        "preprocessing.feature_selection.spectral_encoding" => {
            let (data, rows, cols) = matrix();
            let q = &case["x_eval"];
            let (qdata, qrows, qcols) = (doubles(q, "data"), count(q, "rows"), count(q, "cols"));
            let kind = if case["kind"] == 0 {
                decomposition::SpectralEncodingKind::Lvse
            } else {
                decomposition::SpectralEncodingKind::Gcu
            };
            let options = decomposition::SpectralEncodingOptions {
                width: case["width"].as_i64().unwrap() as i32,
                rank: case["rank"].as_i64().unwrap() as i32,
                iterations: case["max_iter"].as_i64().unwrap() as i32,
                tolerance: hex_f64(&case["tol"]),
                ..decomposition::SpectralEncodingOptions::new(kind)
            };
            let mut encoder = decomposition::SpectralEncoder::new(options)?;
            encoder.fit(MatrixRef::row_major(&data, rows, cols)?)?;
            let z = encoder.transform(MatrixRef::row_major(&qdata, qrows, qcols)?)?;
            Ok((z.rows, z.cols, z.data))
        }
        "model_selection.normalize_loss" => {
            let ratios =
                diagnostics::normalize_loss(&doubles(case, "values"), &doubles(case, "baselines"))?;
            Ok((ratios.len(), 1, ratios))
        }
        other => panic!("no matched host profile for {other}"),
    }
}

fn main() {
    let route = if cfg!(feature = "dynamic") { "rust_dynamic" } else { "rust_linked" };
    let path = env::args().nth(1).expect("usage: qualify-matched-diagnostics-rust CASES.json");
    let spec: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let ctx = Context::new().expect("n4m context");
    for case in spec["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        match run(&ctx, case) {
            Ok((rows, cols, values)) => emit(id, rows, cols, &values),
            Err(error) => println!("N4M_REFUSED\t{id}\t{}", format!("{error}").replace(['\t', '\n'], " ")),
        }
    }
    // Report the libn4m image this process mapped, for the collector's identity check.
    let maps = fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut loaded: Vec<&str> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|p| p.contains("libn4m"))
        .collect();
    loaded.dedup();
    println!("N4M_MATCHED_RUNTIME\t{route}\t{}", loaded.join(","));
}
