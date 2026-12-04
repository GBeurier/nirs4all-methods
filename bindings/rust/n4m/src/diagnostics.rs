//! Native statistical diagnostics.

use super::*;

/// Adjusted Rand index of two partitions. Class labels may be any signed
/// 64-bit value. Partitions of fewer than two observations yield NaN.
pub fn adjusted_rand_index(
    ctx: &Context,
    labels_a: &[i64],
    labels_b: &[i64],
) -> Result<f64, Error> {
    if labels_a.len() != labels_b.len() {
        return Err(invalid("partitions must cover the same observations"));
    }
    let mut result = 0.0;
    check(
        unsafe {
            n4m_preflight_adjusted_rand_index(
                ctx.ptr(),
                labels_a.as_ptr(),
                labels_b.as_ptr(),
                labels_a.len() as i64,
                &mut result,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(result)
}

/// Benjamini–Hochberg adjustment for one family of hypotheses.
pub fn bh_adjust(ctx: &Context, p_values: &[f64]) -> Result<Vec<f64>, Error> {
    let mut result = vec![0.0; p_values.len()];
    check(
        unsafe {
            n4m_stats_bh_adjust(
                ctx.ptr(),
                p_values.as_ptr(),
                p_values.len() as i64,
                result.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(result)
}

/// Holm adjustment for one family of hypotheses.
pub fn holm_adjust(ctx: &Context, p_values: &[f64]) -> Result<Vec<f64>, Error> {
    let mut result = vec![0.0; p_values.len()];
    check(
        unsafe {
            n4m_preflight_holm_adjust(
                ctx.ptr(),
                p_values.as_ptr(),
                p_values.len() as i64,
                result.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(result)
}

/// Native condensed-tree cluster selection policy.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HdbscanSelection {
    ExcessOfMass = 0,
    Leaf = 1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HdbscanOptions {
    pub min_cluster_size: i64,
    /// Includes the sample itself, as in scikit-learn.
    pub min_samples: i64,
    pub selection: HdbscanSelection,
    pub allow_single_cluster: bool,
}

#[derive(Clone, Debug)]
pub struct HdbscanTreeNode {
    /// Zero-based index of the parent, or -1 for the root.
    pub parent: i64,
    pub size: i64,
    /// Zero-based selected cluster or -1 for an unselected node.
    pub label: i64,
    pub lambda_birth: f64,
    pub lambda_death: f64,
    pub stability: f64,
}

#[derive(Clone, Debug)]
pub struct HdbscanResult {
    /// Sample-order labels. Noise has label -1.
    pub labels: Vec<i64>,
    /// Relative cluster membership strength in sample order.
    pub membership: Vec<f64>,
    /// GLOSH outlier scores. Undefined values retain the native NaN.
    pub outlier_scores: Vec<f64>,
    /// Persistence indexed by the nonnegative cluster label.
    pub persistence: Vec<f64>,
    /// Native condensed tree in parent-before-child order.
    pub tree: Vec<HdbscanTreeNode>,
}

/// Fit Euclidean HDBSCAN through the native owner, including its condensed tree.
pub fn hdbscan(
    ctx: &Context,
    x: MatrixRef<'_>,
    options: HdbscanOptions,
) -> Result<HdbscanResult, Error> {
    let n = x.rows();
    if n < 2 || x.cols() == 0 {
        return Err(invalid("HDBSCAN needs at least two rows and one column"));
    }
    // Before reserving caller-owned output buffers, enforce the native
    // distance-product limit. MatrixRef dimensions already fit i64.
    if (n as u128) * (n as u128) > 2_500_000_000_u128 / (x.cols() as u128) {
        return Err(Error {
            kind: ErrorKind::Unsupported,
            status: 10,
            message: "HDBSCAN exceeds the native distance-product limit".into(),
        });
    }
    let mut labels = vec![0; n];
    let mut membership = vec![0.0; n];
    let mut outlier_scores = vec![0.0; n];
    let mut persistence = vec![0.0; n];
    let mut parent = vec![0; n];
    let mut size = vec![0; n];
    let mut tree_label = vec![0; n];
    let mut birth = vec![0.0; n];
    let mut death = vec![0.0; n];
    let mut stability = vec![0.0; n];
    let (mut n_clusters, mut n_tree_nodes) = (0, 0);
    check(
        unsafe {
            n4m_cluster_hdbscan(
                ctx.ptr(),
                &x.raw(),
                options.min_cluster_size,
                options.min_samples,
                options.selection as i32,
                i32::from(options.allow_single_cluster),
                labels.as_mut_ptr(),
                membership.as_mut_ptr(),
                outlier_scores.as_mut_ptr(),
                &mut n_clusters,
                persistence.as_mut_ptr(),
                &mut n_tree_nodes,
                parent.as_mut_ptr(),
                size.as_mut_ptr(),
                tree_label.as_mut_ptr(),
                birth.as_mut_ptr(),
                death.as_mut_ptr(),
                stability.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    let count = |value, minimum| {
        usize::try_from(value)
            .ok()
            .filter(|count| (minimum..=n).contains(count))
            .ok_or_else(|| corrupt("native HDBSCAN returned an invalid buffer length"))
    };
    persistence.truncate(count(n_clusters, 0)?);
    let tree = (0..count(n_tree_nodes, 1)?)
        .map(|i| HdbscanTreeNode {
            parent: parent[i],
            size: size[i],
            label: tree_label[i],
            lambda_birth: birth[i],
            lambda_death: death[i],
            stability: stability[i],
        })
        .collect();
    Ok(HdbscanResult {
        labels,
        membership,
        outlier_scores,
        persistence,
        tree,
    })
}

/// Overlap between two clusterings. Intersections have the same row-major
/// layout as the Jaccard matrix.
#[derive(Debug)]
pub struct ClusterOverlap {
    pub jaccard: Matrix,
    pub intersections: Vec<i64>,
    pub sizes_a: Vec<i64>,
    pub sizes_b: Vec<i64>,
}

/// Compare clusters indexed from zero. Negative labels are unassigned.
pub fn cluster_jaccard_matrix(
    ctx: &Context,
    labels_a: &[i64],
    labels_b: &[i64],
    n_a: usize,
    n_b: usize,
) -> Result<ClusterOverlap, Error> {
    if labels_a.len() != labels_b.len() {
        return Err(invalid("partitions must cover the same observations"));
    }
    let cells = n_a
        .checked_mul(n_b)
        .filter(|&count| count <= 100_000_000)
        .ok_or_else(|| invalid("cluster overlap exceeds the native limit of 100 million cells"))?;
    let n_a_abi = i64::try_from(n_a).map_err(|_| invalid("cluster count exceeds the ABI range"))?;
    let n_b_abi = i64::try_from(n_b).map_err(|_| invalid("cluster count exceeds the ABI range"))?;
    let mut scores = vec![0.0; cells];
    let mut intersections = vec![0; cells];
    let mut sizes_a = vec![0; n_a];
    let mut sizes_b = vec![0; n_b];
    check(
        unsafe {
            n4m_cluster_jaccard_matrix(
                ctx.ptr(),
                labels_a.as_ptr(),
                labels_b.as_ptr(),
                labels_a.len() as i64,
                n_a_abi,
                n_b_abi,
                scores.as_mut_ptr(),
                intersections.as_mut_ptr(),
                sizes_a.as_mut_ptr(),
                sizes_b.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(ClusterOverlap {
        jaccard: Matrix {
            data: scores,
            rows: n_a,
            cols: n_b,
        },
        intersections,
        sizes_a,
        sizes_b,
    })
}

/// Return zero-based row and column indices for an optimal rectangular assignment.
pub fn linear_sum_assignment(
    ctx: &Context,
    cost: MatrixRef<'_>,
    maximize: bool,
) -> Result<(Vec<i64>, Vec<i64>), Error> {
    let count = cost.rows().min(cost.cols());
    let mut rows = vec![0; count];
    let mut cols = vec![0; count];
    let mut assigned = 0;
    check(
        unsafe {
            n4m_linear_sum_assignment(
                ctx.ptr(),
                &cost.raw(),
                i32::from(maximize),
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                &mut assigned,
            )
        },
        Some(ctx.ptr()),
    )?;
    rows.truncate(assigned as usize);
    cols.truncate(assigned as usize);
    Ok((rows, cols))
}

/// Compute group-wise column means and counts. Every group must have a row.
pub fn group_means(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    n_groups: usize,
) -> Result<(Matrix, Vec<i64>), Error> {
    if groups.len() != x.rows() || n_groups == 0 || n_groups > x.rows() {
        return Err(invalid("expected one code per row and a valid group count"));
    }
    let cells = n_groups
        .checked_mul(x.cols())
        .ok_or_else(|| invalid("group means dimensions overflow"))?;
    let mut means = vec![0.0; cells];
    let mut counts = vec![0; n_groups];
    check(
        unsafe {
            n4m_stats_group_means(
                ctx.ptr(),
                &x.raw(),
                groups.as_ptr(),
                n_groups as i64,
                means.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok((
        Matrix {
            rows: n_groups,
            cols: x.cols(),
            data: means,
        },
        counts,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegressionScores {
    pub rmse: f64,
    pub mae: f64,
    pub r2_significand: f64,
    pub r2_exponent: i32,
}

/// Compute RMSE, MAE and R². R² is its significand times 2 to its exponent.
pub fn regression_scores(
    ctx: &Context,
    actual: &[f64],
    forecast: &[f64],
) -> Result<RegressionScores, Error> {
    if actual.len() != forecast.len() {
        return Err(invalid("actual and forecast lengths must match"));
    }
    let mut scores = [0.0; 4];
    check(
        unsafe {
            n4m_stats_regression_scores(
                ctx.ptr(),
                actual.as_ptr(),
                forecast.as_ptr(),
                actual.len() as i64,
                scores.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(RegressionScores {
        rmse: scores[0],
        mae: scores[1],
        r2_significand: scores[2],
        r2_exponent: scores[3] as i32,
    })
}

#[derive(Debug, Clone, Copy)]
#[repr(i32)]
pub enum CorrelationMethod {
    Pearson = 0,
    Spearman = 1,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelationTest {
    pub coefficient: f64,
    pub distinct_x: i64,
    pub distinct_y: i64,
    pub log10_permutation_bound: f64,
    pub p_value: f64,
    pub exceedances: i64,
    pub permutations_executed: i64,
}

/// Correlate paired observations with optional seeded, unrestricted permutations.
pub fn correlation_test(
    ctx: &Context,
    x: &[f64],
    y: &[f64],
    method: CorrelationMethod,
    permutations: i32,
    seed: u64,
) -> Result<CorrelationTest, Error> {
    if x.len() != y.len() {
        return Err(invalid("expected paired observations"));
    }
    let mut values = [0.0; 5];
    let mut counts = [0; 2];
    check(
        unsafe {
            n4m_stats_correlation_test(
                ctx.ptr(),
                x.as_ptr(),
                y.as_ptr(),
                x.len() as i64,
                method as i32,
                permutations,
                seed,
                values.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(CorrelationTest {
        coefficient: values[0],
        distinct_x: values[1] as i64,
        distinct_y: values[2] as i64,
        log10_permutation_bound: values[3],
        p_value: values[4],
        exceedances: counts[0],
        permutations_executed: counts[1],
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactAssociation {
    pub arrangements: i64,
    pub p_value: f64,
    pub minimum_p_value: f64,
    pub maximum_statistic: f64,
}

/// Enumerate the exact permutation distribution of eta-squared or Cramér's V-squared.
pub fn factor_association_exact(
    ctx: &Context,
    codes: &[i64],
    target: &[f64],
    categorical: bool,
    max_arrangements: i64,
) -> Result<ExactAssociation, Error> {
    if codes.len() != target.len() {
        return Err(invalid("expected one factor code per target"));
    }
    let mut values = [0.0; 4];
    check(
        unsafe {
            n4m_stats_factor_association_exact(
                ctx.ptr(),
                codes.as_ptr(),
                target.as_ptr(),
                codes.len() as i64,
                i32::from(categorical),
                max_arrangements,
                values.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(ExactAssociation {
        arrangements: values[0] as i64,
        p_value: values[1],
        minimum_p_value: values[2],
        maximum_statistic: values[3],
    })
}

/// Compute paired ratios of nonnegative losses to positive baselines.
pub fn normalize_loss(values: &[f64], baselines: &[f64]) -> Result<Vec<f64>, Error> {
    if values.is_empty() || values.len() != baselines.len() {
        return Err(invalid("expected paired nonempty loss vectors"));
    }
    ensure_abi()?;
    let mut output = vec![0.0; values.len()];
    check(
        unsafe {
            n4m_component_normalize_loss_v1(
                values.as_ptr(),
                baselines.as_ptr(),
                values.len() as i64,
                output.as_mut_ptr(),
            )
        },
        None,
    )?;
    Ok(output)
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnergyDistance {
    pub energy: Matrix,
    pub energy_bounds: Matrix,
    pub mean_distances: Matrix,
    pub statistic: f64,
    pub statistic_bound: f64,
    pub log10_permutation_bound: f64,
    pub p_value: f64,
    pub conservative_p_value: f64,
    pub exceedances: i64,
    pub permutations_executed: i64,
    pub undecidable: i64,
}

/// Compare Euclidean distributions with the energy V-statistic and optional permutations.
pub fn energy_distance(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    n_groups: i32,
    permutations: i32,
    seed: u64,
) -> Result<EnergyDistance, Error> {
    if groups.len() != x.rows() || n_groups < 2 || n_groups as usize > x.rows() {
        return Err(invalid("expected one code per row and a valid group count"));
    }
    let n = n_groups as usize;
    let cells = i64::from(n_groups).pow(2);
    if cells > 10_000_000 {
        return Err(invalid(
            "energy distance supports at most ten million group pairs",
        ));
    }
    let new_matrix = || Matrix {
        rows: n,
        cols: n,
        data: vec![0.0; cells as usize],
    };
    let mut energy = new_matrix();
    let mut energy_bounds = new_matrix();
    let mut mean_distances = new_matrix();
    let mut summary = [0.0; 5];
    let mut counts = [0; 3];
    check(
        unsafe {
            n4m_stats_energy_distance(
                ctx.ptr(),
                &x.raw(),
                groups.as_ptr(),
                n_groups,
                permutations,
                seed,
                energy.data.as_mut_ptr(),
                energy_bounds.data.as_mut_ptr(),
                mean_distances.data.as_mut_ptr(),
                summary.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(EnergyDistance {
        energy,
        energy_bounds,
        mean_distances,
        statistic: summary[0],
        statistic_bound: summary[1],
        log10_permutation_bound: summary[2],
        p_value: summary[3],
        conservative_p_value: summary[4],
        exceedances: counts[0],
        permutations_executed: counts[1],
        undecidable: counts[2],
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct PcaMonitor {
    pub eigenvalues: Vec<f64>,
    pub reference_t2: Vec<f64>,
    pub reference_q: Vec<f64>,
    pub monitored_t2: Vec<f64>,
    pub monitored_q: Vec<f64>,
    pub effective_components: i32,
    /// Counts above the tolerance bands for T², Q and either.
    pub above_counts: [i64; 3],
    /// Counts within the tolerance bands for T², Q and either.
    pub undetermined_counts: [i64; 3],
    pub t2_limit: f64,
    pub q_limit: f64,
    pub reference_variance: f64,
    pub monitored_variance: f64,
    pub centroid_distance: f64,
    pub centroid_in_subspace: f64,
    pub centroid_residual: f64,
    pub centroid_t2: f64,
    pub retained_fraction: f64,
    pub tolerance: f64,
    pub condition_number: f64,
    pub q_tolerance_scale: f64,
    pub eigenvalue_resolution: f64,
}

/// Monitor new observations using out-of-fold T² and Q limits from reference rows.
pub fn pca_monitor(
    ctx: &Context,
    reference: MatrixRef<'_>,
    monitored: MatrixRef<'_>,
    max_components: i32,
    n_folds: i32,
    alpha: f64,
) -> Result<PcaMonitor, Error> {
    if max_components < 1 || max_components as usize > reference.cols() {
        return Err(invalid(
            "expected a positive component count within the reference width",
        ));
    }
    let mut eigenvalues = vec![0.0; max_components as usize];
    let mut reference_t2 = vec![0.0; reference.rows()];
    let mut reference_q = vec![0.0; reference.rows()];
    let mut monitored_t2 = vec![0.0; monitored.rows()];
    let mut monitored_q = vec![0.0; monitored.rows()];
    let mut effective_components = 0;
    let mut counts = [0; 6];
    let mut summary = [0.0; 13];
    check(
        unsafe {
            n4m_stats_pca_monitor(
                ctx.ptr(),
                &reference.raw(),
                &monitored.raw(),
                max_components,
                n_folds,
                alpha,
                eigenvalues.as_mut_ptr(),
                reference_t2.as_mut_ptr(),
                reference_q.as_mut_ptr(),
                monitored_t2.as_mut_ptr(),
                monitored_q.as_mut_ptr(),
                &mut effective_components,
                counts.as_mut_ptr(),
                summary.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(PcaMonitor {
        eigenvalues,
        reference_t2,
        reference_q,
        monitored_t2,
        monitored_q,
        effective_components,
        above_counts: [counts[0], counts[1], counts[2]],
        undetermined_counts: [counts[3], counts[4], counts[5]],
        t2_limit: summary[0],
        q_limit: summary[1],
        reference_variance: summary[2],
        monitored_variance: summary[3],
        centroid_distance: summary[4],
        centroid_in_subspace: summary[5],
        centroid_residual: summary[6],
        centroid_t2: summary[7],
        retained_fraction: summary[8],
        tolerance: summary[9],
        condition_number: summary[10],
        q_tolerance_scale: summary[11],
        eigenvalue_resolution: summary[12],
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct Permdisp {
    pub distances: Vec<f64>,
    pub group_mean_distances: Vec<f64>,
    pub f: f64,
    pub df_between: i64,
    pub df_within: i64,
    pub log10_permutation_bound: f64,
    pub p_value: f64,
    pub resolution_ratio: f64,
    pub numerically_unresolved: Option<bool>,
    pub exceedances: i64,
    pub permutations_executed: i64,
    pub distance_exponent: i32,
}

/// Compare group dispersions with centroid distances and optional residual permutations.
/// Distances share the scale factor 2^distance_exponent.
pub fn permdisp(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    permutations: i32,
    seed: u64,
) -> Result<Permdisp, Error> {
    if groups.len() != x.rows() || x.rows() < 2 {
        return Err(invalid(
            "expected at least two rows and one group code per row",
        ));
    }
    let mut distances = vec![0.0; x.rows()];
    let mut group_mean_distances = vec![0.0; x.rows()];
    let mut summary = [0.0; 8];
    let mut counts = [0; 2];
    let mut distance_exponent = 0;
    check(
        unsafe {
            n4m_stats_permdisp(
                ctx.ptr(),
                &x.raw(),
                groups.as_ptr(),
                permutations,
                seed,
                distances.as_mut_ptr(),
                group_mean_distances.as_mut_ptr(),
                summary.as_mut_ptr(),
                counts.as_mut_ptr(),
                &mut distance_exponent,
            )
        },
        Some(ctx.ptr()),
    )?;
    group_mean_distances.truncate(summary[3] as usize);
    Ok(Permdisp {
        distances,
        group_mean_distances,
        f: summary[0],
        df_between: summary[1] as i64,
        df_within: summary[2] as i64,
        log10_permutation_bound: summary[4],
        p_value: summary[5],
        resolution_ratio: summary[6],
        numerically_unresolved: (!summary[7].is_nan()).then_some(summary[7] == 1.0),
        exceedances: counts[0],
        permutations_executed: counts[1],
        distance_exponent,
    })
}

/// Optional restriction or reduced model for a Euclidean PERMANOVA term.
#[derive(Debug, Clone, Copy)]
pub enum PermanovaAdjustment<'a> {
    Unrestricted,
    Strata(&'a [i64]),
    /// Row-major observation-by-factor codes for the Freedman–Lane reduced model.
    Conditions {
        codes: &'a [i64],
        factors: i32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Permanova {
    pub ss_total: f64,
    pub ss_covariates: f64,
    pub ss_term: f64,
    pub ss_residual: f64,
    pub r_squared: f64,
    pub partial_r_squared: f64,
    pub pseudo_f: f64,
    pub df_term: i64,
    pub df_residual: i64,
    pub n_strata: Option<i64>,
    pub n_term_levels: Option<i64>,
    pub reduced_rank: Option<i64>,
    pub log10_permutation_bound: f64,
    pub p_value: f64,
    pub resolution_ratio: f64,
    pub numerically_unresolved: Option<bool>,
    pub exceedances: i64,
    pub permutations_executed: i64,
    /// Multiply sums of squares by 2 raised to this exponent for the original units.
    pub ss_exponent: i32,
}

/// Test one categorical term with Euclidean PERMANOVA and optional permutations.
pub fn permanova(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    adjustment: PermanovaAdjustment<'_>,
    permutations: i32,
    seed: u64,
) -> Result<Permanova, Error> {
    if groups.len() != x.rows() || x.rows() < 2 {
        return Err(invalid(
            "expected at least two rows and one term code per row",
        ));
    }
    let raw = x.raw();
    let mut summary = [0.0; 15];
    let mut counts = [0; 2];
    let mut ss_exponent = 0;
    let (status, dimensions, offset) = match adjustment {
        PermanovaAdjustment::Conditions { codes, factors } => {
            if factors < 0 || x.rows().checked_mul(factors as usize) != Some(codes.len()) {
                return Err(invalid("expected one condition code per row and factor"));
            }
            let conditions = if codes.is_empty() {
                ptr::null()
            } else {
                codes.as_ptr()
            };
            let status = unsafe {
                n4m_stats_permanova_freedman_lane(
                    ctx.ptr(),
                    &raw,
                    groups.as_ptr(),
                    conditions,
                    factors,
                    permutations,
                    seed,
                    summary.as_mut_ptr(),
                    counts.as_mut_ptr(),
                    &mut ss_exponent,
                )
            };
            (status, (None, None, Some(summary[9] as i64)), 10)
        }
        restricted => {
            let strata = match restricted {
                PermanovaAdjustment::Strata(codes) if codes.len() != x.rows() => {
                    return Err(invalid("expected one stratum code per row"));
                }
                PermanovaAdjustment::Strata(codes) => codes.as_ptr(),
                _ => ptr::null(),
            };
            let status = unsafe {
                n4m_stats_permanova(
                    ctx.ptr(),
                    &raw,
                    groups.as_ptr(),
                    strata,
                    permutations,
                    seed,
                    summary.as_mut_ptr(),
                    counts.as_mut_ptr(),
                    &mut ss_exponent,
                )
            };
            (
                status,
                (Some(summary[10] as i64), Some(summary[9] as i64), None),
                11,
            )
        }
    };
    check(status, Some(ctx.ptr()))?;
    let unresolved = summary[offset + 3];
    Ok(Permanova {
        ss_total: summary[0],
        ss_covariates: summary[1],
        ss_term: summary[2],
        ss_residual: summary[3],
        r_squared: summary[4],
        partial_r_squared: summary[5],
        pseudo_f: summary[6],
        df_term: summary[7] as i64,
        df_residual: summary[8] as i64,
        n_strata: dimensions.0,
        n_term_levels: dimensions.1,
        reduced_rank: dimensions.2,
        log10_permutation_bound: summary[offset],
        p_value: summary[offset + 1],
        resolution_ratio: summary[offset + 2],
        numerically_unresolved: (!unresolved.is_nan()).then_some(unresolved == 1.0),
        exceedances: counts[0],
        permutations_executed: counts[1],
        ss_exponent,
    })
}

/// Per-feature REML estimates and their native diagnostic statuses.
#[derive(Clone, Debug)]
pub struct VarianceComponents {
    /// Between variance, within variance, ICC, log-likelihood, group count,
    /// observation count, candidate count and bisection iteration count.
    pub estimates: Vec<[f64; 8]>,
    /// Native per-feature status codes from `n4m_stats_variance_components_reml`.
    pub band_status: Vec<i32>,
}

/// Confidence and cluster-bootstrap options for one-way random effects.
#[derive(Clone, Copy, Debug)]
pub struct VarianceIntervalOptions<'a> {
    /// Optional cluster codes, one per observation. Groups may not span clusters.
    pub clusters: Option<&'a [i64]>,
    pub confidence: f64,
    /// Zero skips the bootstrap.
    pub bootstrap_draws: i32,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct VarianceComponentIntervals {
    /// Lower and upper bounds for exact within-group SD, balanced ANOVA ICC,
    /// bootstrap within-group SD and bootstrap REML ICC, in that order.
    pub bounds: Vec<[f64; 8]>,
    pub valid_replicates: Vec<i64>,
}

fn variance_inputs(x: MatrixRef<'_>, groups: &[i64], mask: Option<&[u8]>) -> Result<(), Error> {
    if groups.len() != x.rows()
        || mask.is_some_and(|mask| x.rows().checked_mul(x.cols()) != Some(mask.len()))
    {
        return Err(invalid(
            "expected a group code per row and a row-major validity mask matching X",
        ));
    }
    Ok(())
}

/// Fit one-way REML per feature. Nonzero row-major mask bytes mark valid cells.
pub fn variance_components(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    mask: Option<&[u8]>,
) -> Result<VarianceComponents, Error> {
    variance_inputs(x, groups, mask)?;
    let raw = x.raw();
    let mut estimates = vec![[0.0; 8]; x.cols()];
    let mut band_status = vec![0; x.cols()];
    check(
        unsafe {
            n4m_stats_variance_components_reml(
                ctx.ptr(),
                &raw,
                groups.as_ptr(),
                mask.map_or(ptr::null(), |mask| mask.as_ptr()),
                estimates.as_mut_ptr().cast(),
                band_status.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(VarianceComponents {
        estimates,
        band_status,
    })
}

/// Compute exact and optional cluster-bootstrap intervals per feature.
pub fn variance_component_intervals(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    mask: Option<&[u8]>,
    options: VarianceIntervalOptions<'_>,
) -> Result<VarianceComponentIntervals, Error> {
    variance_inputs(x, groups, mask)?;
    if options
        .clusters
        .is_some_and(|clusters| clusters.len() != x.rows())
    {
        return Err(invalid("expected a cluster code per row"));
    }
    let raw = x.raw();
    let mut bounds = vec![[0.0; 8]; x.cols()];
    let mut valid_replicates = vec![0; x.cols()];
    check(
        unsafe {
            n4m_stats_variance_components_intervals(
                ctx.ptr(),
                &raw,
                groups.as_ptr(),
                options
                    .clusters
                    .map_or(ptr::null(), |clusters| clusters.as_ptr()),
                mask.map_or(ptr::null(), |mask| mask.as_ptr()),
                options.confidence,
                options.bootstrap_draws,
                options.seed,
                bounds.as_mut_ptr().cast(),
                valid_replicates.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(VarianceComponentIntervals {
        bounds,
        valid_replicates,
    })
}
