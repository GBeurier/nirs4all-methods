//! Native methods for dataset qualification.

use super::{check, decomposition::output_matrix, invalid, Context, Error, Matrix, MatrixRef};
use super::{n4m_preflight_pca_compute_resolved, n4m_preflight_summary_compute};

#[derive(Clone, Debug)]
pub struct ResolvedPca {
    pub scores: Matrix,
    /// The loading vectors occupy rows.
    pub loadings: Matrix,
    pub eigenvalues: Vec<f64>,
    /// Sum and sum of squares over the full covariance spectrum.
    pub full_moments: [f64; 2],
    pub resolution: f64,
    pub unresolved: Vec<bool>,
}

/// Compute resolved spectral PCA on a possibly strided observation matrix.
pub fn pca(ctx: &Context, input: MatrixRef<'_>, components: i32) -> Result<ResolvedPca, Error> {
    let k = usize::try_from(components).map_err(|_| invalid("invalid PCA component count"))?;
    if input.rows < 2 || k == 0 || k > input.rows.min(input.cols) {
        return Err(invalid("invalid PCA component count"));
    }
    let (scores, score_view) = output_matrix(input.rows, k)?;
    let (loadings, loading_view) = output_matrix(k, input.cols)?;
    let mut eigenvalues = vec![0.0; k];
    let mut unresolved = vec![0; k];
    let mut full_moments = [0.0; 2];
    let mut resolution = 0.0;
    check(
        unsafe {
            n4m_preflight_pca_compute_resolved(
                ctx.ptr(),
                &input.raw(),
                components,
                &score_view,
                &loading_view,
                eigenvalues.as_mut_ptr(),
                full_moments.as_mut_ptr(),
                &mut resolution,
                unresolved.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(ResolvedPca {
        scores,
        loadings,
        eigenvalues,
        full_moments,
        resolution,
        unresolved: unresolved.into_iter().map(|value| value != 0).collect(),
    })
}

/// Count, min, max, mean, sample SD and type-7 quartiles Q1, median and Q3.
/// Zero mask bytes exclude observations.
pub fn summary(
    ctx: &Context,
    values: &[f64],
    valid_mask: Option<&[u8]>,
) -> Result<[f64; 8], Error> {
    if valid_mask.is_some_and(|mask| mask.len() != values.len()) {
        return Err(invalid("summary mask length mismatch"));
    }
    let mut result = [0.0; 8];
    check(
        unsafe {
            n4m_preflight_summary_compute(
                ctx.ptr(),
                values.as_ptr(),
                valid_mask.map_or(std::ptr::null(), <[u8]>::as_ptr),
                values.len() as i64,
                result.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct Repeatability {
    pub pooled_sd: Vec<f64>,
    pub icc: Vec<f64>,
    pub n_complete_groups: Vec<i64>,
    /// 0 computed, 1 insufficient, 2 unbalanced and 3 zero total variance.
    pub band_status: Vec<i32>,
}

fn matrix_mask(input: MatrixRef<'_>, mask: Option<&[u8]>) -> Result<*const u8, Error> {
    match mask {
        Some(mask) if input.rows.checked_mul(input.cols) == Some(mask.len()) => Ok(mask.as_ptr()),
        Some(_) => Err(invalid("row-major mask size does not match the matrix")),
        None => Ok(std::ptr::null()),
    }
}

/// Pooled within-group SD and balanced ICC(1,1) by feature.
/// An optional row-major mask may exclude individual observations.
pub fn repeatability(
    ctx: &Context,
    x: MatrixRef<'_>,
    groups: &[i64],
    mask: Option<&[u8]>,
) -> Result<Repeatability, Error> {
    if groups.len() != x.rows {
        return Err(invalid("expected one group per observation"));
    }
    let mask = matrix_mask(x, mask)?;
    let mut result = Repeatability {
        pooled_sd: vec![0.0; x.cols],
        icc: vec![0.0; x.cols],
        n_complete_groups: vec![0; x.cols],
        band_status: vec![0; x.cols],
    };
    check(
        unsafe {
            super::n4m_preflight_repeatability_compute(
                ctx.ptr(),
                &x.raw(),
                groups.as_ptr(),
                mask,
                result.pooled_sd.as_mut_ptr(),
                result.icc.as_mut_ptr(),
                result.n_complete_groups.as_mut_ptr(),
                result.band_status.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct NoiseProxy {
    pub band_noise: Vec<f64>,
    pub band_counts: Vec<i64>,
    pub pooled: f64,
    pub gain: f64,
}

/// Savitzky-Golay residual noise proxy, excluding edges and masked windows.
pub fn noise_proxy(
    ctx: &Context,
    x: MatrixRef<'_>,
    window: i32,
    polyorder: i32,
    mask: Option<&[u8]>,
) -> Result<NoiseProxy, Error> {
    let mask = matrix_mask(x, mask)?;
    let mut band_noise = vec![0.0; x.cols];
    let mut band_counts = vec![0; x.cols];
    let mut summary = [0.0; 2];
    check(
        unsafe {
            super::n4m_preflight_noise_proxy_compute(
                ctx.ptr(),
                &x.raw(),
                mask,
                window,
                polyorder,
                band_noise.as_mut_ptr(),
                band_counts.as_mut_ptr(),
                summary.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    let [pooled, gain] = summary;
    Ok(NoiseProxy {
        band_noise,
        band_counts,
        pooled,
        gain,
    })
}

#[derive(Clone, Debug)]
pub struct Snv {
    pub matrix: Matrix,
    pub error_bounds: Vec<f64>,
}

/// Standardize each row by population SD, optionally averaging by group.
/// Group codes must be dense and zero-based, with every group represented.
pub fn snv(ctx: &Context, x: MatrixRef<'_>, groups: Option<(&[i64], usize)>) -> Result<Snv, Error> {
    let (codes, count) = match groups {
        Some((codes, count)) if codes.len() == x.rows && count > 0 && count <= x.rows => {
            (codes.as_ptr(), count)
        }
        Some(_) => return Err(invalid("invalid SNV group dimensions")),
        None => (std::ptr::null(), x.rows),
    };
    let (matrix, output) = output_matrix(count, x.cols)?;
    let mut error_bounds = vec![0.0; count];
    check(
        unsafe {
            super::n4m_preflight_snv_compute(
                ctx.ptr(),
                &x.raw(),
                codes,
                count as i64,
                &output,
                error_bounds.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(Snv {
        matrix,
        error_bounds,
    })
}

#[derive(Clone, Debug)]
pub struct Neighbors {
    /// Row-major zero-based indices, with -1 for unavailable slots.
    pub indices: Vec<i64>,
    pub distances: Matrix,
}

fn groups_for(rows: usize, groups: Option<&[i64]>) -> Result<*const i64, Error> {
    match groups {
        Some(groups) if groups.len() == rows => Ok(groups.as_ptr()),
        Some(_) => Err(invalid("expected one group per observation")),
        None => Ok(std::ptr::null()),
    }
}

/// Euclidean neighbors with ascending distance then ascending reference index.
pub fn nearest_neighbors(
    ctx: &Context,
    query: MatrixRef<'_>,
    reference: MatrixRef<'_>,
    k: i32,
    groups: Option<(&[i64], &[i64])>,
) -> Result<Neighbors, Error> {
    let count = usize::try_from(k).map_err(|_| invalid("invalid neighbor count"))?;
    if count == 0 || query.cols != reference.cols || query.rows == 0 || reference.rows == 0 {
        return Err(invalid("invalid neighbor dimensions"));
    }
    let (query_groups, reference_groups) = groups.unzip();
    let q_ids = groups_for(query.rows, query_groups)?;
    let r_ids = groups_for(reference.rows, reference_groups)?;
    let (mut distances, _) = output_matrix(query.rows, count)?;
    let mut indices = vec![0; distances.data.len()];
    check(
        unsafe {
            super::n4m_preflight_nearest_neighbors(
                ctx.ptr(),
                &query.raw(),
                &reference.raw(),
                q_ids,
                r_ids,
                k,
                indices.as_mut_ptr(),
                distances.data.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(Neighbors { indices, distances })
}

#[derive(Clone, Copy, Debug)]
pub struct LocalContrast {
    pub contrast: f64,
    pub fraction_rows_with_neighbors: f64,
    pub observed_same_class_fraction: f64,
    pub expected_same_class_fraction: f64,
}

/// Contrast with an observation-by-slot table of row-major zero-based indices.
pub fn local_contrast(
    ctx: &Context,
    targets: &[f64],
    neighbors: &[i64],
    k: i32,
    groups: Option<&[i64]>,
    categorical: bool,
) -> Result<LocalContrast, Error> {
    let count = usize::try_from(k).map_err(|_| invalid("invalid neighbor count"))?;
    if count == 0 || targets.len().checked_mul(count) != Some(neighbors.len()) {
        return Err(invalid("invalid neighbor dimensions"));
    }
    let ids = groups_for(targets.len(), groups)?;
    let mut out = [0.0; 4];
    check(
        unsafe {
            super::n4m_preflight_local_contrast(
                ctx.ptr(),
                targets.as_ptr(),
                neighbors.as_ptr(),
                ids,
                targets.len() as i64,
                k,
                i32::from(categorical),
                out.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    let [contrast, fraction_rows_with_neighbors, observed_same_class_fraction, expected_same_class_fraction] =
        out;
    Ok(LocalContrast {
        contrast,
        fraction_rows_with_neighbors,
        observed_same_class_fraction,
        expected_same_class_fraction,
    })
}

#[derive(Clone, Copy, Debug)]
pub enum PairComparison<'a> {
    Within {
        groups: Option<&'a [i64]>,
    },
    Across {
        reference: MatrixRef<'a>,
        groups: Option<(&'a [i64], &'a [i64])>,
    },
}

#[derive(Clone, Debug)]
pub struct TolerancePairs {
    pub pairs: Vec<[i64; 2]>,
    pub distances: Vec<f64>,
    pub query_flags: Vec<u8>,
    pub reference_flags: Vec<u8>,
    pub total_pairs: i64,
    pub candidate_pairs: i64,
}

/// Compare rows within or across matrices by root-mean-square distance.
pub fn tolerance_pairs(
    ctx: &Context,
    query: MatrixRef<'_>,
    comparison: PairComparison<'_>,
    tolerance: f64,
    max_pairs: usize,
) -> Result<TolerancePairs, Error> {
    let (reference, q_ids, r_ids, reference_rows) = match comparison {
        PairComparison::Within { groups } => {
            (None, groups_for(query.rows, groups)?, std::ptr::null(), 0)
        }
        PairComparison::Across { reference, groups } => {
            let (query_groups, reference_groups) = groups.unzip();
            (
                Some(reference.raw()),
                groups_for(query.rows, query_groups)?,
                groups_for(reference.rows, reference_groups)?,
                reference.rows,
            )
        }
    };
    let capacity =
        i64::try_from(max_pairs).map_err(|_| invalid("pair capacity exceeds ABI range"))?;
    let mut pairs = Vec::new();
    let mut distances = Vec::new();
    pairs
        .try_reserve_exact(max_pairs)
        .map_err(|_| invalid("pair index allocation failed"))?;
    distances
        .try_reserve_exact(max_pairs)
        .map_err(|_| invalid("pair distance allocation failed"))?;
    pairs.resize(max_pairs, [0; 2]);
    distances.resize(max_pairs, 0.0);
    let mut query_flags = vec![0; query.rows];
    let mut reference_flags = vec![0; reference_rows];
    let mut counts = [0; 2];
    check(
        unsafe {
            super::n4m_preflight_pairs_within_tolerance(
                ctx.ptr(),
                &query.raw(),
                reference.as_ref().map_or(std::ptr::null(), |value| value),
                q_ids,
                r_ids,
                tolerance,
                capacity,
                pairs.as_mut_ptr().cast(),
                distances.as_mut_ptr(),
                query_flags.as_mut_ptr(),
                reference_flags.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    let [total_pairs, candidate_pairs] = counts;
    let stored = total_pairs.min(capacity) as usize;
    pairs.truncate(stored);
    distances.truncate(stored);
    Ok(TolerancePairs {
        pairs,
        distances,
        query_flags,
        reference_flags,
        total_pairs,
        candidate_pairs,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct FactorAssociation {
    pub effect_size: f64,
    pub statistic: f64,
    pub df1: f64,
    pub df2: f64,
    pub n_levels: f64,
    pub n_target_values: f64,
    pub log10_distinct_permutations: f64,
    pub p_value: f64,
    pub n_at_least_observed: i64,
    pub n_permutations_executed: i64,
}

/// Factor association with continuous or categorical targets and optional permutations.
pub fn factor_association(
    ctx: &Context,
    codes: &[i64],
    targets: &[f64],
    categorical: bool,
    permutations: i32,
    seed: u64,
) -> Result<FactorAssociation, Error> {
    if codes.len() != targets.len() {
        return Err(invalid("factor codes and targets must have equal length"));
    }
    let mut out = [0.0; 8];
    let mut counts = [0; 2];
    check(
        unsafe {
            super::n4m_preflight_factor_association(
                ctx.ptr(),
                codes.as_ptr(),
                targets.as_ptr(),
                targets.len() as i64,
                i32::from(categorical),
                permutations,
                seed,
                out.as_mut_ptr(),
                counts.as_mut_ptr(),
            )
        },
        Some(ctx.ptr()),
    )?;
    let [effect_size, statistic, df1, df2, n_levels, n_target_values, log10_distinct_permutations, p_value] =
        out;
    let [n_at_least_observed, n_permutations_executed] = counts;
    Ok(FactorAssociation {
        effect_size,
        statistic,
        df1,
        df2,
        n_levels,
        n_target_values,
        log10_distinct_permutations,
        p_value,
        n_at_least_observed,
        n_permutations_executed,
    })
}
