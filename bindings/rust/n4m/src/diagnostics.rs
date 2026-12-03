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
