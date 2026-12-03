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
