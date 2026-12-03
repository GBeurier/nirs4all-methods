//! Native model-comparison statistics.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct RelativeGain {
    pub n: usize,
    pub mean_gain: Option<f64>,
    pub sample_sd: Option<f64>,
    pub pooled_gain: Option<f64>,
    pub standard_error: Option<f64>,
    pub tau_squared: Option<f64>,
    pub q: Option<f64>,
    pub i_squared: Option<f64>,
}

/// Summarize paired positive losses. Optional variances are the sampling
/// variances of the relative effects, including paired covariance. Random
/// effects inference requires independent study effects.
pub fn paired_relative_gain(
    baseline: &[f64],
    candidate: &[f64],
    present: &[u8],
    variances: Option<&[f64]>,
) -> Result<RelativeGain, Error> {
    let n = baseline.len();
    if n == 0
        || candidate.len() != n
        || present.len() != n
        || variances.is_some_and(|v| v.len() != n)
    {
        return Err(invalid(
            "losses, mask and optional variances must have matching nonempty lengths",
        ));
    }
    ensure_abi()?;
    let variance_ptr = variances.map_or(ptr::null(), <[f64]>::as_ptr);
    let mut out = [0.0_f64; 8];
    check(
        unsafe {
            n4m_ranking_relative_gain_v1(
                baseline.as_ptr(),
                candidate.as_ptr(),
                present.as_ptr(),
                variance_ptr,
                n as i64,
                out.as_mut_ptr(),
                out.len() as i64,
            )
        },
        None,
    )?;
    let optional = |v: f64| v.is_finite().then_some(v);
    Ok(RelativeGain {
        n: out[0] as usize,
        mean_gain: optional(out[1]),
        sample_sd: optional(out[2]),
        pooled_gain: optional(out[3]),
        standard_error: optional(out[4]),
        tau_squared: optional(out[5]),
        q: optional(out[6]),
        i_squared: optional(out[7]),
    })
}
