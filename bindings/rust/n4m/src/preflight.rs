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
