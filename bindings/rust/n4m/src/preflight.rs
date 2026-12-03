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
