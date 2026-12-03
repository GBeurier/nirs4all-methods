//! Optional native component analyses.

use super::{check, ensure_abi, invalid, Matrix, MatrixRef, MatrixView};

/// Versioned options for Gaussian random-intercept models.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MixedEffectsOptions {
    struct_size: u64,
    reml: i32,
    reserved: i32,
    pub max_evaluations: i64,
    pub tolerance: f64,
    pub rank_tolerance: f64,
    pub boundary_tolerance: f64,
}

impl MixedEffectsOptions {
    /// Initialize options from the selected native runtime.
    pub fn new() -> Result<Self, super::Error> {
        ensure_abi()?;
        let mut options = std::mem::MaybeUninit::uninit();
        check(
            unsafe { super::n4m_mixed_effects_options_init_v1(options.as_mut_ptr()) },
            None,
        )?;
        Ok(unsafe { options.assume_init() })
    }

    pub fn reml(&self) -> bool {
        self.reml != 0
    }

    pub fn set_reml(&mut self, reml: bool) {
        self.reml = i32::from(reml);
    }
}

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct MixedEffectsDiagnostics {
    struct_size: u64,
    /// 0 fitted, 1 boundary, 2 rank deficient, 3 unidentifiable, 4 nonconverged,
    /// 5 numerical refusal.
    pub fit_state: i32,
    /// Native `n4m_mixed_effects_reason_t` code.
    pub reason: i32,
    pub converged: i32,
    pub singular: i32,
    pub boundary: i32,
    pub optimizer_status: i32,
    pub observations: i64,
    pub fixed_effects: i64,
    pub group_terms: i64,
    pub design_rank: i64,
    pub total_group_levels: i64,
    pub evaluations: i64,
    pub objective: f64,
    pub log_likelihood: f64,
    pub residual_df: f64,
    pub condition_number: f64,
}

#[derive(Clone, Debug)]
pub struct MixedEffects {
    pub beta: Vec<f64>,
    pub covariance: Matrix,
    /// Conditional plug-in uncertainty. Variance-parameter uncertainty is excluded.
    pub standard_errors: Vec<f64>,
    /// Residual variance, then one per group column in original order.
    pub variances: Vec<f64>,
    pub diagnostics: MixedEffectsDiagnostics,
}

pub fn mixed_effects_available() -> Result<bool, super::Error> {
    ensure_abi()?;
    Ok(unsafe { super::n4m_mixed_effects_backend_available_v1() != 0 })
}

/// Fit Gaussian random intercepts. X includes any fixed intercept explicitly.
/// Group codes are row-major signed integers, interpreted within each column.
/// Statistical refusals retain diagnostics and NaN estimates.
pub fn mixed_effects(
    x: MatrixRef<'_>,
    y: MatrixRef<'_>,
    group_ids: &[i64],
    group_terms: usize,
    options: &MixedEffectsOptions,
) -> Result<MixedEffects, super::Error> {
    let n = x.rows;
    let p = x.cols;
    if n == 0
        || p == 0
        || p > 64
        || n > 8192
        || !(1..=8).contains(&group_terms)
        || n * p > 262144
        || y.rows != n
        || y.cols != 1
        || group_ids.len() != n * group_terms
    {
        return Err(invalid("invalid mixed-effects input dimensions"));
    }
    let groups = MatrixView {
        data: group_ids.as_ptr().cast_mut().cast(),
        rows: n as i64,
        cols: group_terms as i64,
        row_stride: group_terms as i64,
        col_stride: 1,
        dtype: 4,
        reserved0: 0,
    };
    let mut beta = vec![0.0; p];
    let mut covariance = vec![0.0; p * p];
    let mut standard_errors = vec![0.0; p];
    let mut variances = vec![0.0; group_terms + 1];
    let mut diagnostics = MixedEffectsDiagnostics {
        struct_size: std::mem::size_of::<MixedEffectsDiagnostics>() as u64,
        ..Default::default()
    };
    check(
        unsafe {
            super::n4m_mixed_effects_fit_v1(
                &x.raw(),
                &y.raw(),
                &groups,
                options,
                beta.as_mut_ptr(),
                p as i64,
                covariance.as_mut_ptr(),
                covariance.len() as i64,
                standard_errors.as_mut_ptr(),
                p as i64,
                variances.as_mut_ptr(),
                variances.len() as i64,
                &mut diagnostics,
            )
        },
        None,
    )?;
    Ok(MixedEffects {
        beta,
        covariance: Matrix {
            data: covariance,
            rows: p,
            cols: p,
        },
        standard_errors,
        variances,
        diagnostics,
    })
}
