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

/// Versioned surrogate variance decomposition options.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct FanovaOptions {
    struct_size: u64,
    pub num_trees: i32,
    pub max_depth: i32,
    pub min_samples_leaf: i32,
    pub max_features: i32,
    pub seed: u64,
    pub max_order: i32,
    reserved: i32,
    pub max_marginal_evaluations: i64,
}

impl FanovaOptions {
    /// Initialize options from the selected native runtime.
    pub fn new() -> Result<Self, super::Error> {
        ensure_abi()?;
        let mut options = std::mem::MaybeUninit::uninit();
        check(
            unsafe { super::n4m_fanova_options_init_v1(options.as_mut_ptr()) },
            None,
        )?;
        Ok(unsafe { options.assume_init() })
    }
}

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct FanovaDiagnostics {
    struct_size: u64,
    /// 0 fitted, 1 constant response, 2 no informative trees, 3 numerical refusal.
    pub fit_state: i32,
    reserved: i32,
    pub observations: i64,
    pub features: i64,
    pub trees: i64,
    pub informative_trees: i64,
    pub marginal_evaluations: i64,
    pub mean_tree_variance: f64,
    pub remainder_fraction: f64,
    pub train_rmse: f64,
    pub validation_rmse: f64,
    pub validation_r2: f64,
}

#[derive(Clone, Debug)]
pub struct Fanova {
    /// Per feature [variance fraction, across-tree sample SD].
    pub main_effects: Vec<[f64; 2]>,
    /// Per pair [variance fraction, across-tree sample SD] in row-major feature order.
    /// The diagonal is NaN. Index pair (i, j) at i * features + j.
    pub pair_effects: Vec<[f64; 2]>,
    pub diagnostics: FanovaDiagnostics,
}

pub fn fanova_available() -> Result<bool, super::Error> {
    ensure_abi()?;
    Ok(unsafe { super::n4m_fanova_backend_available_v1() != 0 })
}

/// Fit a surrogate forest, then integrate its variance under independent uniform domains.
/// A feature type is 0 for continuous or its category count for categorical features.
/// Tree standard deviations describe surrogate dispersion, without confidence intervals.
pub fn fanova(
    x: MatrixRef<'_>,
    y: MatrixRef<'_>,
    feature_types: &[u32],
    bounds: MatrixRef<'_>,
    validation: Option<(MatrixRef<'_>, MatrixRef<'_>)>,
    options: &FanovaOptions,
) -> Result<Fanova, super::Error> {
    let n = x.rows;
    let p = x.cols;
    if !(2..=8192).contains(&n)
        || !(1..=32).contains(&p)
        || y.rows != n
        || y.cols != 1
        || bounds.rows != p
        || bounds.cols != 2
        || feature_types.len() != p
    {
        return Err(invalid("invalid fANOVA fit dimensions"));
    }
    let (validation_x, validation_y) = validation.map(|(x, y)| (x.raw(), y.raw())).unzip();
    let mut main = vec![[0.0; 2]; p];
    let mut pairs = vec![[0.0; 2]; p * p];
    let mut diagnostics = FanovaDiagnostics {
        struct_size: std::mem::size_of::<FanovaDiagnostics>() as u64,
        ..Default::default()
    };
    check(
        unsafe {
            super::n4m_fanova_fit_v1(
                &x.raw(),
                &y.raw(),
                &bounds.raw(),
                feature_types.as_ptr(),
                validation_x
                    .as_ref()
                    .map_or(std::ptr::null(), |value| value),
                validation_y
                    .as_ref()
                    .map_or(std::ptr::null(), |value| value),
                options,
                main.as_mut_ptr().cast(),
                (2 * main.len()) as i64,
                pairs.as_mut_ptr().cast(),
                (2 * pairs.len()) as i64,
                &mut diagnostics,
            )
        },
        None,
    )?;
    Ok(Fanova {
        main_effects: main,
        pair_effects: pairs,
        diagnostics,
    })
}
