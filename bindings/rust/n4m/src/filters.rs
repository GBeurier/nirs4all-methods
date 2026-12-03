//! Native sample filters.

use super::*;

#[repr(C)]
pub(super) struct CompositeRaw {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct LeverageRaw {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct QualityRaw {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Default, PartialEq)]
pub struct FilterStats {
    pub n_samples: i64,
    pub n_kept: i64,
    pub n_excluded: i64,
    pub exclusion_rate: f64,
}

#[derive(Debug, Clone, Copy)]
#[repr(i32)]
pub enum Exclude {
    Any = 0,
    All = 1,
}

#[derive(Debug, Clone, Copy)]
#[repr(i32)]
pub enum LeverageMethod {
    Hat = 0,
    Pca = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct LeverageOptions {
    pub method: LeverageMethod,
    pub threshold_multiplier: f64,
    pub absolute_threshold: Option<f64>,
    pub n_components: i32,
    pub center: bool,
}

impl Default for LeverageOptions {
    fn default() -> Self {
        Self {
            method: LeverageMethod::Hat,
            threshold_multiplier: 2.0,
            absolute_threshold: None,
            n_components: 0,
            center: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QualityOptions {
    pub max_nan_ratio: f64,
    pub max_zero_ratio: f64,
    pub min_variance: f64,
    pub max_value: Option<f64>,
    pub min_value: Option<f64>,
    pub check_inf: bool,
}

impl Default for QualityOptions {
    fn default() -> Self {
        Self {
            max_nan_ratio: 0.1,
            max_zero_ratio: 0.5,
            min_variance: 1e-8,
            max_value: None,
            min_value: None,
            check_inf: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum FilterSpec {
    Leverage(LeverageOptions),
    Quality(QualityOptions),
}

enum Child {
    Leverage(NonNull<LeverageRaw>),
    Quality(NonNull<QualityRaw>),
}

impl Drop for Child {
    fn drop(&mut self) {
        unsafe {
            match self {
                Self::Leverage(handle) => {
                    n4m_outlier_detection_high_leverage_destroy(handle.as_ptr())
                }
                Self::Quality(handle) => {
                    n4m_outlier_detection_spectral_quality_destroy(handle.as_ptr())
                }
            }
        }
    }
}

/// A fitted composition. Its native handle borrows the children, which stay alive
/// until the composite is destroyed.
pub struct CompositeFilter {
    handle: NonNull<CompositeRaw>,
    children: Vec<Child>,
}

impl CompositeFilter {
    /// Fit leverage members on a contiguous row-major calibration view.
    pub fn fit(mode: Exclude, filters: &[FilterSpec], train: MatrixRef<'_>) -> Result<Self, Error> {
        ensure_abi()?;
        let mut handle = ptr::null_mut();
        check(
            unsafe { n4m_outlier_detection_composite_create(&mut handle, mode as i32) },
            None,
        )?;
        let mut result = Self {
            handle: NonNull::new(handle).ok_or_else(|| error(255, None))?,
            children: Vec::new(),
        };
        for spec in filters {
            match spec {
                FilterSpec::Leverage(options) => {
                    let mut handle = ptr::null_mut();
                    check(
                        unsafe {
                            n4m_outlier_detection_high_leverage_create(
                                &mut handle,
                                options.method as i32,
                                options.threshold_multiplier,
                                i32::from(options.absolute_threshold.is_some()),
                                options.absolute_threshold.unwrap_or(0.0),
                                options.n_components,
                                i32::from(options.center),
                            )
                        },
                        None,
                    )?;
                    result.children.push(Child::Leverage(
                        NonNull::new(handle).ok_or_else(|| error(255, None))?,
                    ));
                    check(
                        unsafe { n4m_outlier_detection_high_leverage_fit(handle, train.raw()) },
                        None,
                    )?;
                    check(
                        unsafe {
                            n4m_outlier_detection_composite_add_leverage(
                                result.handle.as_ptr(),
                                handle,
                            )
                        },
                        None,
                    )?;
                }
                FilterSpec::Quality(options) => {
                    let mut handle = ptr::null_mut();
                    check(
                        unsafe {
                            n4m_outlier_detection_spectral_quality_create(
                                &mut handle,
                                options.max_nan_ratio,
                                options.max_zero_ratio,
                                options.min_variance,
                                i32::from(options.max_value.is_some()),
                                options.max_value.unwrap_or(0.0),
                                i32::from(options.min_value.is_some()),
                                options.min_value.unwrap_or(0.0),
                                i32::from(options.check_inf),
                            )
                        },
                        None,
                    )?;
                    result.children.push(Child::Quality(
                        NonNull::new(handle).ok_or_else(|| error(255, None))?,
                    ));
                    check(
                        unsafe {
                            n4m_outlier_detection_composite_add_quality(
                                result.handle.as_ptr(),
                                handle,
                            )
                        },
                        None,
                    )?;
                }
            }
        }
        Ok(result)
    }

    /// Filter a contiguous row-major application view.
    pub fn apply(&self, x: MatrixRef<'_>) -> Result<(Vec<bool>, FilterStats), Error> {
        let mut mask = vec![0_u8; x.rows()];
        let mut stats = FilterStats::default();
        check(
            unsafe {
                n4m_outlier_detection_composite_apply(
                    self.handle.as_ptr(),
                    x.raw(),
                    mask.as_mut_ptr(),
                    &mut stats,
                )
            },
            None,
        )?;
        Ok((mask.into_iter().map(|keep| keep != 0).collect(), stats))
    }
}

impl Drop for CompositeFilter {
    fn drop(&mut self) {
        unsafe { n4m_outlier_detection_composite_destroy(self.handle.as_ptr()) };
    }
}
