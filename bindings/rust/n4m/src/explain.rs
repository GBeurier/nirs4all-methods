//! Native model attribution.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct LinearShap {
    pub n_groups: usize,
    /// Row-major [row][group][output] attributions.
    pub attributions: Vec<f64>,
    pub expected: Matrix,
    pub predictions: Matrix,
}

/// Compute interventional SHAP for an affine model in the coefficient feature space.
/// A supplied grouping contains one zero-based code per feature and the group count.
pub fn linear_shap(
    ctx: &Context,
    x: MatrixRef<'_>,
    coefficients: MatrixRef<'_>,
    reference: &[f64],
    intercept: Option<&[f64]>,
    grouping: Option<(&[i64], usize)>,
) -> Result<LinearShap, Error> {
    let (rows, features, outputs) = (x.rows(), x.cols(), coefficients.cols());
    if rows == 0
        || features == 0
        || outputs == 0
        || coefficients.rows() != features
        || reference.len() != features
        || intercept.is_some_and(|v| v.len() != outputs)
    {
        return Err(invalid("incompatible linear SHAP inputs"));
    }
    let (group_ptr, n_groups) = match grouping {
        Some((codes, count)) if codes.len() == features && (1..=features).contains(&count) => {
            (codes.as_ptr(), count)
        }
        Some(_) => {
            return Err(invalid(
                "expected a code per feature and a valid group count",
            ))
        }
        None => (ptr::null(), features),
    };
    let n_predictions = rows
        .checked_mul(outputs)
        .ok_or_else(|| invalid("linear SHAP prediction size overflow"))?;
    let n_attributions = n_predictions
        .checked_mul(n_groups)
        .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| invalid("linear SHAP attribution size overflow"))?;
    let mut attributions = vec![0.0; n_attributions];
    let mut expected = Matrix {
        data: vec![0.0; n_predictions],
        rows,
        cols: outputs,
    };
    let mut predictions = expected.clone();
    check(
        unsafe {
            n4m_explain_linear_v1(
                ctx.ptr(),
                &x.raw(),
                &coefficients.raw(),
                intercept.map_or(ptr::null(), <[f64]>::as_ptr),
                reference.as_ptr(),
                group_ptr,
                n_groups as i64,
                attributions.as_mut_ptr(),
                n_attributions as i64,
                expected.data.as_mut_ptr(),
                n_predictions as i64,
                predictions.data.as_mut_ptr(),
                n_predictions as i64,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(LinearShap {
        n_groups,
        attributions,
        expected,
        predictions,
    })
}
