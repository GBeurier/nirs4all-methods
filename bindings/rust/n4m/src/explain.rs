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

/// Generic flat ensemble. Child indices are local to each tree.
#[derive(Clone, Copy, Debug)]
pub struct TreeEnsemble<'a> {
    /// Strictly increasing offsets from zero to the total node count.
    pub tree_offsets: &'a [i64],
    pub feature: &'a [i64],
    pub threshold: &'a [f64],
    pub left: &'a [i64],
    pub right: &'a [i64],
    pub default_left: Option<&'a [u8]>,
    pub cover: &'a [f64],
    /// Row-major node-by-output values.
    pub value: &'a [f64],
    pub n_outputs: usize,
    pub decision: TreeDecision,
    pub base_offset: Option<&'a [f64]>,
    pub tree_scale: f64,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug)]
pub enum TreeDecision {
    LessOrEqual = 0,
    StrictlyLess = 1,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreeShap {
    pub n_groups: usize,
    /// Row-major [row][group][output] attributions.
    pub attributions: Vec<f64>,
    pub expected: Matrix,
    pub predictions: Matrix,
}

/// Compute path-dependent TreeSHAP. Optional grouping sums per-feature values.
pub fn tree_shap(
    ctx: &Context,
    x: MatrixRef<'_>,
    ensemble: TreeEnsemble<'_>,
    grouping: Option<(&[i64], usize)>,
) -> Result<TreeShap, Error> {
    let (rows, features, outputs) = (x.rows(), x.cols(), ensemble.n_outputs);
    let nodes = ensemble.feature.len();
    let offsets = ensemble.tree_offsets;
    if rows == 0
        || features == 0
        || outputs == 0
        || nodes == 0
        || offsets.len() < 2
        || offsets
            .last()
            .and_then(|&offset| usize::try_from(offset).ok())
            != Some(nodes)
        || [
            ensemble.threshold.len(),
            ensemble.left.len(),
            ensemble.right.len(),
            ensemble.cover.len(),
        ]
        .into_iter()
        .any(|count| count != nodes)
        || nodes.checked_mul(outputs) != Some(ensemble.value.len())
        || ensemble
            .default_left
            .is_some_and(|flags| flags.len() != nodes)
        || ensemble
            .base_offset
            .is_some_and(|offset| offset.len() != outputs)
    {
        return Err(invalid("incompatible TreeSHAP inputs"));
    }
    let (groups, n_groups) = match grouping {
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
    let (mut expected, _) = decomposition::output_matrix(rows, outputs)?;
    let mut predictions = expected.clone();
    let n_predictions = expected.data.len();
    let n_attributions = n_predictions
        .checked_mul(n_groups)
        .ok_or_else(|| invalid("TreeSHAP attribution size overflow"))?;
    let mut attributions = Vec::new();
    attributions
        .try_reserve_exact(n_attributions)
        .map_err(|_| invalid("TreeSHAP attribution allocation failed"))?;
    attributions.resize(n_attributions, 0.0);
    check(
        unsafe {
            n4m_explain_tree_path_dependent_v1(
                ctx.ptr(),
                &x.raw(),
                (offsets.len() - 1) as i64,
                offsets.as_ptr(),
                ensemble.feature.as_ptr(),
                ensemble.threshold.as_ptr(),
                ensemble.left.as_ptr(),
                ensemble.right.as_ptr(),
                ensemble.default_left.map_or(ptr::null(), <[u8]>::as_ptr),
                ensemble.cover.as_ptr(),
                ensemble.value.as_ptr(),
                outputs as i64,
                ensemble.decision as i32,
                ensemble.base_offset.map_or(ptr::null(), <[f64]>::as_ptr),
                ensemble.tree_scale,
                groups,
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
    Ok(TreeShap {
        n_groups,
        attributions,
        expected,
        predictions,
    })
}
