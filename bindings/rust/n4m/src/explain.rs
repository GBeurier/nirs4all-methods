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
    linear_result(
        rows,
        features,
        outputs,
        grouping,
        |codes, n, attr, exp, pred| {
            check(
                unsafe {
                    n4m_explain_linear_v1(
                        ctx.ptr(),
                        &x.raw(),
                        &coefficients.raw(),
                        intercept.map_or(ptr::null(), <[f64]>::as_ptr),
                        reference.as_ptr(),
                        codes,
                        n,
                        attr.as_mut_ptr(),
                        attr.len() as i64,
                        exp.as_mut_ptr(),
                        exp.len() as i64,
                        pred.as_mut_ptr(),
                        pred.len() as i64,
                    )
                },
                Some(ctx.ptr()),
            )
        },
    )
}

pub(crate) fn linear_result(
    rows: usize,
    features: usize,
    outputs: usize,
    grouping: Option<(&[i64], usize)>,
    call: impl FnOnce(*const i64, i64, &mut [f64], &mut [f64], &mut [f64]) -> Result<(), Error>,
) -> Result<LinearShap, Error> {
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
    call(
        group_ptr,
        n_groups as i64,
        &mut attributions,
        &mut expected.data,
        &mut predictions.data,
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

/// Attribution method for an arbitrary batch predictor: three Shapley estimators,
/// LIME and occlusion. The last two are not additive.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapMethod {
    Exact = 0,
    #[default]
    Permutation = 1,
    Kernel = 2,
    /// Coefficients of a local ridge model on masks of the groups (Ribeiro et al. 2016).
    Lime = 3,
    /// Change of the prediction when one group is absent (Zeiler and Fergus 2014).
    Occlusion = 4,
}

/// How absent features are filled when evaluating a coalition.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapBaseline {
    /// Evaluate against every background row and average the predictions.
    #[default]
    Background = 0,
    /// Use the column means of the background.
    Mean = 1,
    /// Bridge absent spectral features using present neighbors.
    Interpolate = 2,
}

#[derive(Clone, Copy, Debug)]
pub struct ShapOptions {
    pub method: ShapMethod,
    pub baseline: ShapBaseline,
    pub n_outputs: usize,
    /// Antithetic pairs per explained row.
    pub n_permutations: i64,
    /// Coalitions of Kernel SHAP, or masks of LIME. Zero uses the native default.
    pub n_coalitions: i64,
    /// Width of the LIME kernel. Zero uses `0.75 * sqrt(number of groups)`.
    pub lime_kernel_width: f64,
    /// Ridge penalty on the LIME coefficients, zero or more.
    pub lime_ridge: f64,
    pub max_batch_rows: usize,
    pub seed: u64,
}

impl Default for ShapOptions {
    fn default() -> Self {
        Self {
            method: ShapMethod::Permutation,
            baseline: ShapBaseline::Background,
            n_outputs: 1,
            n_permutations: 10,
            n_coalitions: 0,
            lime_kernel_width: 0.0,
            lime_ridge: 1.0,
            max_batch_rows: 4096,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelAgnosticShap {
    pub n_groups: usize,
    /// Row-major [row][group][output] attributions for the group game.
    pub attributions: Vec<f64>,
    /// Mean prediction of the baseline. For LIME: the intercept of the local model.
    pub expected: Matrix,
    pub predictions: Matrix,
    /// Permutation Monte Carlo standard errors, in attribution order.
    /// A single antithetic pair produces NaN.
    pub std_error: Option<Vec<f64>>,
}

struct ExplainSession(NonNull<ExplainSessionRaw>);

impl Drop for ExplainSession {
    fn drop(&mut self) {
        unsafe { n4m_explain_session_destroy(self.0.as_ptr()) }
    }
}

/// Compute group-game SHAP, LIME or occlusion using a synchronous host batch predictor. The callback
/// may capture fitted state and use the same context between native session
/// calls. Its errors are returned unchanged. Return an owned row-major matrix
/// with one prediction row per received row and exactly `options.n_outputs`
/// columns. Pass an empty background view only with the interpolation baseline.
/// Group codes are zero-based, with one code per feature.
pub fn model_agnostic_shap(
    ctx: &Context,
    x: MatrixRef<'_>,
    background: MatrixRef<'_>,
    grouping: Option<(&[i64], usize)>,
    options: ShapOptions,
    mut predict_batch: impl FnMut(&Matrix) -> Result<Matrix, Error>,
) -> Result<ModelAgnosticShap, Error> {
    let (group_ptr, n_groups) = match grouping {
        Some((codes, count)) if codes.len() == x.cols() && (1..=x.cols()).contains(&count) => {
            (codes.as_ptr(), count)
        }
        Some(_) => {
            return Err(invalid(
                "expected a code per feature and a valid group count",
            ))
        }
        None => (ptr::null(), x.cols()),
    };
    let mut raw_options = std::mem::MaybeUninit::uninit();
    check(
        unsafe { n4m_explain_options_init_v1(raw_options.as_mut_ptr()) },
        None,
    )?;
    let mut raw_options = unsafe { raw_options.assume_init() };
    raw_options.method = options.method as i32;
    raw_options.baseline = options.baseline as i32;
    raw_options.n_outputs = i64::try_from(options.n_outputs)
        .map_err(|_| invalid("SHAP output count exceeds C ABI range"))?;
    raw_options.n_permutations = options.n_permutations;
    raw_options.n_coalitions = options.n_coalitions;
    raw_options.lime_kernel_width = options.lime_kernel_width;
    raw_options.lime_ridge = options.lime_ridge;
    raw_options.max_batch_rows = i64::try_from(options.max_batch_rows)
        .map_err(|_| invalid("SHAP batch size exceeds C ABI range"))?;
    raw_options.seed = options.seed;

    let mut raw_session = ptr::null_mut();
    let context = Some(ctx.ptr().cast_const());
    check(
        unsafe {
            n4m_explain_session_create_v1(
                ctx.ptr(),
                &x.raw(),
                &background.raw(),
                group_ptr,
                n_groups as i64,
                &raw_options,
                &mut raw_session,
            )
        },
        context,
    )?;
    let session = ExplainSession(NonNull::new(raw_session).ok_or_else(|| error(255, None))?);
    let mut evaluations = 0;
    check(
        unsafe {
            n4m_explain_session_info_v1(
                session.0.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut evaluations,
            )
        },
        None,
    )?;
    let capacity = raw_options.max_batch_rows.min(evaluations);
    let (mut batch, _) = decomposition::output_matrix(capacity as usize, x.cols())?;
    let capacity_cells = batch.data.len();
    loop {
        batch.data.resize(capacity_cells, 0.0);
        let mut rows = 0;
        check(
            unsafe {
                n4m_explain_session_next_batch_v1(
                    ctx.ptr(),
                    session.0.as_ptr(),
                    batch.data.as_mut_ptr(),
                    capacity,
                    &mut rows,
                )
            },
            context,
        )?;
        if rows == 0 {
            break;
        }
        let count = rows as usize;
        batch.rows = count;
        batch.data.truncate(count * x.cols());
        let predicted = predict_batch(&batch)?;
        if predicted.rows != count
            || predicted.cols != options.n_outputs
            || count.checked_mul(options.n_outputs) != Some(predicted.data.len())
        {
            return Err(invalid(
                "SHAP predictor returned an incompatible prediction shape",
            ));
        }
        check(
            unsafe {
                n4m_explain_session_submit_v1(
                    ctx.ptr(),
                    session.0.as_ptr(),
                    predicted.data.as_ptr(),
                    rows,
                )
            },
            context,
        )?;
    }

    let (mut expected, _) = decomposition::output_matrix(x.rows(), options.n_outputs)?;
    let (mut predictions, _) = decomposition::output_matrix(x.rows(), options.n_outputs)?;
    let (values, _) = decomposition::output_matrix(expected.data.len(), n_groups)?;
    let mut attributions = values.data;
    let mut std_error = if options.method == ShapMethod::Permutation {
        Some(
            decomposition::output_matrix(expected.data.len(), n_groups)?
                .0
                .data,
        )
    } else {
        None
    };
    let (errors, n_errors) = std_error.as_mut().map_or((ptr::null_mut(), 0), |data| {
        (data.as_mut_ptr(), data.len() as i64)
    });
    check(
        unsafe {
            n4m_explain_session_result_v1(
                ctx.ptr(),
                session.0.as_ptr(),
                attributions.as_mut_ptr(),
                attributions.len() as i64,
                expected.data.as_mut_ptr(),
                expected.data.len() as i64,
                predictions.data.as_mut_ptr(),
                predictions.data.len() as i64,
                errors,
                n_errors,
            )
        },
        context,
    )?;
    Ok(ModelAgnosticShap {
        n_groups,
        attributions,
        expected,
        predictions,
        std_error,
    })
}

fn count(value: usize, what: &str) -> Result<i64, Error> {
    i64::try_from(value).map_err(|_| invalid(format!("{what} exceeds C ABI range")))
}

/// Width of the groups when the user gives none. `None` is linear SHAP: each column
/// alone. Exact SHAP gets at most 16 groups. The others get groups of 20 columns when
/// there are more than 20 columns.
pub fn default_group_width(
    ctx: &Context,
    method: Option<ShapMethod>,
    features: usize,
) -> Result<usize, Error> {
    let mut width = 0;
    check(
        unsafe {
            n4m_explain_default_group_width_v1(
                ctx.ptr(),
                method.map_or(-1, |method| method as i32),
                count(features, "feature count")?,
                &mut width,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(width as usize)
}

/// What [`roles::Estimator::importance`] measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Importance {
    /// Variable importance in projection of a latent model, for all its outputs together.
    Vip = 0,
    /// Explained over residual variation on the target-projected component of one output.
    /// Infinite when the component reproduces a column exactly.
    SelectivityRatio = 1,
    /// Coefficient times the sample standard deviation of its column. Needs two rows.
    StandardizedCoefficients = 2,
}

/// How [`aggregate_profile`] joins the values of one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ProfileAggregation {
    Sum = 0,
    Mean = 1,
    SumAbs = 2,
    MeanAbs = 3,
    MaxAbs = 4,
}

/// Join one value per feature into one value per group. Infinite values are kept.
pub fn aggregate_profile(
    ctx: &Context,
    values: &[f64],
    (codes, groups): (&[i64], usize),
    rule: ProfileAggregation,
) -> Result<Vec<f64>, Error> {
    if codes.len() != values.len() {
        return Err(invalid("the grouping needs one code per feature"));
    }
    let size = count(groups, "group count")?;
    let mut out = vec![0.; groups];
    check(
        unsafe {
            n4m_explain_aggregate_profile_v1(
                ctx.ptr(),
                values.as_ptr(),
                count(values.len(), "feature count")?,
                codes.as_ptr(),
                size,
                rule as i32,
                out.as_mut_ptr(),
                size,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(out)
}

/// Groups of `width` neighbouring columns that never join two sources.
/// `source_starts` holds the first column of each source, and is empty for one source.
/// The answer is the grouping of [`model_agnostic_shap`]: one code per column, and the
/// number of groups.
pub fn groups_by_source(
    ctx: &Context,
    features: usize,
    width: usize,
    source_starts: &[usize],
) -> Result<(Vec<i64>, usize), Error> {
    let starts = source_starts
        .iter()
        .map(|&start| count(start, "source start"))
        .collect::<Result<Vec<_>, _>>()?;
    let size = count(features, "feature count")?;
    let mut codes = vec![0; features];
    let mut groups = 0;
    check(
        unsafe {
            n4m_explain_groups_by_source_v1(
                ctx.ptr(),
                size,
                count(width, "group width")?,
                starts.as_ptr(),
                starts.len() as i64,
                codes.as_mut_ptr(),
                size,
                &mut groups,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok((codes, groups as usize))
}

/// Draw `kept` of the row numbers `rows` for the background, without replacement and in
/// rising order. The draw depends on `seed` and on the numbers, not on their order.
pub fn background_rows(
    ctx: &Context,
    rows: &[usize],
    kept: usize,
    seed: u64,
) -> Result<Vec<usize>, Error> {
    let given = rows
        .iter()
        .map(|&row| count(row, "row number"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut drawn = vec![0; kept.min(rows.len())];
    let mut written = 0;
    check(
        unsafe {
            n4m_explain_background_rows_v1(
                ctx.ptr(),
                given.as_ptr(),
                given.len() as i64,
                count(kept, "background size")?,
                seed,
                drawn.as_mut_ptr(),
                drawn.len() as i64,
                &mut written,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok(drawn.into_iter().map(|row| row as usize).collect())
}

/// Tolerance of [`affine_form`] in common use.
pub const AFFINE_TOLERANCE: f64 = 1e-6;

/// The model `x . coefficients + intercept`, for [`linear_shap`].
#[derive(Debug, Clone, PartialEq)]
pub struct AffineForm {
    /// One row per column of the spectra, one column per output.
    pub coefficients: Matrix,
    pub intercept: Vec<f64>,
    /// Mean row of the background.
    pub reference: Vec<f64>,
}

/// Affine form of a model known by its predictions only: the predictions of the mean row
/// of the background, then of this row with one column moved at a time. `None` when the
/// model does not follow it on every row of `x` and `background`: the largest accepted
/// gap is `tolerance * max(1, largest |prediction| of the output)`.
/// `predict_batch` receives at most `max_batch_rows` rows, and its errors are returned
/// unchanged. The spectra must be finite.
pub fn affine_form(
    ctx: &Context,
    x: MatrixRef<'_>,
    background: MatrixRef<'_>,
    tolerance: f64,
    max_batch_rows: usize,
    mut predict_batch: impl FnMut(&Matrix) -> Result<Matrix, Error>,
) -> Result<Option<AffineForm>, Error> {
    if max_batch_rows == 0 {
        return Err(invalid("max_batch_rows must be at least 1"));
    }
    let columns = x.cols;
    let mut outputs = None;
    // The predictions of `rows` rows, that `fill` writes in batches.
    let mut predicted = |rows: usize,
                         fill: &dyn Fn(usize, &mut Matrix) -> Result<(), Error>|
     -> Result<Matrix, Error> {
        let mut data = Vec::new();
        for first in (0..rows).step_by(max_batch_rows) {
            let size = max_batch_rows.min(rows - first);
            let (mut batch, _) = decomposition::output_matrix(size, columns)?;
            fill(first, &mut batch)?;
            let answer = predict_batch(&batch)?;
            if answer.rows != size
                || answer.cols == 0
                || *outputs.get_or_insert(answer.cols) != answer.cols
                || size.checked_mul(answer.cols) != Some(answer.data.len())
            {
                return Err(invalid(
                    "affine predictor returned an incompatible prediction shape",
                ));
            }
            data.extend(answer.data);
        }
        Ok(Matrix {
            cols: data.len() / rows,
            data,
            rows,
        })
    };
    let probes = predicted(columns + 1, &|first, batch| {
        check(
            unsafe {
                n4m_explain_affine_probes_v1(
                    ctx.ptr(),
                    &x.raw(),
                    &background.raw(),
                    first as i64,
                    batch.rows as i64,
                    batch.data.as_mut_ptr(),
                    batch.data.len() as i64,
                )
            },
            Some(ctx.ptr()),
        )
    })?;
    let mut known = |table: MatrixRef<'_>| {
        predicted(table.rows, &|first, batch| {
            for (cell, value) in batch.data.iter_mut().enumerate() {
                let (row, column) = (first + cell / columns, cell % columns);
                *value = table.data[row * table.row_stride + column * table.col_stride];
            }
            Ok(())
        })
    };
    let (x_known, background_known) = (known(x)?, known(background)?);
    let view = |matrix: &Matrix| -> Result<MatrixView, Error> {
        Ok(MatrixRef::row_major(&matrix.data, matrix.rows, matrix.cols)?.raw())
    };
    let (mut coefficients, _) = decomposition::output_matrix(columns, probes.cols)?;
    let mut intercept = vec![0.0; probes.cols];
    let mut reference = vec![0.0; columns];
    let mut follows = 0;
    check(
        unsafe {
            n4m_explain_affine_form_v1(
                ctx.ptr(),
                &x.raw(),
                &background.raw(),
                &view(&probes)?,
                &view(&x_known)?,
                &view(&background_known)?,
                tolerance,
                coefficients.data.as_mut_ptr(),
                coefficients.data.len() as i64,
                intercept.as_mut_ptr(),
                intercept.len() as i64,
                reference.as_mut_ptr(),
                reference.len() as i64,
                &mut follows,
            )
        },
        Some(ctx.ptr()),
    )?;
    Ok((follows == 1).then_some(AffineForm {
        coefficients,
        intercept,
        reference,
    }))
}
