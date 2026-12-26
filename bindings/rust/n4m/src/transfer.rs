//! The choice of the preprocessing for a second instrument.

use super::*;

/// Measures of one chain, in the order of [`MEASURE_NAMES`].
pub type Measures = [f64; 9];

/// `centroid_distance`, `covariance_similarity`, `spread_distance` and `evr_source` make the
/// score. The five others have no part in it.
pub const MEASURE_NAMES: [&str; 9] = [
    "centroid_distance",
    "cka_similarity",
    "covariance_similarity",
    "grassmann_distance",
    "rv_coefficient",
    "procrustes_disparity",
    "spread_distance",
    "evr_source",
    "evr_target",
];

/// The settings of the search. The default is the one of the native library.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransferChoiceOptions {
    struct_size: u64,
    pub n_components: i64,
    /// Rounds of the search: the number of candidates in the longest chain.
    pub depth: i64,
    /// Number of candidates that make longer chains.
    pub keep: i64,
    pub seed: u64,
    pub centroid_weight: f64,
    pub covariance_weight: f64,
    pub spread_weight: f64,
    pub evr_weight: f64,
}

const _: () = assert!(std::mem::size_of::<TransferChoiceOptions>() == 72);

impl TransferChoiceOptions {
    pub fn new() -> Result<Self, Error> {
        ensure_abi()?;
        let mut options = std::mem::MaybeUninit::<Self>::uninit();
        check(
            unsafe { n4m_transfer_choice_options_init_v1(options.as_mut_ptr()) },
            None,
        )?;
        Ok(unsafe { options.assume_init() })
    }
}

/// A chain of steps, by their numbers, with its score.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedChain {
    pub steps: Vec<usize>,
    pub score: f64,
    pub measures: Measures,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferRanking {
    /// From the best to the worst. The chain without a step is always there.
    pub chains: Vec<RankedChain>,
    /// Measures of the spectra without a step.
    pub raw: Measures,
    /// The candidates that failed, with the reason. A longer chain that fails is not here.
    pub left_out: Vec<(Vec<usize>, String)>,
}

pub(super) struct Session(NonNull<TransferChoiceRaw>);

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { n4m_transfer_choice_destroy(self.0.as_ptr()) }
    }
}

/// The default candidates, one estimator each, as JSON: `{"method_id": ..., "params": {...}}`.
pub fn default_candidates(ctx: &Context) -> Result<Vec<String>, Error> {
    let mut raw = ptr::null_mut();
    check(
        unsafe { n4m_transfer_choice_default_candidates_v1(ctx.ptr(), &mut raw) },
        Some(ctx.ptr()),
    )?;
    roles::MethodResult::from_owned(raw, ctx)?.string_vector("candidates")
}

/// Rank the chains of steps that bring the rows of `target`, from a second instrument, close to
/// those of `source`.
///
/// A candidate is a list of steps, each a number that the caller chose: equal numbers are the same
/// step. `apply` receives a chain, fits its steps on the source rows and returns both sides after
/// them. Its error leaves the chain out.
pub fn transfer_choice<E: std::fmt::Display>(
    ctx: &Context,
    source: MatrixRef<'_>,
    target: MatrixRef<'_>,
    candidates: &[Vec<usize>],
    options: &TransferChoiceOptions,
    mut apply: impl FnMut(&[usize]) -> Result<(Matrix, Matrix), E>,
) -> Result<TransferRanking, Error> {
    let context = Some(ctx.ptr().cast_const());
    let steps: Vec<i64> = candidates.iter().flatten().map(|s| *s as i64).collect();
    let mut offsets = vec![0_i64];
    for candidate in candidates {
        offsets.push(offsets[offsets.len() - 1] + candidate.len() as i64);
    }
    let mut raw = ptr::null_mut();
    check(
        unsafe {
            n4m_transfer_choice_create_v1(
                ctx.ptr(),
                &source.raw(),
                &target.raw(),
                steps.as_ptr(),
                offsets.as_ptr(),
                candidates.len() as i64,
                options,
                &mut raw,
            )
        },
        context,
    )?;
    let session = Session(NonNull::new(raw).ok_or_else(|| error(255, context))?);
    let mut left_out = Vec::new();
    loop {
        let (mut steps, mut count, mut round) = (ptr::null(), 0, 0);
        check(
            unsafe {
                n4m_transfer_choice_next_v1(
                    ctx.ptr(),
                    session.0.as_ptr(),
                    &mut steps,
                    &mut count,
                    &mut round,
                )
            },
            context,
        )?;
        if count == 0 {
            break;
        }
        let chain: Vec<usize> = unsafe { std::slice::from_raw_parts(steps, count as usize) }
            .iter()
            .map(|step| *step as usize)
            .collect();
        let reason = match apply(&chain) {
            Err(reason) => {
                check(
                    unsafe { n4m_transfer_choice_leave_out_v1(ctx.ptr(), session.0.as_ptr()) },
                    context,
                )?;
                Some(reason.to_string())
            }
            Ok((source, target)) => {
                let submitted = check(
                    unsafe {
                        n4m_transfer_choice_submit_v1(
                            ctx.ptr(),
                            session.0.as_ptr(),
                            &source.as_ref().raw(),
                            &target.as_ref().raw(),
                        )
                    },
                    context,
                );
                match submitted {
                    Ok(()) => None,
                    Err(error) if error.kind == ErrorKind::NumericalFailure => Some(error.message),
                    Err(error) => return Err(error),
                }
            }
        };
        if let (Some(reason), 1) = (reason, round) {
            left_out.push((chain, reason));
        }
    }
    let mut raw = ptr::null_mut();
    check(
        unsafe { n4m_transfer_choice_result_v1(ctx.ptr(), session.0.as_ptr(), &mut raw) },
        context,
    )?;
    let result = roles::MethodResult::from_owned(raw, ctx)?;
    let measures = |name: &str| -> Result<Vec<Measures>, Error> {
        let table = result.double_matrix(name)?;
        table
            .data
            .chunks(table.cols)
            .map(|row| {
                row.try_into()
                    .map_err(|_| corrupt("the transfer choice has nine measures"))
            })
            .collect()
    };
    let (steps, offsets) = (
        result.int64_vector("chain_steps")?,
        result.int64_vector("chain_offsets")?,
    );
    let chains = offsets
        .windows(2)
        .zip(result.double_matrix("scores")?.data)
        .zip(measures("measures")?)
        .map(|((at, score), measures)| RankedChain {
            steps: steps[at[0] as usize..at[1] as usize]
                .iter()
                .map(|step| *step as usize)
                .collect(),
            score,
            measures,
        })
        .collect();
    Ok(TransferRanking {
        chains,
        raw: measures("raw_measures")?[0],
        left_out,
    })
}
