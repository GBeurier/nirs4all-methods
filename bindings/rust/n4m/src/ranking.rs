//! Native model-comparison statistics.

use super::*;

/// Native ranking method. Blocks and candidate columns are supplied by the caller.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankingMethod {
    AverageRank = 0,
    Elo = 1,
    BradleyTerry = 2,
    TrueSkill1v1 = 3,
    WengLinBradleyTerry = 4,
}

/// Ranking options initialized from the native owner defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RankingOptions {
    struct_size: u64,
    pub method: RankingMethod,
    higher_is_better: i32,
    pub tie_tolerance: f64,
    pub initial_mean: f64,
    pub k_factor: f64,
    pub elo_scale: f64,
    pub prior_sigma: f64,
    pub beta: f64,
    pub dynamics: f64,
    pub draw_margin: f64,
    pub regularization: f64,
    pub convergence_tolerance: f64,
    pub max_iterations: i64,
}

const _: () = assert!(std::mem::size_of::<RankingOptions>() == 104);
const _: () = assert!(std::mem::offset_of!(RankingOptions, tie_tolerance) == 16);
const _: () = assert!(std::mem::offset_of!(RankingOptions, max_iterations) == 96);

impl RankingOptions {
    pub fn new(method: RankingMethod) -> Result<Self, Error> {
        ensure_abi()?;
        let mut options = std::mem::MaybeUninit::<Self>::uninit();
        check(
            unsafe { n4m_ranking_options_init_v1(options.as_mut_ptr()) },
            None,
        )?;
        let mut options = unsafe { options.assume_init() };
        options.method = method;
        Ok(options)
    }

    pub fn set_higher_is_better(&mut self, value: bool) {
        self.higher_is_better = i32::from(value);
    }
}

/// One result in input candidate-column order.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateRank {
    pub score: Option<f64>,
    pub posterior_sd: Option<f64>,
    pub mean_rank: Option<f64>,
    pub observations: usize,
    pub matches: usize,
    pub connected_component: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    pub global_rank: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankingResult {
    pub candidates: Vec<CandidateRank>,
    pub blocks: usize,
    pub complete_blocks: usize,
    pub pair_count: usize,
    pub components: usize,
    pub friedman_statistic: Option<f64>,
    pub friedman_degrees_of_freedom: Option<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub friedman_p_value: Option<f64>,
}

/// Rank comparable blocks. The required presence mask is row-major even for
/// a strided score view. Missing scores may be nonfinite.
pub fn rank(
    scores: MatrixRef<'_>,
    present: &[u8],
    options: &RankingOptions,
) -> Result<RankingResult, Error> {
    const FIELDS: usize = 10;
    if scores.rows() == 0
        || scores.cols() == 0
        || scores.rows().checked_mul(scores.cols()) != Some(present.len())
    {
        return Err(invalid("ranking mask must match a nonempty score matrix"));
    }
    let size = scores
        .cols()
        .checked_mul(FIELDS)
        .and_then(|size| i64::try_from(size).ok())
        .ok_or_else(|| invalid("ranking result exceeds C ABI range"))?;
    ensure_abi()?;
    let mut candidates = vec![0.0; size as usize];
    let mut summary = [0.0; 9];
    check(
        unsafe {
            n4m_ranking_compute_v1(
                &scores.raw(),
                present.as_ptr(),
                options,
                candidates.as_mut_ptr(),
                size,
                summary.as_mut_ptr(),
                summary.len() as i64,
            )
        },
        None,
    )?;
    let optional = |value: f64| value.is_finite().then_some(value);
    Ok(RankingResult {
        candidates: candidates
            .chunks_exact(FIELDS)
            .map(|row| CandidateRank {
                score: optional(row[0]),
                posterior_sd: optional(row[1]),
                mean_rank: optional(row[2]),
                observations: row[3] as usize,
                matches: row[4] as usize,
                connected_component: row[5] as usize,
                wins: row[6] as usize,
                ties: row[7] as usize,
                losses: row[8] as usize,
                global_rank: optional(row[9]),
            })
            .collect(),
        blocks: summary[0] as usize,
        complete_blocks: summary[1] as usize,
        pair_count: summary[2] as usize,
        components: summary[3] as usize,
        friedman_statistic: optional(summary[4]),
        friedman_degrees_of_freedom: optional(summary[5]),
        converged: summary[6] != 0.0,
        iterations: summary[7] as usize,
        friedman_p_value: optional(summary[8]),
    })
}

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
