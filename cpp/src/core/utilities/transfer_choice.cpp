// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/utilities/transfer_choice.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

#include "core/common/context.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/utilities/transfer_metrics.h"

namespace n4m::core {

namespace {

enum Measure { kCentroid, kCka, kCovariance, kGrassmann, kRv, kProcrustes, kSpread, kEvrSource, kEvrTarget };
const char* const kNames[TransferChoice::kMeasures] = {
    "centroid_distance", "cka_similarity",       "covariance_similarity",
    "grassmann_distance", "rv_coefficient",      "procrustes_disparity",
    "spread_distance",   "evr_source",           "evr_target"};

// Below this, a distance or a share of variance is nothing.
constexpr double kNothing = 1e-10;

n4m_status_t refuse(n4m_context_t* ctx, const char* text,
                    n4m_status_t status = N4M_ERR_INVALID_ARGUMENT) {
    ctx->set_error(text);
    return status;
}

bool finite(const n4m_matrix_view_t& x) {
    const auto* values = static_cast<const double*>(x.data);
    return std::all_of(values, values + x.rows * x.cols, [](double v) { return std::isfinite(v); });
}

TransferCandidate savgol(std::int64_t window, std::int64_t deriv) {
    return {"preprocessing.derivatives.savitzky_golay",
            {{"window_length", nullptr, window},
             {"polyorder", nullptr, 3},
             {"deriv", nullptr, deriv},
             {"mode", "interp", 0}}};
}

}  // namespace

const std::vector<TransferCandidate>& default_transfer_candidates() {
    static const std::vector<TransferCandidate> candidates = {
        {"preprocessing.scatter.snv", {}},
        {"preprocessing.scatter.robust_snv", {}},
        {"preprocessing.scatter.msc", {}},
        {"preprocessing.scatter.emsc", {}},
        {"preprocessing.scatter.area_normalization", {}},
        {"preprocessing.baselines.detrend", {}},
        {"preprocessing.derivatives.first_derivative", {}},
        {"preprocessing.derivatives.second_derivative", {}},
        savgol(11, 0),
        savgol(15, 0),
        savgol(11, 1),
        savgol(15, 1),
        savgol(11, 2),
        {"preprocessing.smoothing.gaussian", {{"order", nullptr, 1}, {"sigma", nullptr, 2}}},
        {"preprocessing.smoothing.gaussian", {{"order", nullptr, 2}, {"sigma", nullptr, 2}}},
        {"preprocessing.wavelets.haar", {}},
        {"preprocessing.wavelets.wavelet", {{"family", "sym4", 0}}},
        {"preprocessing.wavelets.wavelet", {{"family", "coif1", 0}}},
    };
    return candidates;
}

const std::vector<std::string>& default_transfer_candidate_texts() {
    static const std::vector<std::string> texts = [] {
        std::vector<std::string> made;
        for (const TransferCandidate& candidate : default_transfer_candidates()) {
            std::string text = std::string("{\"method_id\":\"") + candidate.method_id + "\",\"params\":{";
            for (std::size_t i = 0; i < candidate.settings.size(); ++i) {
                const TransferSetting& s = candidate.settings[i];
                text += std::string(i ? "," : "") + "\"" + s.name + "\":";
                text += s.choice ? "\"" + std::string(s.choice) + "\"" : std::to_string(s.number);
            }
            made.push_back(text + "}}");
        }
        return made;
    }();
    return texts;
}

n4m_status_t TransferChoice::measure(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                                     const n4m_matrix_view_t& target, Measures& out) const {
    if (source.dtype != N4M_DTYPE_F64 || target.dtype != N4M_DTYPE_F64)
        return refuse(ctx, "source and target must be F64", N4M_ERR_DTYPE_MISMATCH);
    if (source.cols != target.cols || source.cols < 1)
        return refuse(ctx, "source and target must have the same columns", N4M_ERR_SHAPE_MISMATCH);
    std::vector<double> source_rows, target_rows;
    const auto s = estimator::contiguous_view(source, source_rows);
    const auto t = estimator::contiguous_view(target, target_rows);
    if (!finite(s) || !finite(t))
        return refuse(ctx, "the spectra contain NaN or Inf", N4M_ERR_NUMERICAL_FAILURE);
    n4m_transfer_metrics_result_t m{};
    // Trustworthiness describes a projection and has no part in the choice: its
    // number of neighbours is not used.
    const n4m_status_t st = n4m_transfer_metrics_compute_impl(
        static_cast<const double*>(s.data), s.rows, s.cols, static_cast<const double*>(t.data),
        t.rows, t.cols,
        static_cast<std::int32_t>(
            std::min<std::int64_t>(options_.n_components, std::numeric_limits<std::int32_t>::max())),
        10, options_.seed, 0, 0, &m);
    if (st == N4M_ERR_OUT_OF_MEMORY) return refuse(ctx, "out of memory", st);
    if (st != N4M_OK)
        return refuse(ctx, "the measures of the spectra failed", N4M_ERR_NUMERICAL_FAILURE);
    out = {m.centroid_distance,  m.cka_similarity,       m.covariance_similarity,
           m.grassmann_distance, m.rv_coefficient,       m.procrustes_disparity,
           m.spread_distance,    m.evr_source,           m.evr_target};
    return N4M_OK;
}

// Higher is better. A distance counts by the part of it that the steps remove,
// from -1 to 1. False when a measure that it needs is not finite.
bool TransferChoice::score(const Measures& own, double& out) const {
    for (const Measure m : {kCentroid, kSpread, kEvrSource})
        if (!std::isfinite(own[m]) || !std::isfinite(raw_[m])) return false;
    const auto removed = [&](Measure m) {
        if (raw_[m] < kNothing) return -std::min(own[m], 1.0);
        return std::clamp((raw_[m] - own[m]) / raw_[m], -1.0, 1.0);
    };
    // Spectra without variance have nothing to lose.
    const double kept = raw_[kEvrSource] < kNothing
                            ? (own[kEvrSource] < kNothing ? 1.0 : 0.0)
                            : std::min(own[kEvrSource] / raw_[kEvrSource], 1.0);
    const double alike = std::isfinite(own[kCovariance]) ? own[kCovariance] : 0.0;
    out = options_.centroid_weight * removed(kCentroid) + options_.covariance_weight * alike +
          options_.spread_weight * removed(kSpread) + options_.evr_weight * kept;
    return std::isfinite(out);
}

n4m_status_t TransferChoice::start(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                                   const n4m_matrix_view_t& target, std::vector<Chain> candidates,
                                   const n4m_transfer_choice_options_v1_t& options) {
    options_ = options;
    if (options.n_components < 1 || options.depth < 1 || options.keep < 1)
        return refuse(ctx, "n_components, depth and keep start at 1");
    for (const double w : {options.centroid_weight, options.covariance_weight,
                           options.spread_weight, options.evr_weight})
        if (!std::isfinite(w)) return refuse(ctx, "the weights must be finite");
    if (source.rows < 2 || target.rows < 2)
        return refuse(ctx, "the choice compares two instruments and needs two rows of each");
    n_source_ = source.rows;
    n_target_ = target.rows;
    const n4m_status_t st = measure(ctx, source, target, raw_);
    double own = 0.0;
    if (st != N4M_OK) return st;
    if (!score(raw_, own))
        return refuse(ctx, "a measure of the spectra without a step is not finite",
                      N4M_ERR_NUMERICAL_FAILURE);
    for (Chain& candidate : candidates)
        if (!candidate.empty()) pending_.push_back(std::move(candidate));
    // No step at all is always a candidate.
    if (pending_.empty()) next_round();
    return N4M_OK;
}

const Chain* TransferChoice::next() {
    return complete_ ? nullptr : &pending_[at_];
}

void TransferChoice::sort_ranking() {
    std::stable_sort(ranking_.begin(), ranking_.end(), [](const Ranked& a, const Ranked& b) {
        // +0 comes before -0.
        return a.score > b.score ||
               (a.score == b.score && !std::signbit(a.score) && std::signbit(b.score));
    });
}

void TransferChoice::next_round() {
    if (round_ == 1) {
        double own = 0.0;
        score(raw_, own);
        ranking_.push_back({{}, own, raw_});
        sort_ranking();
        for (const Ranked& ranked : ranking_)
            if (!ranked.steps.empty() && static_cast<std::int64_t>(best_.size()) < options_.keep)
                best_.push_back(ranked.steps);
        scored_ = best_;
    }
    pending_.clear();
    at_ = 0;
    if (round_ < options_.depth) {
        for (const Chain& start : scored_) {
            for (const Chain& added : best_) {
                // A chain does not take a candidate again.
                if (std::all_of(added.begin(), added.end(), [&](std::int64_t step) {
                        return std::find(start.begin(), start.end(), step) != start.end();
                    }))
                    continue;
                Chain longer = start;
                longer.insert(longer.end(), added.begin(), added.end());
                pending_.push_back(std::move(longer));
            }
        }
    }
    scored_.clear();
    ++round_;
    if (pending_.empty()) {
        sort_ranking();
        complete_ = true;
    }
}

n4m_status_t TransferChoice::submit(n4m_context_t* ctx, const n4m_matrix_view_t& source,
                                    const n4m_matrix_view_t& target) {
    if (complete_) return refuse(ctx, "the search is complete: there is no chain to submit");
    if (source.rows != n_source_ || target.rows != n_target_)
        return refuse(ctx, "a chain must keep the rows of both instruments", N4M_ERR_SHAPE_MISMATCH);
    Ranked ranked{pending_[at_], 0.0, {}};
    n4m_status_t st = measure(ctx, source, target, ranked.measures);
    if (st == N4M_OK && !score(ranked.measures, ranked.score))
        st = refuse(ctx, "a measure of it is not finite", N4M_ERR_NUMERICAL_FAILURE);
    if (st == N4M_OK) {
        scored_.push_back(ranked.steps);
        ranking_.push_back(std::move(ranked));
    }
    if (st == N4M_OK || st == N4M_ERR_NUMERICAL_FAILURE) leave_out();
    return st;
}

void TransferChoice::leave_out() {
    if (!complete_ && ++at_ == pending_.size()) next_round();
}

n4m_status_t TransferChoice::result(n4m_context_t* ctx, n4m_method_result_t** out) const {
    if (!complete_) return refuse(ctx, "the search is not complete");
    auto result = std::make_unique<n4m_method_result_s>();
    const auto n = static_cast<std::int64_t>(ranking_.size());
    std::vector<double> scores, measures;
    std::vector<std::int64_t> steps, offsets{0};
    for (const Ranked& ranked : ranking_) {
        scores.push_back(ranked.score);
        measures.insert(measures.end(), ranked.measures.begin(), ranked.measures.end());
        steps.insert(steps.end(), ranked.steps.begin(), ranked.steps.end());
        offsets.push_back(static_cast<std::int64_t>(steps.size()));
    }
    result->set_double_matrix("scores", std::move(scores), n, 1);
    result->set_double_matrix("measures", std::move(measures), n, kMeasures);
    result->set_double_matrix("raw_measures", {raw_.begin(), raw_.end()}, 1, kMeasures);
    result->set_string_vector("measure_names", {std::begin(kNames), std::end(kNames)});
    result->set_int64_vector("chain_steps", std::move(steps));
    result->set_int64_vector("chain_offsets", std::move(offsets));
    *out = result.release();
    return N4M_OK;
}

}  // namespace n4m::core
