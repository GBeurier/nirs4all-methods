// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// TpeSampler (F4) — univariate Tree-structured Parzen Estimator. Per parameter,
// the completed history is split into a "good" set (top γ by score) and the
// rest; l(x)/g(x) are Parzen (KDE) densities over the good/bad numeric values in
// unit space (or Laplace-smoothed category frequencies). n_ei candidates are
// drawn from l and the one maximising l(x)/g(x) is returned. It plugs into the
// base sampler's per-parameter hooks (override_numeric / override_categorical),
// so the base handles constraints, conditions, forced values and sorted tuples.

#include "core/optimization/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace n4m::core::opt {

namespace {
// Adaptive Parzen estimator on [0, 1) of Bergstra et al. (2011): equal weights on a prior
// N(1/2, 1) and on one Gaussian per observation, all truncated to the interval. The width of
// each Gaussian is the larger distance to its neighbours, kept between 1/min(100, n + 1) and 1.
class ParzenEstimator {
  public:
    explicit ParzenEstimator(const std::vector<double>& observed) {
        std::vector<std::pair<double, bool>> centres{{0.5, true}};
        for (const double u : observed) centres.emplace_back(u, false);
        std::stable_sort(centres.begin(), centres.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        const double narrowest = 1.0 / std::min(100.0, static_cast<double>(centres.size()));
        for (std::size_t i = 0; i < centres.size(); ++i) {
            const double centre = centres[i].first;
            const double left = i > 0 ? centre - centres[i - 1].first : centre;
            const double right = i + 1 < centres.size() ? centres[i + 1].first - centre : 1.0 - centre;
            const double width =
                centres[i].second ? 1.0 : std::clamp(std::max(left, right), narrowest, 1.0);
            const double mass = 0.5 * (std::erf((1.0 - centre) / (width * kSqrt2)) +
                                       std::erf(centre / (width * kSqrt2)));
            parts_.push_back({centre, width, 1.0 / (width * mass)});
        }
    }

    double density(double u) const {  // up to the constant shared by all estimators
        double sum = 0.0;
        for (const Part& part : parts_) {
            const double d = (u - part.centre) / part.width;
            sum += part.height * std::exp(-0.5 * d * d);
        }
        return sum / static_cast<double>(parts_.size());
    }

    double draw(n4m_rng* rng) const {
        const auto pick = static_cast<std::size_t>(n4m_rng_next_double(rng) *
                                                   static_cast<double>(parts_.size()));
        const Part& part = parts_[std::min(pick, parts_.size() - 1)];
        double u;
        // Each draw falls inside with a probability of at least one third.
        do {
            u = part.centre + part.width * n4m_rng_next_normal(rng);
        } while (!(u >= 0.0 && u < 1.0));
        return u;
    }

  private:
    static constexpr double kSqrt2 = 1.4142135623730951;
    struct Part {
        double centre, width, height;
    };
    std::vector<Part> parts_;
};
}  // namespace

TpeSampler::TpeSampler(const SearchSpace& space, const n4m_optimizer_options_t& opts)
    : Optimizer(space, opts) {
    (void)space;
    if (opts.n_startup_trials > 0) n_startup_ = opts.n_startup_trials;
}

bool TpeSampler::override_numeric(const ParamSpec& p, double* out) {
    // Completed (unit value, score) history for this axis.
    std::vector<std::pair<double, double>> hist;  // (unit, score)
    for (const auto& up : trials()) {
        if (up->status != N4M_TRIAL_COMPLETED || !up->has_score) continue;
        const TrialParam* tp = up->find(p.name);
        if (tp == nullptr || !tp->active) continue;
        hist.emplace_back(unit_from_numeric(p, tp->value), up->score);
    }
    const int n = static_cast<int>(hist.size());
    if (n < n_startup_ || n < 2) return false;  // random until a splittable history exists

    const bool maximize = direction() == N4M_OPT_MAXIMIZE;
    std::sort(hist.begin(), hist.end(), [maximize](const auto& a, const auto& b) {
        return maximize ? a.second > b.second : a.second < b.second;
    });
    int n_good = static_cast<int>(std::ceil(gamma_ * n));
    if (n_good < 1) n_good = 1;
    if (n_good > n - 1) n_good = n - 1;
    if (n_good < 1 || n_good >= n) return false;  // degenerate split

    std::vector<double> good, bad;
    good.reserve(static_cast<std::size_t>(n_good));
    bad.reserve(static_cast<std::size_t>(n - n_good));
    for (int i = 0; i < n; ++i) {
        (i < n_good ? good : bad).push_back(hist[static_cast<std::size_t>(i)].first);
    }
    const ParzenEstimator l(good), g(bad);
    // Draw n_ei candidates from l and keep the one maximising l/g.
    double best_u = 0.5;
    double best_ratio = -1.0;
    for (std::int32_t e = 0; e < n_ei_; ++e) {
        const double u = l.draw(&rng_);
        const double ratio = l.density(u) / g.density(u);
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best_u = u;
        }
    }
    *out = numeric_from_unit(p, best_u);
    return true;
}

bool TpeSampler::override_categorical(const ParamSpec& p, std::int32_t* out_index) {
    const int K = static_cast<int>(std::max(p.labels.size(), p.num_values.size()));
    if (K <= 0) return false;

    std::vector<std::pair<int, double>> hist;  // (index, score)
    for (const auto& up : trials()) {
        if (up->status != N4M_TRIAL_COMPLETED || !up->has_score) continue;
        const TrialParam* tp = up->find(p.name);
        if (tp == nullptr || !tp->active || tp->cat_index < 0) continue;
        hist.emplace_back(tp->cat_index, up->score);
    }
    const int n = static_cast<int>(hist.size());
    if (n < n_startup_ || n < 2) return false;

    const bool maximize = direction() == N4M_OPT_MAXIMIZE;
    std::sort(hist.begin(), hist.end(), [maximize](const auto& a, const auto& b) {
        return maximize ? a.second > b.second : a.second < b.second;
    });
    int n_good = static_cast<int>(std::ceil(gamma_ * n));
    if (n_good < 1) n_good = 1;
    if (n_good > n - 1) n_good = n - 1;

    std::vector<double> good_ct(static_cast<std::size_t>(K), 1.0);  // Laplace prior
    std::vector<double> bad_ct(static_cast<std::size_t>(K), 1.0);
    for (int i = 0; i < n; ++i) {
        const int idx = hist[static_cast<std::size_t>(i)].first;
        if (idx < 0 || idx >= K) continue;
        (i < n_good ? good_ct : bad_ct)[static_cast<std::size_t>(idx)] += 1.0;
    }
    const double good_tot = static_cast<double>(n_good) + K;
    const double bad_tot = static_cast<double>(n - n_good) + K;
    // Sample a category proportional to l/g (rather than argmax) — TPE-faithful
    // and, crucially, stochastic so the base constraint-retry loop can escape an
    // infeasible categorical combination instead of livelocking on one choice.
    std::vector<double> ratios(static_cast<std::size_t>(K), 0.0);
    double total = 0.0;
    for (int c = 0; c < K; ++c) {
        const double l = good_ct[static_cast<std::size_t>(c)] / good_tot;
        const double g = bad_ct[static_cast<std::size_t>(c)] / bad_tot;
        ratios[static_cast<std::size_t>(c)] = l / g;
        total += ratios[static_cast<std::size_t>(c)];
    }
    int chosen = 0;
    double r = n4m_rng_next_double(&rng_) * total;
    double cum = 0.0;
    for (int c = 0; c < K; ++c) {
        cum += ratios[static_cast<std::size_t>(c)];
        chosen = c;
        if (r <= cum) break;
    }
    *out_index = chosen;
    return true;
}

}  // namespace n4m::core::opt
