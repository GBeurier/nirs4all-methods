// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/preprocessing/scatter/vsn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "core/common/svd.h"

namespace n4m::core {
namespace {

constexpr int kMaxOrder = 5;
constexpr double kEps = std::numeric_limits<double>::epsilon();

std::size_t offset(n4m_matrix_view_t x, std::size_t i, std::size_t j) {
    return i * static_cast<std::size_t>(x.row_stride) + j * static_cast<std::size_t>(x.col_stride);
}

double value(n4m_matrix_view_t x, std::size_t i, std::size_t j) {
    return static_cast<const double*>(x.data)[offset(x, i, j)];
}

bool finite(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(), [](double x) {
        return std::isfinite(x);
    });
}

double sample_sd(const std::vector<double>& values) {
    const double mean =
        std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
    double sum = 0;
    for (double x : values)
        sum += (x - mean) * (x - mean);
    return std::sqrt(sum / static_cast<double>(values.size() - 1));
}

std::vector<double> polynomial_basis(std::size_t width, std::size_t degree_count) {
    std::vector<double> basis(width * degree_count);
    for (std::size_t j = 0; j < width; ++j) {
        double power = 1;
        for (std::size_t h = 0; h < degree_count; ++h) {
            basis[j * degree_count + h] = power;
            power *= static_cast<double>(j + 1);
        }
    }
    return basis;
}

double rank_cutoff(double norm, std::size_t dimension) {
    return static_cast<double>(dimension)
           * (std::nextafter(norm, std::numeric_limits<double>::infinity()) - norm);
}

using Row = std::array<double, kMaxOrder>;
using Square = std::array<double, kMaxOrder * kMaxOrder>;

bool fit_candidate(Square matrix, Row& rhs, std::size_t q) {
    if (q == 1) {
        if (std::abs(matrix[0]) <= rank_cutoff(std::abs(matrix[0]), 1))
            return false;
        rhs[0] /= matrix[0];
        return std::isfinite(rhs[0]);
    }

    // Test rank before solving. Keep interpolation rounding independent of the
    // singular vectors, particularly for samples exactly on the tolerance.
    Square working = matrix, left{}, right{};
    Row singular{};
    const auto dimension = static_cast<std::int64_t>(q);
    if (n4m_svd_compact(
            working.data(), dimension, dimension, left.data(), singular.data(), right.data())
            != N4M_OK
        || singular[q - 1] <= rank_cutoff(singular[0], q))
        return false;
    if (q == 2) {
        const double slope = (rhs[0] - rhs[1]) / (matrix[0] - matrix[2]);
        rhs[1] = rhs[0] - slope * matrix[0];
        rhs[0] = slope;
        return std::isfinite(rhs[0]) && std::isfinite(rhs[1]);
    }
    // Partial pivoting on the accepted square interpolation system.
    for (std::size_t col = 0; col < q; ++col) {
        std::size_t pivot = col;
        for (std::size_t i = col + 1; i < q; ++i) {
            if (std::abs(matrix[i * q + col]) > std::abs(matrix[pivot * q + col]))
                pivot = i;
        }
        if (matrix[pivot * q + col] == 0)
            return false;
        for (std::size_t j = col; j < q; ++j)
            std::swap(matrix[col * q + j], matrix[pivot * q + j]);
        std::swap(rhs[col], rhs[pivot]);
        for (std::size_t i = col + 1; i < q; ++i) {
            const double factor = matrix[i * q + col] / matrix[col * q + col];
            for (std::size_t j = col + 1; j < q; ++j)
                matrix[i * q + j] -= factor * matrix[col * q + j];
            rhs[i] -= factor * rhs[col];
        }
    }
    for (std::size_t i = q; i-- > 0;) {
        for (std::size_t j = i + 1; j < q; ++j)
            rhs[i] -= matrix[i * q + j] * rhs[j];
        rhs[i] /= matrix[i * q + i];
        if (!std::isfinite(rhs[i]))
            return false;
    }
    return true;
}

// Writes the prediction coefficients[0] x + sum_h coefficients[h] term_h and returns the
// number of variables with a residual of at most `threshold`.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline std::size_t count_consensus(const double* coefficients, std::size_t q, const double* x,
                                   const double* terms, const double* observed, double threshold,
                                   std::size_t width, double* predicted) {
    for (std::size_t j = 0; j < width; ++j) predicted[j] = coefficients[0] * x[j];
    for (std::size_t h = 1; h < q; ++h) {
        const double* term = terms + (h - 1) * width;
        for (std::size_t j = 0; j < width; ++j) predicted[j] += coefficients[h] * term[j];
    }
    std::int64_t count = 0;
    for (std::size_t j = 0; j < width; ++j) {
        count += std::abs(predicted[j] - observed[j]) <= threshold ? 1 : 0;
    }
    return static_cast<std::size_t>(count);
}

#if defined(__GNUC__) && defined(__x86_64__)
// No fused multiply-add: it would change the bits.
__attribute__((target("avx2"))) std::size_t count_consensus_avx2(
    const double* coefficients, std::size_t q, const double* x, const double* terms,
    const double* observed, double threshold, std::size_t width, double* predicted) {
    return count_consensus(coefficients, q, x, terms, observed, threshold, width, predicted);
}
#endif

std::size_t consensus(const Row& coefficients, std::size_t q, const std::vector<double>& x,
                      const std::vector<double>& terms, const std::vector<double>& observed,
                      double threshold, std::vector<double>& predicted) {
#if defined(__GNUC__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) {
        return count_consensus_avx2(coefficients.data(), q, x.data(), terms.data(),
                                    observed.data(), threshold, x.size(), predicted.data());
    }
#endif
    return count_consensus(coefficients.data(), q, x.data(), terms.data(), observed.data(),
                           threshold, x.size(), predicted.data());
}

n4m_status_t estimate_weights(Context& ctx,
                              n4m_matrix_view_t X,
                              const VsnState& setting,
                              const VsnConfig& config,
                              DrawSource& draws,
                              std::vector<double>& weights) {
    const auto q = static_cast<std::size_t>(setting.q);
    const auto width = static_cast<std::size_t>(X.cols);
    const auto basis = polynomial_basis(width, q - 1);
    std::vector<double> terms(width * (q - 1));  // one basis function per row
    for (std::size_t j = 0; j < width; ++j) {
        for (std::size_t h = 0; h + 1 < q; ++h) terms[h * width + j] = basis[j * (q - 1) + h];
    }
    std::vector<double> observed(width), predictors(width), predicted(width);
    if (setting.sampled_pair() && X.rows == 1) {
        weights.assign(width, 1.0);
        return N4M_OK;
    }
    std::vector<std::int64_t> counts(width);
    std::vector<unsigned char> best(width);
    // A residual below the tolerance is at most the number just before it.
    const double threshold = config.consensus_threshold == N4M_VSN_CONSENSUS_INCLUSIVE
                                 ? setting.tolerance
                                 : std::nextafter(setting.tolerance, 0.0);
    std::vector<std::int64_t> pair, subset;
    for (int i = 0; i < setting.pairs; ++i) {
        auto status =
            draws.distinct(ctx, "vsn.spectrum_pair", 2, static_cast<std::size_t>(X.rows), {}, pair);
        if (status != N4M_OK)
            return status;
        const auto response = static_cast<std::size_t>(pair[0]);
        const auto predictor = static_cast<std::size_t>(pair[1]);
        std::size_t best_score = 0;
        std::size_t left = 0, right = 0;
        for (std::size_t j = 0; j < width; ++j) {
            observed[j] = value(X, response, j);
            predictors[j] = value(X, predictor, j);
        }
        if (setting.sampled_pair()) {
            bool distinct = false;
            for (std::size_t j = 0; j < width; ++j)
                distinct |= value(X, response, j) != value(X, predictor, j);
            if (!distinct) {
                ctx.set_error("nirapi VSN would retry indefinitely on identical spectra");
                return N4M_ERR_NUMERICAL_FAILURE;
            }
        }
        for (int attempt = 0; attempt < setting.iterations; ++attempt) {
            status = draws.distinct(ctx, "vsn.variable_subset", q, width, {}, subset);
            if (status != N4M_OK)
                return status;
            if (setting.sampled_pair()) {
                const auto a = static_cast<std::size_t>(subset[0]);
                const auto b = static_cast<std::size_t>(subset[1]);
                const double x = value(X, response, b);
                const double delta = x - value(X, predictor, b);
                if (delta == 0) {
                    --attempt;
                    continue;
                }
                const double slope = (value(X, response, a) - value(X, predictor, a)) / delta;
                const double intercept = value(X, response, a) - slope * x;
                std::size_t score = 0;
                for (std::size_t j = 0; j < width; ++j)
                    score += std::abs(value(X, response, j) - slope * x - intercept) < setting.tolerance;
                if (score > best_score) {
                    best_score = score;
                    left = a;
                    right = b;
                }
                continue;
            }
            Square design{};
            Row coefficients{};
            for (std::size_t k = 0; k < q; ++k) {
                const auto j = static_cast<std::size_t>(subset[k]);
                design[k * q] = value(X, predictor, j);
                for (std::size_t h = 1; h < q; ++h)
                    design[k * q + h] = basis[j * (q - 1) + h - 1];
                coefficients[k] = value(X, response, j);
            }
            if (!fit_candidate(design, coefficients, q))
                continue;
            const std::size_t score = consensus(coefficients, q, predictors, terms, observed,
                                                threshold, predicted);
            if (score > best_score) {
                best_score = score;
                for (std::size_t j = 0; j < width; ++j)
                    best[j] = std::abs(predicted[j] - observed[j]) <= threshold;
            }
        }
        if (setting.sampled_pair()) {
            ++counts[left];
            ++counts[right];
            continue;
        }
        if (best_score == 0) {
            if (config.empty_consensus == N4M_VSN_EMPTY_CONSENSUS_REFUSE) {
                ctx.set_errorf("VSN pair %d has no valid consensus (order %d)", i, setting.q);
                return N4M_ERR_NUMERICAL_FAILURE;
            }
            std::fill(best.begin(), best.end(), static_cast<unsigned char>(1));
        }
        for (std::size_t j = 0; j < width; ++j)
            counts[j] += best[j];
    }
    // sum(ind) reduces the only non-singleton dimension of a one-pair
    // matrix. Broadcast its scalar only for the correction and state storage.
    if (setting.scalar_weight()) {
        weights.assign(width, std::accumulate(counts.begin(), counts.end(), 0.0));
        return N4M_OK;
    }
    weights.resize(width);
    for (std::size_t j = 0; j < width; ++j) {
        weights[j] = static_cast<double>(counts[j]) / setting.pairs;
    }
    return N4M_OK;
}

// Factor the weighted design directly. The Gram matrix squares its condition
// number. Rescaling the polynomial coordinate preserves the fitted subspace
// when all terms are identifiable. Keep the original monomials for a sparse
// consensus so the minimum-norm extension to unobserved wavelengths is unchanged.
n4m_status_t prepare_projection(VsnState& state, std::size_t width, bool emsc) {
    const auto baseline = static_cast<std::size_t>(state.q - 1);
    const auto cols = baseline + (emsc ? 1 : 0);
    const auto rows = width;
    const bool rescale = !emsc &&
        std::count_if(state.probabilities.begin(), state.probabilities.end(),
                      [](double p) { return p > 0; }) >= static_cast<std::ptrdiff_t>(cols);
    std::vector<double> matrix(rows * cols);
    for (std::size_t j = 0; j < width; ++j) {
        const double weight = std::sqrt(state.probabilities[j]);
        if (emsc)
            matrix[j * cols] = weight * state.reference[j];
        const double x = 2.0 * static_cast<double>(j) / static_cast<double>(width - 1) - 1.0;
        double power = 1;
        for (std::size_t h = 0; h < baseline; ++h) {
            double& term = state.basis[j * baseline + h];
            if (rescale)
                term = power;
            matrix[j * cols + h + (emsc ? 1 : 0)] = weight * term;
            power *= x;
        }
    }
    std::vector<double> left(matrix.size()), right(cols * cols), singular(cols);
    auto status = n4m_svd_compact(matrix.data(),
                                  static_cast<std::int64_t>(rows),
                                  static_cast<std::int64_t>(cols),
                                  left.data(),
                                  singular.data(),
                                  right.data());
    if (status != N4M_OK)
        return status;
    const double cutoff = rank_cutoff(singular[0], rows);
    if (emsc && singular.back() <= cutoff)
        return N4M_ERR_NUMERICAL_FAILURE;

    state.coefficients.assign(rows * cols, 0);
    for (std::size_t j = 0; j < rows; ++j) {
        for (std::size_t k = 0; k < cols && singular[k] > cutoff; ++k) {
            double observation = left[j * cols + k] / singular[k];
            observation *= std::sqrt(state.probabilities[j]);
            for (std::size_t h = 0; h < cols; ++h) {
                state.coefficients[j * cols + h] += right[k * cols + h] * observation;
            }
        }
    }
    return finite(state.coefficients) ? N4M_OK : N4M_ERR_NUMERICAL_FAILURE;
}

}  // namespace

int vsn_correction(const VsnConfig& config, int q) {
    if (config.correction != N4M_VSN_CORRECTION_AUTO)
        return config.correction;
    if (q == 2)
        return N4M_VSN_WEIGHTED_SNV;
    if (q == 1 || config.polynomial_correction == N4M_VSN_POLYNOMIAL_WEIGHTED_DETREND_SNV)
        return N4M_VSN_WEIGHTED_DETREND_SNV;
    return N4M_VSN_WEIGHTED_EMSC;
}

n4m_status_t validate_vsn_config(const VsnConfig& c) {
    if (c.normalization >= Normalization::sampled_pair &&
        (c.q != 2 || c.power != 1 || c.tolerance <= 0 ||
         (c.correction != N4M_VSN_CORRECTION_AUTO && c.correction != N4M_VSN_WEIGHTED_SNV)))
        return N4M_ERR_INVALID_ARGUMENT;
    if (c.q < 0 || c.q > kMaxOrder || c.pairs < 0 || c.iterations < 0 || !std::isfinite(c.tolerance)
        || c.tolerance < 0 || !std::isfinite(c.power) || c.power <= 0
        || c.correction < N4M_VSN_CORRECTION_AUTO || c.correction > N4M_VSN_WEIGHTED_DETREND_SNV
        || !finite(c.reference))
        return N4M_ERR_INVALID_ARGUMENT;
    if (c.correction == N4M_VSN_WEIGHTED_SNV && c.q != 2)
        return N4M_ERR_INVALID_ARGUMENT;
    if (!c.reference.empty() && c.correction != N4M_VSN_WEIGHTED_EMSC
        && (c.q == 0 || vsn_correction(c, c.q) != N4M_VSN_WEIGHTED_EMSC)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

n4m_status_t prepare_vsn_correction(VsnState& state) {
    const auto width = state.raw_weights.size();
    state.effective_weights.resize(width);
    state.probabilities.resize(width);
    for (std::size_t j = 0; j < width; ++j) {
        const double w = state.raw_weights[j];
        const double upper = state.scalar_weight() ? static_cast<double>(width)
                                                   : (state.sampled_pair() ? 2.0 : 1.0);
        if (!std::isfinite(w) || w < 0 || w > upper ||
            (state.scalar_weight() && w != state.raw_weights.front()))
            return N4M_ERR_NUMERICAL_FAILURE;
        state.effective_weights[j] = std::pow(w, state.power);
    }
    state.weight_sum =
        std::accumulate(state.effective_weights.begin(), state.effective_weights.end(), 0.0);
    if (state.scalar_weight())
        state.weight_sum = state.effective_weights.front();
    if (!(state.weight_sum > 0) || !std::isfinite(state.weight_sum)) {
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    for (std::size_t j = 0; j < width; ++j) {
        state.probabilities[j] = state.sampled_pair() ? state.effective_weights[j]
            : state.effective_weights[j] / state.weight_sum;
    }
    const bool emsc = state.correction == N4M_VSN_WEIGHTED_EMSC;
    if (!emsc && (state.q == 1 || state.correction == N4M_VSN_WEIGHTED_SNV)) {
        return N4M_OK;
    }
    state.basis = polynomial_basis(width, static_cast<std::size_t>(state.q - 1));
    return prepare_projection(state, width, emsc);
}

n4m_status_t fit_vsn(
    Context& ctx, const VsnConfig& config, n4m_matrix_view_t X, DrawSource& draws, VsnState& out) {
    if (config.normalization == Normalization::matrix_reduction &&
        ((config.q == 0) != (config.tolerance == 0) ||
         (config.prompted && (config.q == 0 || config.tolerance == 0)))) {
        ctx.set_error("MBA-GUI VSN leaves w undefined with mixed automatic and explicit controls");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if (X.rows < (config.normalization >= Normalization::sampled_pair ? 1 : 2) || X.cols < 2 || X.cols < config.q
        || (!config.reference.empty()
            && config.reference.size() != static_cast<std::size_t>(X.cols))) {
        ctx.set_error("VSN calibration shape does not support the requested model or reference");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const auto width = static_cast<std::size_t>(X.cols);
    const auto rows = static_cast<std::size_t>(X.rows);
    double mean = 0;
    for (std::size_t j = 0; j < width; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            const double x = value(X, i, j);
            if (!std::isfinite(x)) {
                ctx.set_error("VSN calibration spectra must be finite");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (config.tolerance == 0)
                mean += x;
        }
    }
    double center = config.tolerance;
    if (center == 0) {
        const double count = static_cast<double>(X.rows) * static_cast<double>(X.cols);
        mean /= count;
        double squares = 0;
        for (std::size_t j = 0; j < width; ++j) {
            for (std::size_t i = 0; i < rows; ++i) {
                const double centered = value(X, i, j) - mean;
                squares += centered * centered;
            }
        }
        center = std::sqrt(squares / (count - 1)) / 100;
    }
    if (!(center > 0) || !std::isfinite(center)) {
        ctx.set_error("VSN cannot resolve a finite positive tolerance from calibration spectra");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    VsnState setting;
    setting.normalization = config.normalization;
    setting.pairs =
        config.pairs > 0 ? config.pairs : static_cast<int>(std::round(200 * std::log10(X.rows)));
    setting.iterations = config.iterations > 0
                             ? config.iterations
                             : static_cast<int>(std::round(100 * std::log10(X.cols)));
    setting.power = config.power;
    VsnState winner;
    double best = -1;
    const int first_q = config.q > 0 ? config.q : 1;
    const int last_q =
        config.q > 0 ? config.q : static_cast<int>(std::min<std::int64_t>(kMaxOrder, X.cols));
    const int grid_size = config.tolerance > 0 ? 1 : 9;
    for (int t = 0; t < grid_size; ++t) {
        setting.tolerance = grid_size == 1 ? center : center * std::pow(10.0, -2 + 0.5 * t);
        if (!(setting.tolerance > 0) || !std::isfinite(setting.tolerance)) {
            ctx.set_error("VSN automatic tolerance grid exceeds the floating-point range");
            return N4M_ERR_NUMERICAL_FAILURE;
        }
        for (int q = first_q; q <= last_q; ++q) {
            setting.q = q;
            auto status = estimate_weights(ctx, X, setting, config, draws, setting.raw_weights);
            if (status != N4M_OK)
                return status;
            const double score = sample_sd(setting.raw_weights);
            // The search draws run tolerance-first, but MATLAB resolves ties
            // in column-major score order: q first, then tolerance.
            if (score > best || (score == best && q < winner.q)) {
                best = score;
                winner = setting;
            }
        }
    }
    winner.correction = vsn_correction(config, winner.q);
    if (winner.correction == N4M_VSN_WEIGHTED_EMSC) {
        winner.reference = config.reference;
        if (winner.reference.empty()) {
            winner.reference.resize(width);
            for (std::size_t j = 0; j < width; ++j) {
                for (std::size_t i = 0; i < rows; ++i) {
                    winner.reference[j] += value(X, i, j) / static_cast<double>(X.rows);
                }
            }
        }
    }
    auto status = prepare_vsn_correction(winner);
    if (status != N4M_OK) {
        ctx.set_error("VSN weights or reference give a degenerate correction");
        return status;
    }
    out = std::move(winner);
    return N4M_OK;
}

n4m_status_t transform_vsn(const VsnState& state, n4m_matrix_view_t X, n4m_matrix_view_t out) {
    const auto width = state.raw_weights.size();
    if (static_cast<std::size_t>(X.cols) != width || out.cols != X.cols || out.rows != X.rows) {
        return N4M_ERR_SHAPE_MISMATCH;
    }
    const auto rows = static_cast<std::size_t>(X.rows);
    const bool emsc = state.correction == N4M_VSN_WEIGHTED_EMSC;
    const auto baseline = static_cast<std::size_t>(state.q - 1);
    const auto terms = baseline + (emsc ? 1 : 0);
    std::vector<double> row(width), weighted(width);
    for (std::size_t i = 0; i < rows; ++i) {
        double weighted_magnitude = 0;
        for (std::size_t j = 0; j < width; ++j) {
            row[j] = value(X, i, j);
            if (!std::isfinite(row[j]))
                return N4M_ERR_INVALID_ARGUMENT;
            weighted_magnitude =
                std::max(weighted_magnitude, std::abs(state.effective_weights[j] * row[j]));
        }
        double scale = 1;
        if (state.correction == N4M_VSN_WEIGHTED_SNV) {
            // A common offset cancels in a normalized weighted mean. Remove
            // it before accumulating so a weak spectrum retains its contrast.
            // Sampled-pair and scalar reductions have different weight sums.
            if (state.normalization == Normalization::matrix_reduction && !state.scalar_weight()) {
                const double origin = row.front();
                for (double& x : row)
                    x -= origin;
            }
            double mean =
                std::inner_product(row.begin(), row.end(), state.probabilities.begin(), 0.0);
            if (state.sampled_pair() || state.scalar_weight())
                mean /= static_cast<double>(width);
            for (double& x : row)
                x -= mean;
        } else if (terms > 0) {
            Row coeff{};
            for (std::size_t j = 0; j < width; ++j) {
                for (std::size_t h = 0; h < terms; ++h) {
                    coeff[h] += row[j] * state.coefficients[j * terms + h];
                }
            }
            for (std::size_t j = 0; j < width; ++j) {
                double baseline_value = 0;
                for (std::size_t h = 0; h < baseline; ++h) {
                    baseline_value += coeff[h + (emsc ? 1 : 0)] * state.basis[j * baseline + h];
                }
                row[j] -= baseline_value;
            }
            if (emsc) {
                double reference_scale = 0;
                for (std::size_t j = 0; j < state.reference.size(); ++j) {
                    reference_scale = std::max(
                        reference_scale, std::abs(state.reference[j]) * state.effective_weights[j]);
                }
                scale = coeff[0];
                if (!std::isfinite(scale)
                    || std::abs(scale) * reference_scale <= 8 * kEps * weighted_magnitude) {
                    return N4M_ERR_NUMERICAL_FAILURE;
                }
            }
        }
        if (!emsc) {
            for (std::size_t j = 0; j < width; ++j)
                weighted[j] = row[j] * state.probabilities[j];
            scale = sample_sd(weighted);
            if (state.sampled_pair())
                scale *= std::sqrt(static_cast<double>(width - 1) / static_cast<double>(width));
            if (state.normalization == Normalization::spectral &&
                (!std::isfinite(scale) || scale * state.weight_sum <= 8 * kEps * weighted_magnitude)) {
                return N4M_ERR_NUMERICAL_FAILURE;
            }
        }
        for (std::size_t j = 0; j < width; ++j) {
            double corrected = row[j] / scale;
            if (!emsc && !state.sampled_pair())
                corrected /= state.weight_sum;
            if (state.normalization == Normalization::sampled_pair_integer)
                corrected = std::trunc(corrected);
            if (state.normalization == Normalization::spectral && !std::isfinite(corrected))
                return N4M_ERR_NUMERICAL_FAILURE;
            static_cast<double*>(out.data)[offset(out, i, j)] = corrected;
        }
    }
    return N4M_OK;
}

}  // namespace n4m::core
