// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/common/nonnegative_qp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/common/dense.h"

namespace n4m::core::detail {

n4m_status_t solve_nonnegative_qp(std::vector<double> H, const std::vector<double>& c,
                                  WeightSum sum, std::vector<double>& weights) {
    const std::size_t k = c.size();
    const bool simplex = sum == WeightSum::kOne;
    weights.assign(k, 0.0);
    double largest = 0.0;
    for (std::size_t i = 0; i < k; ++i) largest = std::max(largest, H[i * k + i]);
    if (!(largest > 0.0)) {
        if (simplex) weights.assign(k, 1.0 / static_cast<double>(k));
        return N4M_OK;
    }
    for (std::size_t i = 0; i < k; ++i) H[i * k + i] += 1e-12 * largest;
    double largest_linear = 0.0;
    for (const double value : c) largest_linear = std::max(largest_linear, std::fabs(value));
    const double tolerance = 1e-12 * (simplex ? std::max(largest, largest_linear) : largest_linear);

    std::vector<std::size_t> active;
    if (simplex) {  // the best single variable
        std::size_t start = 0;
        for (std::size_t i = 1; i < k; ++i) {
            if (0.5 * H[i * k + i] - c[i] < 0.5 * H[start * k + start] - c[start]) start = i;
        }
        weights[start] = 1.0;
        active.push_back(start);
    }
    std::vector<double> factor, solution;
    double multiplier = 0.0;
    for (std::size_t step = 0; step < 20 * k + 20; ++step) {
        const std::size_t m = active.size();
        if (m > 0) {  // the minimum over the active variables alone
            factor.resize(m * m);
            solution.resize(m * 2);
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = 0; b < m; ++b) factor[a * m + b] = H[active[a] * k + active[b]];
                solution[a * 2] = c[active[a]];
                solution[a * 2 + 1] = 1.0;
            }
            const auto order = static_cast<std::int64_t>(m);
            n4m_status_t st = n4m_cholesky(factor.data(), order);
            if (st == N4M_OK) st = n4m_cholesky_solve(factor.data(), order, solution.data(), 2);
            if (st != N4M_OK) return st;
            if (simplex) {
                double free_sum = 0.0, unit_sum = 0.0;
                for (std::size_t a = 0; a < m; ++a) {
                    free_sum += solution[a * 2];
                    unit_sum += solution[a * 2 + 1];
                }
                multiplier = (free_sum - 1.0) / unit_sum;
            }
            double length = 1.0;
            for (std::size_t a = 0; a < m; ++a) {
                const double target = solution[a * 2] - multiplier * solution[a * 2 + 1];
                const double now = weights[active[a]];
                solution[a * 2] = target;
                if (target > 0.0) continue;
                // Only rounding can push back the variable that has just come in.
                if (a + 1 == m && now == 0.0) return N4M_OK;
                length = std::min(length, now / (now - target));
            }
            for (std::size_t a = 0; a < m; ++a) {
                double& w = weights[active[a]];
                w += length * (solution[a * 2] - w);
            }
            if (length < 1.0) {
                double total = 0.0;
                for (const std::size_t i : active) total = std::max(total, weights[i]);
                active.erase(std::remove_if(active.begin(), active.end(),
                                            [&](std::size_t i) {
                                                const bool out = weights[i] <= 1e-15 * total;
                                                if (out) weights[i] = 0.0;
                                                return out;
                                            }),
                             active.end());
                continue;
            }
        }
        std::size_t entering = k;
        double lowest = -tolerance;
        for (std::size_t i = 0; i < k; ++i) {
            if (weights[i] > 0.0) continue;
            double gradient = multiplier - c[i];
            for (const std::size_t j : active) gradient += H[i * k + j] * weights[j];
            if (gradient < lowest) {
                lowest = gradient;
                entering = i;
            }
        }
        if (entering == k) return N4M_OK;
        active.push_back(entering);
    }
    return N4M_ERR_CONVERGENCE_FAILED;
}

}  // namespace n4m::core::detail
