// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/binary_ga_selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "core/selection_pls.hpp"

namespace n4m::core {
namespace {

using Index = std::int64_t;
using selpls::Matrix;

std::size_t size(Index value) { return static_cast<std::size_t>(value); }

struct Chromosome {
    std::vector<Index> bits;
    double fitness = std::numeric_limits<double>::quiet_NaN();

    std::vector<Index> support() const {
        std::vector<Index> indices;
        for (std::size_t j = 0; j < bits.size(); ++j) {
            if (bits[j] != 0) indices.push_back(static_cast<Index>(j));
        }
        return indices;
    }
};

n4m_status_t draw_nonempty(Context& ctx, DrawSource& draws, std::size_t width,
                           const std::vector<double>& weights, Chromosome& child) {
    do {
        const auto status = draws.choices(ctx, "binary_ga.binary_chromosome", width, 2, weights,
                                          child.bits);
        if (status != N4M_OK) return status;
    } while (std::none_of(child.bits.begin(), child.bits.end(), [](Index bit) { return bit != 0; }));
    return N4M_OK;
}

n4m_status_t evaluate(Context& ctx, const Matrix& x, const Matrix& y, DrawSource& draws,
                      double small_support_fitness, Chromosome& chromosome) {
    const auto columns = chromosome.support();
    if (columns.size() < 2) {
        chromosome.fitness = small_support_fitness;
        return N4M_OK;
    }
    std::vector<Index> permutation;
    const auto status = draws.permutation(ctx, "binary_ga.fitness_cv_segments", size(x.rows),
                                          permutation);
    if (status != N4M_OK) return status;
    const auto segments = selpls::random_segments(x.rows, 10, permutation);
    const auto cv = selpls::mvr_cv(selpls::select_columns(x, columns), y,
                                 std::min<Index>(5, static_cast<Index>(columns.size())), segments);
    if (cv.ncomp < 2 || !std::isfinite(cv.press.at(0, cv.ncomp - 2))) {
        ctx.set_error("binary GA fitness needs finite penultimate-component PRESS");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    chromosome.fitness = cv.press.at(0, cv.ncomp - 2);
    return N4M_OK;
}

n4m_status_t breed(Context& ctx, DrawSource& draws, const BinaryGaParams& params,
                    const std::vector<double>& bit_weights,
                    const std::vector<double>& rank_weights, std::vector<Chromosome>& population) {
    const auto less = [](const Chromosome& a, const Chromosome& b) {
        return a.fitness < b.fitness;
    };
    std::stable_sort(population.begin(), population.end(), less);
    const auto elite = population.size() / 5;
    const auto width = population.front().bits.size();
    std::vector<Chromosome> next(population.begin(),
                                 population.begin() + static_cast<Index>(elite));
    next.resize(population.size());
    std::vector<Index> parents, draw;
    for (std::size_t i = elite; i < next.size(); ++i) {
        auto status = draws.distinct(ctx, "binary_ga.ranked_parents", 2, population.size(),
                                     rank_weights, parents);
        if (status == N4M_OK) {
            status = draws.choices(ctx, "binary_ga.crossover_point", 1, width + 1, {}, draw);
        }
        if (status != N4M_OK) return status;
        const Index split = draw[0];
        const auto& left = population[size(parents[0])];
        const auto& right = population[size(parents[1])];
        auto& child = next[i];
        if (split == 0) child = right;
        else if (size(split) == width) child = left;
        else {
            child.bits.assign(left.bits.begin(), left.bits.begin() + split);
            child.bits.insert(child.bits.end(), right.bits.begin() + split, right.bits.end());
            if (std::none_of(child.bits.begin(), child.bits.end(), [](Index bit) { return bit != 0; })) {
                status = draw_nonempty(ctx, draws, width, bit_weights, child);
                if (status != N4M_OK) return status;
            }
        }
    }

    const double mutation = 1.0 / static_cast<double>(width + 1);
    for (std::size_t i = elite; i < next.size(); ++i) {
        auto& child = next[i];
        for (Index& bit : child.bits) {
            double u = 0.0;
            auto status = draws.uniform(ctx, "binary_ga.mutation_uniform", u);
            if (status != N4M_OK) return status;
            if (u >= mutation) continue;
            status = draws.choices(ctx, "binary_ga.mutation_bit", 1, 2, bit_weights, draw);
            if (status != N4M_OK) return status;
            if (!params.use_parent_fitness && bit != draw[0]) {
                child.fitness = std::numeric_limits<double>::quiet_NaN();
            }
            bit = draw[0];
        }
    }
    population = std::move(next);
    return N4M_OK;
}

}  // namespace

n4m_status_t select_by_binary_ga(Context& ctx, const n4m_matrix_view_t& X,
                              const n4m_matrix_view_t& Y, const BinaryGaParams& params,
                              DrawSource& draws, MethodResult& out) {
    Matrix x, y;
    auto status = selpls::read_dense(ctx, X, "X", x);
    if (status == N4M_OK) status = selpls::read_dense(ctx, Y, "Y", y);
    if (status != N4M_OK) return status;
    if (x.rows != y.rows || y.cols != 1) {
        ctx.set_error("binary GA needs one response per calibration row");
        return N4M_ERR_SHAPE_MISMATCH;
    }
    if (x.rows < 10 || x.cols < 2 || params.population_size < 5) {
        ctx.set_error("binary GA needs >= 10 rows, >= 2 features and >= 5 chromosomes");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::vector<double> bit_weights{static_cast<double>(params.zero_to_one_ratio), 1.0};
    std::vector<double> rank_weights(size(params.population_size));
    for (std::size_t i = 0; i < rank_weights.size(); ++i) {
        const double z = static_cast<double>(i + 1) * 3 / static_cast<double>(rank_weights.size());
        rank_weights[i] = std::exp(-0.5 * z * z);
    }
    std::vector<Chromosome> population(size(params.population_size));
    for (auto& chromosome : population) {
        status = draw_nonempty(ctx, draws, size(x.cols), bit_weights, chromosome);
        if (status != N4M_OK) return status;
    }

    Matrix fitness(params.generations, params.population_size);
    Matrix chromosomes(params.generations * params.population_size, x.cols);
    for (Index g = 0; g < params.generations; ++g) {
        for (Index i = 0; i < params.population_size; ++i) {
            auto& chromosome = population[size(i)];
            if (std::isnan(chromosome.fitness)) {
                status = evaluate(ctx, x, y, draws, params.small_support_fitness, chromosome);
                if (status != N4M_OK) return status;
            }
            fitness.at(g, i) = chromosome.fitness;
            for (Index j = 0; j < x.cols; ++j) {
                chromosomes.at(g * params.population_size + i, j) =
                    static_cast<double>(chromosome.bits[size(j)]);
            }
        }
        if (g + 1 < params.generations) {
            status = breed(ctx, draws, params, bit_weights, rank_weights, population);
            if (status != N4M_OK) return status;
        }
    }
    status = draws.finish(ctx);
    if (status != N4M_OK) return status;
    const auto selected = std::min_element(population.begin(), population.end(),
        [](const Chromosome& a, const Chromosome& b) { return a.fitness < b.fitness; });
    auto reported = selected;
    if (params.first_widest) {
        reported = std::max_element(population.begin(), population.end(),
            [](const Chromosome& a, const Chromosome& b) {
                return std::count(a.bits.begin(), a.bits.end(), 1) <
                       std::count(b.bits.begin(), b.bits.end(), 1);
            });
    }
    out.set_int64_vector("selected_indices", reported->support());
    out.set_double_matrix("population_by_generation", std::move(chromosomes.v),
                          chromosomes.rows, chromosomes.cols);
    out.set_double_matrix("fitness_by_generation", std::move(fitness.v), fitness.rows, fitness.cols);
    out.set_scalar("best_fitness", selected->fitness);
    return N4M_OK;
}

}  // namespace n4m::core
