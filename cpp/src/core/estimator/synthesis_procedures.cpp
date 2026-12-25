// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Procedures that draw the inputs of a synthetic data set. X holds the known
// quantities of the draw, and every stream is numpy.random.default_rng(seed).
#include <cstdint>
#include <memory>
#include <vector>

#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/utilities/concentration_sampler.hpp"

namespace n4m::estimator {

namespace {

n4m_rng_pcg64 seeded(const Params& params) {
    n4m_rng_pcg64 rng{};
    n4m_pcg64_engine_seed(&rng, static_cast<std::uint64_t>(params.get_int("seed")));
    return rng;
}

}  // namespace

n4m_status_t run_concentration_sampler(n4m_context_t* ctx, const Params& params,
                                       const FitInputs& in, n4m_method_result_t** out) {
    std::vector<double> storage;
    const n4m_matrix_view_t table = contiguous_view(*in.X, storage);
    const std::int64_t n = params.get_int("n_samples");
    std::vector<double> values(static_cast<std::size_t>(n) * static_cast<std::size_t>(table.rows));
    n4m_rng_pcg64 rng = seeded(params);
    const char* error = core::sample_concentrations(
        static_cast<core::ConcentrationLaw>(params.get_int("law")),
        static_cast<const double*>(table.data), table.rows, table.cols,
        params.get_doubles("correlation"), n, &rng, values.data());
    if (error != nullptr) {
        set_error(ctx, error);
        return N4M_ERR_INVALID_ARGUMENT;
    }
    auto result = std::make_unique<n4m_method_result_s>();
    result->set_double_matrix("concentrations", std::move(values), n, table.rows);
    *out = result.release();
    return N4M_OK;
}

}  // namespace n4m::estimator
