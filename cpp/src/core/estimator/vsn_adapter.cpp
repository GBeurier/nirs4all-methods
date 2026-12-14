// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include <algorithm>
#include <cmath>

#include "core/estimator/fit_draws.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/preprocessing/scatter/vsn.hpp"

namespace n4m::estimator {
namespace {

struct Vsn {
    core::VsnConfig config;
    core::VsnState state;
};

constexpr std::int64_t kVsnState = 0x314e5356;  // VSN1

n4m_status_t save(const Vsn* handle, n4m_state_writer_t* w) {
    const auto& s = handle->state;
    for (auto v : {kVsnState,
                   std::int64_t{s.q},
                   std::int64_t{s.pairs},
                   std::int64_t{s.iterations},
                   std::int64_t{s.correction},
                   std::int64_t{handle->config.consensus_threshold},
                   std::int64_t{handle->config.empty_consensus},
                   std::int64_t{handle->config.polynomial_correction}}) {
        n4m_state_write_i64(w, v);
    }
    n4m_state_write_f64(w, s.tolerance);
    n4m_state_write_f64(w, s.power);
    n4m_state_write_f64_array(
        w, s.raw_weights.data(), static_cast<std::int64_t>(s.raw_weights.size()));
    n4m_state_write_f64_array(w, s.reference.data(), static_cast<std::int64_t>(s.reference.size()));
    return N4M_OK;
}

n4m_status_t load(Vsn* handle, n4m_state_reader_t* r, std::int64_t width) {
    const auto& c = handle->config;
    core::VsnState s;
    std::int64_t tag = 0, q = 0, pairs = 0, iterations = 0, correction = 0;
    std::int64_t threshold = 0, empty = 0, polynomial = 0;
    if (!n4m_state_read_i64(r, &tag) || tag != kVsnState || width < 2 || !n4m_state_read_i64(r, &q)
        || q < 1 || q > std::min<std::int64_t>(width, 5) || (c.q != 0 && c.q != q)
        || !n4m_state_read_i64(r, &pairs) || pairs < 1 || pairs > std::numeric_limits<int>::max()
        || (c.pairs != 0 && c.pairs != pairs) || !n4m_state_read_i64(r, &iterations)
        || iterations < 1 || iterations > std::numeric_limits<int>::max()
        || (c.iterations != 0 && c.iterations != iterations) || !n4m_state_read_i64(r, &correction)
        || correction != core::vsn_correction(c, to_i32(q))
        || !n4m_state_read_i64(r, &threshold) || threshold != c.consensus_threshold
        || !n4m_state_read_i64(r, &empty) || empty != c.empty_consensus
        || !n4m_state_read_i64(r, &polynomial) || polynomial != c.polynomial_correction
        || !n4m_state_read_f64(r, &s.tolerance) || !(s.tolerance > 0) || !std::isfinite(s.tolerance)
        || (c.tolerance != 0 && c.tolerance != s.tolerance) || !n4m_state_read_f64(r, &s.power)
        || s.power != c.power) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.normalization = c.normalization;
    s.q = to_i32(q);
    s.pairs = to_i32(pairs);
    s.iterations = to_i32(iterations);
    s.correction = to_i32(correction);
    const auto reference_width = correction == N4M_VSN_WEIGHTED_EMSC ? width : 0;
    if (r->remaining() < static_cast<std::size_t>(width + reference_width + 2) * sizeof(double)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    s.raw_weights.resize(static_cast<std::size_t>(width));
    s.reference.resize(static_cast<std::size_t>(reference_width));
    if (!n4m_state_read_f64_array(r, s.raw_weights.data(), width)
        || !n4m_state_read_f64_array(r, s.reference.data(), reference_width)
        || (!c.reference.empty() && s.reference != c.reference)
        || !std::all_of(s.reference.begin(),
                        s.reference.end(),
                        [](double x) {
                            return std::isfinite(x);
                        })
        || core::prepare_vsn_correction(s) != N4M_OK)
        return N4M_ERR_CORRUPT_BUFFER;
    handle->state = std::move(s);
    return N4M_OK;
}

n4m_method_result_t* fit_result(const Vsn* h, const Params&) {
    const auto& state = h->state;
    auto result = std::make_unique<n4m_method_result_t>();
    const auto width = static_cast<std::int64_t>(state.raw_weights.size());
    if (state.scalar_weight()) {
        result->set_scalar("raw_weights", state.raw_weights.front());
        result->set_scalar("effective_weights", state.effective_weights.front());
    } else {
        result->set_double_matrix("raw_weights", state.raw_weights, 1, width);
        result->set_double_matrix("effective_weights", state.effective_weights, 1, width);
    }
    result->set_scalar("n_parameters", state.q);
    result->set_scalar("n_pairs", state.pairs);
    result->set_scalar("n_iterations", state.iterations);
    result->set_scalar("tolerance", state.tolerance);
    result->set_scalar("weight_power", state.power);
    result->set_scalar("correction", state.correction);
    result->set_scalar("consensus_threshold", h->config.consensus_threshold);
    result->set_scalar("empty_consensus", h->config.empty_consensus);
    result->set_scalar("polynomial_correction", h->config.polynomial_correction);
    if (!state.reference.empty())
        result->set_double_matrix("reference", state.reference, 1, width);
    return result.release();
}

}  // namespace

std::unique_ptr<Adapter> make_tr_vsn_v2(const MethodSpec&) {
    return with_traits(
        fitted<Vsn>({[](Vsn** out, const Params& p) {
                         core::VsnConfig config{to_i32(p.get_int("n_parameters")),
                                                to_i32(p.get_int("n_pairs")),
                                                to_i32(p.get_int("n_iterations")),
                                                p.get_double("tolerance"),
                                                p.get_double("weight_power"),
                                                to_i32(p.get_int("correction")),
                                                to_i32(p.get_int("consensus_threshold")),
                                                to_i32(p.get_int("empty_consensus")),
                                                to_i32(p.get_int("polynomial_correction")),
                                                static_cast<std::uint64_t>(p.get_int("seed")),
                                                p.get_doubles("reference"),
                                                static_cast<core::Normalization>(p.get_int("normalization")),
                                                p.get_int("grid_selection") == 1};
                         const auto status = core::validate_vsn_config(config);
                         if (status == N4M_OK)
                             *out = new Vsn{std::move(config), {}};
                         return status;
                     },
                     [](n4m_context_t* ctx, Vsn* h, const FitInputs& in) {
                         auto draws = fit_draws(in, core::DrawSource(h->config.seed));
                         return with_fit_draws(ctx, draws, [&](core::DrawSource& source) {
                             return core::fit_vsn(*ctx, h->config, *in.X, source, h->state);
                         });
                     },
                     [](const Vsn* h, n4m_matrix_view_t x, n4m_matrix_view_t out) {
                         return core::transform_vsn(h->state, x, out);
                     },
                     [](Vsn* h) {
                         delete h;
                     },
                     {},
                     save,
                     load,
                     true},
                    fit_result),
        kAligned);
}

}  // namespace n4m::estimator
