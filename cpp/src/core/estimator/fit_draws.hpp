// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// The draw source of a stochastic method's fit: the `draws` fit input (ABI
// 2.29) when the caller gave it, else the method's own seeded stream. Every
// adapter of a method declaring `inputs: draws: optional` builds its source
// here, validates it before the kernel, and calls finish() after it, so all
// methods share the refusal rules of core/common/draws.h.

#pragma once

#include "core/common/draws.hpp"
#include "core/estimator/spec.hpp"

namespace n4m::estimator {

[[nodiscard]] inline core::DrawSource fit_draws(const FitInputs& in,
                                                const core::DrawSource& internal) noexcept {
    return core::DrawSource::external_or(in.draws, in.n_draws, in.draw_lengths, in.n_draw_calls,
                                         internal);
}

// Runs `kernel(draws)` between validate() and finish(); a refusal keeps the
// facade's message in `ctx`.
template <typename Kernel>
[[nodiscard]] n4m_status_t with_fit_draws(n4m_context_t* ctx, core::DrawSource& draws,
                                          Kernel&& kernel) {
    core::Context& c = *ctx;
    draws.bind(c);
    n4m_status_t st = draws.validate(c);
    if (st == N4M_OK) st = kernel(draws);
    if (st == N4M_OK) st = draws.finish(c);
    return st;
}

}  // namespace n4m::estimator
