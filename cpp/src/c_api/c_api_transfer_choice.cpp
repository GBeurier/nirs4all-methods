// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// extern "C" wrappers of the transfer choice (n4m/domain_adaptation.h).

#include <exception>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "core/common/context.hpp"
#include "core/method_result.hpp"
#include "core/utilities/transfer_choice.hpp"

static_assert(sizeof(n4m_transfer_choice_options_v1_t) == 72,
              "n4m_transfer_choice_options_v1_t must be 72 bytes");

namespace {

template <typename Fn>
n4m_status_t guarded(n4m_context_t* ctx, Fn&& function) noexcept {
    if (ctx == nullptr) return N4M_ERR_NULL_POINTER;
    try {
        ctx->clear_error();
        return function();
    } catch (const std::bad_alloc&) {
        ctx->set_error("out of memory");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return N4M_ERR_INTERNAL;
    } catch (...) {
        ctx->set_error("internal error");
        return N4M_ERR_INTERNAL;
    }
}

n4m_status_t null_pointer(n4m_context_t* ctx) {
    ctx->set_error("null pointer in the transfer choice");
    return N4M_ERR_NULL_POINTER;
}

n4m_status_t readable(n4m_context_t* ctx, const n4m_matrix_view_t* source,
                      const n4m_matrix_view_t* target) {
    for (const n4m_matrix_view_t* view : {source, target}) {
        if (view == nullptr || view->data == nullptr) return null_pointer(ctx);
        const n4m_status_t st = n4m_matrix_view_validate(view);
        if (st != N4M_OK) {
            ctx->set_error("source and target must be valid matrix views");
            return st;
        }
    }
    return N4M_OK;
}

}  // namespace

extern "C" {

N4M_API n4m_status_t n4m_transfer_choice_options_init_v1(
    n4m_transfer_choice_options_v1_t* options) {
    if (options == nullptr) return N4M_ERR_NULL_POINTER;
    *options = {sizeof(*options), 10, 1, 5, 0, 0.4, 0.3, 0.2, 0.1};
    return N4M_OK;
}

N4M_API n4m_status_t n4m_transfer_choice_create_v1(
    n4m_context_t* ctx, const n4m_matrix_view_t* source, const n4m_matrix_view_t* target,
    const int64_t* candidate_steps, const int64_t* candidate_offsets, int64_t n_candidates,
    const n4m_transfer_choice_options_v1_t* options, n4m_transfer_choice_t** out) {
    if (out != nullptr) *out = nullptr;
    return guarded(ctx, [&]() {
        if (out == nullptr || (n_candidates > 0 && candidate_offsets == nullptr))
            return null_pointer(ctx);
        n4m_status_t st = readable(ctx, source, target);
        if (st != N4M_OK) return st;
        n4m_transfer_choice_options_v1_t own{};
        n4m_transfer_choice_options_init_v1(&own);
        if (options != nullptr) {
            if (options->struct_size != sizeof(own)) {
                ctx->set_error("options come from another version: call "
                               "n4m_transfer_choice_options_init_v1");
                return N4M_ERR_ABI_MISMATCH;
            }
            own = *options;
        }
        std::vector<n4m::core::Chain> candidates;
        for (int64_t c = 0; c < n_candidates; ++c) {
            const int64_t from = candidate_offsets[c], to = candidate_offsets[c + 1];
            if (from < 0 || to < from) {
                ctx->set_error("candidate_offsets must start at 0 or more and never fall");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            if (to > from && candidate_steps == nullptr) return null_pointer(ctx);
            n4m::core::Chain steps;
            for (int64_t i = from; i < to; ++i) {
                if (candidate_steps[i] < 0) {
                    ctx->set_error("a step is a number from 0");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
                steps.push_back(candidate_steps[i]);
            }
            candidates.push_back(std::move(steps));
        }
        auto made = std::make_unique<n4m_transfer_choice_s>();
        st = made->search.start(ctx, *source, *target, std::move(candidates), own);
        if (st == N4M_OK) *out = made.release();
        return st;
    });
}

N4M_API void n4m_transfer_choice_destroy(n4m_transfer_choice_t* choice) { delete choice; }

N4M_API n4m_status_t n4m_transfer_choice_next_v1(n4m_context_t* ctx,
                                                 n4m_transfer_choice_t* choice,
                                                 const int64_t** out_steps, int64_t* out_n_steps,
                                                 int64_t* out_round) {
    return guarded(ctx, [&]() {
        if (choice == nullptr || out_steps == nullptr || out_n_steps == nullptr)
            return null_pointer(ctx);
        const n4m::core::Chain* chain = choice->search.next();
        *out_steps = chain ? chain->data() : nullptr;
        *out_n_steps = chain ? static_cast<int64_t>(chain->size()) : 0;
        if (out_round != nullptr) *out_round = choice->search.round();
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_transfer_choice_submit_v1(n4m_context_t* ctx,
                                                   n4m_transfer_choice_t* choice,
                                                   const n4m_matrix_view_t* source,
                                                   const n4m_matrix_view_t* target) {
    return guarded(ctx, [&]() {
        if (choice == nullptr) return null_pointer(ctx);
        const n4m_status_t st = readable(ctx, source, target);
        return st == N4M_OK ? choice->search.submit(ctx, *source, *target) : st;
    });
}

N4M_API n4m_status_t n4m_transfer_choice_leave_out_v1(n4m_context_t* ctx,
                                                      n4m_transfer_choice_t* choice) {
    return guarded(ctx, [&]() {
        if (choice == nullptr) return null_pointer(ctx);
        choice->search.leave_out();
        return N4M_OK;
    });
}

N4M_API n4m_status_t n4m_transfer_choice_result_v1(n4m_context_t* ctx,
                                                   const n4m_transfer_choice_t* choice,
                                                   n4m_method_result_t** out) {
    if (out != nullptr) *out = nullptr;
    return guarded(ctx, [&]() {
        if (choice == nullptr || out == nullptr) return null_pointer(ctx);
        return choice->search.result(ctx, out);
    });
}

N4M_API n4m_status_t n4m_transfer_choice_default_candidates_v1(n4m_context_t* ctx,
                                                               n4m_method_result_t** out) {
    if (out != nullptr) *out = nullptr;
    return guarded(ctx, [&]() {
        if (out == nullptr) return null_pointer(ctx);
        auto result = std::make_unique<n4m_method_result_s>();
        result->set_string_vector("candidates", n4m::core::default_transfer_candidate_texts());
        *out = result.release();
        return N4M_OK;
    });
}

}  // extern "C"
