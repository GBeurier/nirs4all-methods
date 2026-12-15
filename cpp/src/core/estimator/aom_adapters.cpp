// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Estimator adapters of the AOM / POP family. The sweeps, the AOM / POP-PLS
// selectors, the Ridge blender, the operator PLS stack, the robust-HPO
// screen, the operator superblocks and the chain Ridge-PLS fold their
// selected preprocessing into the input space, so their fitted state is that
// affine predictor (N4MM). The branch calibration keeps
// its coefficient state and predicts through its own kernel (its SNV / MSC
// branches are not affine); AOM preprocessing is a stateless transformer.
// Fit and predict run the AOM kernels; the adapters map parameters to their
// arguments and frame the state.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/common/linalg.hpp"
#include "core/aom_calibration.hpp"
#include "core/aom_superblock.hpp"
#include "core/estimator/generated_factories.hpp"
#include "core/estimator/state_io.hpp"
#include "core/method_result.hpp"
#include "core/operator_bank.hpp"

namespace n4m::estimator {

namespace {

struct BankDeleter {
    void operator()(n4m_operator_bank_t* b) const noexcept { n4m_operator_bank_destroy(b); }
};
struct GateDeleter {
    void operator()(n4m_gating_strategy_t* g) const noexcept { n4m_gating_strategy_destroy(g); }
};
struct PlanDeleter {
    void operator()(n4m_validation_plan_t* p) const noexcept { n4m_validation_plan_destroy(p); }
};
struct ResultDeleter {
    void operator()(n4m_method_result_t* r) const noexcept { n4m_method_result_destroy(r); }
};
using BankPtr = std::unique_ptr<n4m_operator_bank_t, BankDeleter>;
using GatePtr = std::unique_ptr<n4m_gating_strategy_t, GateDeleter>;
using PlanPtr = std::unique_ptr<n4m_validation_plan_t, PlanDeleter>;
using ResultPtr = std::unique_ptr<n4m_method_result_t, ResultDeleter>;

std::vector<std::int32_t> i32s(const std::vector<std::int64_t>& values) {
    std::vector<std::int32_t> out;
    out.reserve(values.size());
    for (std::int64_t v : values) out.push_back(to_i32(v));
    return out;
}

template <typename T>
const T* data_or_null(const std::vector<T>& v) {
    return v.empty() ? nullptr : v.data();
}

template <typename T>
std::int64_t size_of(const std::vector<T>& v) {
    return static_cast<std::int64_t>(v.size());
}

// Caller fold ids replace the kernels' balanced `cv` plan (cv 0 = inferred).
struct Folds {
    std::vector<std::int32_t> ids;
    std::int32_t cv = 0;
};

Folds folds_of(const Params& params, const FitInputs& in) {
    Folds f;
    for (std::int64_t i = 0; i < in.n_fold_ids; ++i) f.ids.push_back(to_i32(in.fold_ids[i]));
    if (f.ids.empty()) f.cv = to_i32(params.get_int("cv"));
    return f;
}

// Fold of every row for the kernels that take explicit folds: the caller's
// ids, or row i in fold (i * cv) / n as the n4m reference assigns them.
n4m_status_t fold_ids(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                      std::vector<std::int32_t>& ids, std::int32_t& n_folds) {
    const std::int64_t n = in.X->rows;
    ids.assign(static_cast<std::size_t>(n), 0);
    if (in.fold_ids != nullptr) {
        for (std::int64_t i = 0; i < n; ++i) {
            ids[static_cast<std::size_t>(i)] = to_i32(in.fold_ids[i]);
        }
        n_folds = 1 + *std::max_element(ids.begin(), ids.end());
    } else {
        const std::int64_t cv = params.get_int("cv");
        if (cv > n) {
            set_error(ctx, "cv must be in [2, n_samples]");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            ids[static_cast<std::size_t>(i)] = to_i32((i * cv) / n);
        }
        n_folds = to_i32(cv);
    }
    return N4M_OK;
}

n4m_status_t validation_plan(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                             PlanPtr& out) {
    std::vector<std::int32_t> ids;
    std::int32_t k = 0;
    n4m_status_t st = fold_ids(ctx, params, in, ids, k);
    if (st != N4M_OK) return st;
    n4m_validation_plan_t* raw = nullptr;
    st = n4m_validation_plan_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    st = n4m_validation_plan_set_n_samples(raw, in.X->rows);
    for (std::int32_t f = 0; st == N4M_OK && f < k; ++f) {
        std::vector<std::int64_t> train, test;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            (ids[i] == f ? test : train).push_back(static_cast<std::int64_t>(i));
        }
        if (train.empty() || test.empty()) {
            set_error(ctx, "every fold must have test rows and leave train rows");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = n4m_validation_plan_add_fold(raw, train.data(), size_of(train), test.data(),
                                          size_of(test));
    }
    return st;
}

// `heads` [ridge, pls, ridge_pls] as the kernels' mask (1 Ridge, 2 PLS).
std::int32_t heads_mask(const Params& params) { return to_i32(params.get_int("heads") + 1); }

n4m_status_t set_moment_policy(const Params& params, n4m_config_t* cfg) {
    return n4m_config_set_aom_moment_policy(
        cfg, static_cast<n4m_aom_moment_policy_t>(params.get_int("moment_policy")));
}

// Ridge lambdas and PLS component counts of a sweep; a requested head needs
// its grid (an empty PLS grid would fall back to the config's count).
struct Grid {
    std::vector<double> lambdas;
    std::vector<std::int32_t> components;
    std::int32_t heads = 0;
};

n4m_status_t sweep_grid(n4m_context_t* ctx, const Params& params, Grid& g) {
    g.lambdas = params.get_doubles("ridge_lambdas");
    g.components = i32s(params.get_ints("pls_components"));
    g.heads = heads_mask(params);
    if ((g.heads & 1) != 0 && g.lambdas.empty()) {
        set_error(ctx, "ridge_lambdas must not be empty when the ridge head is enabled");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    if ((g.heads & 2) != 0 && g.components.empty()) {
        set_error(ctx, "pls_components must not be empty when the pls head is enabled");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    return N4M_OK;
}

// One strict-linear operator list: op_kinds[i] with the parameters
// values[param_offsets[i] .. param_offsets[i + 1]).
struct Operators {
    std::vector<std::int32_t> kinds;
    std::vector<std::int32_t> offsets;
    std::vector<double> values;
};

Operators operators_of(const Params& params, const char* values_name) {
    return {i32s(params.get_ints("op_kinds")), i32s(params.get_ints("param_offsets")),
            params.get_doubles(values_name)};
}

n4m_status_t operator_bank(n4m_context_t* ctx, const Params& params, BankPtr& out) {
    const Operators ops = operators_of(params, "op_params");
    const std::size_t n = ops.kinds.size();
    bool valid = n > 0 && ops.offsets.size() == n + 1 && ops.offsets.front() == 0 &&
                 ops.offsets.back() == size_of(ops.values);
    for (std::size_t i = 0; valid && i < n; ++i) valid = ops.offsets[i] <= ops.offsets[i + 1];
    if (!valid) {
        set_error(ctx, "op_kinds, param_offsets and op_params do not describe an operator list");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    n4m_operator_bank_t* raw = nullptr;
    n4m_status_t st = n4m_operator_bank_create(&raw);
    if (st != N4M_OK) return st;
    out.reset(raw);
    for (std::size_t i = 0; st == N4M_OK && i < n; ++i) {
        const std::int32_t count = ops.offsets[i + 1] - ops.offsets[i];
        st = n4m_operator_bank_add(raw, static_cast<n4m_operator_kind_t>(ops.kinds[i]),
                                   count > 0 ? ops.values.data() + ops.offsets[i] : nullptr,
                                   count);
    }
    return st;
}

// Chains of one operator each, for the kernels that take chain descriptors.
std::vector<std::int32_t> single_operator_chains(std::size_t n_operators) {
    std::vector<std::int32_t> offsets(n_operators + 1);
    for (std::size_t i = 0; i < offsets.size(); ++i) offsets[i] = static_cast<std::int32_t>(i);
    return offsets;
}

// ---- Affine regressors --------------------------------------------------

n4m_status_t fit_aom_sweep(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                           const FitInputs& in, n4m_method_result_t** out) {
    Grid g;
    n4m_status_t st = sweep_grid(ctx, params, g);
    if (st == N4M_OK) st = set_moment_policy(params, cfg);
    if (st != N4M_OK) return st;
    const Folds f = folds_of(params, in);
    return n4m_model_selection_aom_sweep_run(
        ctx, cfg, in.X, in.Y, to_i32(params.get_int("profile")), f.cv, data_or_null(f.ids),
        size_of(f.ids), data_or_null(g.lambdas), size_of(g.lambdas), data_or_null(g.components),
        size_of(g.components), g.heads, out);
}

n4m_status_t fit_aom_chain_sweep(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                                 const FitInputs& in, n4m_method_result_t** out) {
    Grid g;
    n4m_status_t st = sweep_grid(ctx, params, g);
    if (st == N4M_OK) st = set_moment_policy(params, cfg);
    if (st != N4M_OK) return st;
    const Folds f = folds_of(params, in);
    const std::vector<std::int32_t> chains = i32s(params.get_ints("chain_offsets"));
    const Operators ops = operators_of(params, "chain_params");
    return n4m_model_selection_aom_chain_sweep_run(
        ctx, cfg, in.X, in.Y, f.cv, data_or_null(f.ids), size_of(f.ids), chains.data(),
        size_of(chains), ops.kinds.data(), size_of(ops.kinds), ops.offsets.data(),
        size_of(ops.offsets), data_or_null(ops.values), size_of(ops.values),
        data_or_null(g.lambdas), size_of(g.lambdas), data_or_null(g.components),
        size_of(g.components), g.heads, out);
}

// A campaign uses one validation plan throughout. Screen scores (possibly
// proxy) only admit candidates; only exact held-out scores choose the fit.
using Chain = std::vector<std::pair<int32_t, std::vector<double>>>;

struct CampaignBank {
    std::vector<int32_t> offsets{0};
    Operators ops{{}, {0}, {}};

    void append(const Chain& chain) {
        for (const auto& [kind, values] : chain) {
            ops.kinds.push_back(kind);
            ops.values.insert(ops.values.end(), values.begin(), values.end());
            ops.offsets.push_back(to_i32(size_of(ops.values)));
        }
        offsets.push_back(to_i32(size_of(ops.kinds)));
    }
};

struct Candidate {
    int32_t chain, head, stage, local;
    double param, score;
    int32_t canonical;
    auto key() const { return std::make_tuple(canonical, head, param); }
};

bool partition(const std::vector<int32_t>& offsets, int64_t end, bool empty_ok = false) {
    return offsets.size() >= 2 && offsets.front() == 0 && offsets.back() == end &&
           std::adjacent_find(offsets.begin(), offsets.end(), [=](int32_t a, int32_t b) {
               return empty_ok ? a > b : a >= b;
           }) == offsets.end();
}

template <bool Staged>
n4m_status_t fit_campaign(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                           const FitInputs& in, n4m_method_result_t** out) {
    Grid grid;
    auto st = sweep_grid(ctx, params, grid);
    if (st == N4M_OK) st = set_moment_policy(params, cfg);
    if (st == N4M_OK) st = n4m_config_set_aom_score_only(cfg, 1);
    if (st == N4M_OK) st = n4m_config_set_aom_pls_score_mode(
        cfg, static_cast<n4m_aom_pls_score_mode_t>(params.get_int("pls_score_mode")));
    if (st != N4M_OK) return st;
    st = n4m_config_set_cuda_pls_parallel_folds(cfg, params.get_bool("cuda_pls_parallel_folds"));
    if (st == N4M_OK)
        st = n4m_config_set_cuda_pls_many_batched(cfg, params.get_bool("cuda_pls_many_batched"));
    if (st == N4M_OK)
        st = n4m_config_set_cuda_pls_min_device_features(
            cfg, to_i32(params.get_int("cuda_pls_min_device_features")));
    if (st != N4M_OK) return st;
    const auto folds = folds_of(params, in);
    const auto offsets = i32s(params.get_ints("chain_offsets"));
    const auto ops = operators_of(params, "chain_params");
    const auto stages = Staged ? i32s(params.get_ints("stage_offsets"))
                               : std::vector<int32_t>{0, to_i32(size_of(offsets) - 1)};
    if (!partition(stages, size_of(offsets) - 1) || !partition(offsets, size_of(ops.kinds)) ||
        ops.offsets.size() != ops.kinds.size() + 1 ||
        !partition(ops.offsets, size_of(ops.values), true)) {
        set_error(ctx, "invalid AOM stage, chain or parameter offsets");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    std::vector<Chain> chains;
    std::map<Chain, int32_t> canonical;
    std::vector<int32_t> ids;
    for (size_t i = 1; i < offsets.size(); ++i) {
        Chain chain;
        for (auto op = offsets[i - 1]; op < offsets[i]; ++op) {
            chain.emplace_back(ops.kinds[static_cast<size_t>(op)], std::vector<double>(
                ops.values.begin() + ops.offsets[static_cast<size_t>(op)], ops.values.begin() + ops.offsets[static_cast<size_t>(op + 1)]));
        }
        ids.push_back(canonical.emplace(chain, to_i32(size_of(chains))).first->second);
        chains.push_back(std::move(chain));
    }

    std::map<std::string, double> counters;
    auto score = [&](const CampaignBank& bank, const Grid& g, const std::string& phase,
                     ResultPtr& result) {
        const auto& op = bank.ops;
        n4m_method_result_t* raw = nullptr;
        const auto status = n4m_model_selection_aom_chain_sweep_run(
            ctx, cfg, in.X, in.Y, folds.cv, data_or_null(folds.ids), size_of(folds.ids),
            bank.offsets.data(), size_of(bank.offsets), op.kinds.data(), size_of(op.kinds),
            op.offsets.data(), size_of(op.offsets), data_or_null(op.values), size_of(op.values),
            data_or_null(g.lambdas), size_of(g.lambdas), data_or_null(g.components),
            size_of(g.components), g.heads, &raw);
        result.reset(raw);
        if (status == N4M_OK) {
            for (const auto& [key, value] : result->scalars)
                if (key.rfind("n_", 0) == 0) counters[phase + key] += value;
        }
        return status;
    };

    using Rows = std::vector<Candidate>;
    // Global and per-head lists are trimmed independently in every stage.
    std::array<Rows, 3> merged;
    const auto top = params.get_int("top_k");
    const auto chunk = params.get_int("chain_chunk_size");
    const bool split = params.get_bool("split_head_scoring") && grid.heads == 3;
    std::vector<double> screen;
    for (int32_t s = 0; s + 1 < size_of(stages); ++s) {
        std::array<Rows, 3> stage;
        for (int32_t start = stages[static_cast<size_t>(s)]; start < stages[static_cast<size_t>(s + 1)];) {
            const auto stop = start + std::min<int64_t>(chunk, stages[static_cast<size_t>(s + 1)] - start);
            CampaignBank bank;
            for (auto i = start; i < stop; ++i) bank.append(chains[static_cast<size_t>(i)]);
            if (split) ++counters["screen_n_split_head_chunks"];
            for (int pass = 0; pass < (split ? 2 : 1); ++pass) {
                Grid g = grid;
                if (split) g.heads = 1 << pass;
                ResultPtr result;
                st = score(bank, g, "screen_", result);
                if (st != N4M_OK) return st;
                ++counters["screen_n_chunk_score_calls"];
                const auto& a = result->double_arrays.at("candidate_scores");
                for (size_t i = 0; i < a.size(); i += 5) {
                    const auto id = start + static_cast<int32_t>(a[i + 1]);
                    const auto head = static_cast<int32_t>(a[i + 2]);
                    const Candidate c{id, head, s, id - stages[static_cast<size_t>(s)], a[i + 3], a[i + 4], ids[static_cast<size_t>(id)]};
                    screen.insert(screen.end(), {double(s), double(id), double(head), c.param, c.score});
                    if (std::isfinite(c.score)) {
                        stage[0].push_back(c);
                        stage[static_cast<size_t>(head + 1)].push_back(c);
                    }
                }
            }
            start = static_cast<int32_t>(stop);
        }
        for (size_t h = 0; h < stage.size(); ++h) {
            auto& rows = stage[static_cast<size_t>(h)];
            std::stable_sort(rows.begin(), rows.end(), [](const Candidate& a, const Candidate& b) {
                return a.score < b.score;
            });
            rows.resize(static_cast<size_t>(std::min(size_of(rows), top)));
            merged[static_cast<size_t>(h)].insert(merged[static_cast<size_t>(h)].end(), rows.begin(), rows.end());
        }
    }
    const auto keep = params.get_int("refit_top_k");
    const auto per_head = params.get_int("refit_per_head_top_k");
    using Key = decltype(Candidate{}.key());
    std::set<Key> seen;
    Rows retained;
    for (int h : {0, 2, 1}) {  // global, then heads in lexical order (pls, ridge)
        auto& rows = merged[static_cast<size_t>(h)];
        if (Staged) {
            std::stable_sort(rows.begin(), rows.end(), [](const Candidate& a, const Candidate& b) {
                return std::make_tuple(a.score, a.local, -a.head, a.param) <
                       std::make_tuple(b.score, b.local, -b.head, b.param);
            });
            std::set<Key> distinct;
            rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Candidate& c) {
                return !distinct.insert(c.key()).second;
            }), rows.end());
        }
        if (!h) counters["n_merged_global_candidates"] = static_cast<double>(rows.size());
        const auto n = std::min(size_of(rows), h ? per_head : (keep ? keep : top));
        counters[h ? "n_refit_per_head_candidates" : "n_refit_global_candidates"] += static_cast<double>(n);
        for (int64_t j = 0; j < n; ++j) {
            if (seen.insert(rows[static_cast<size_t>(j)].key()).second) {
                retained.push_back(rows[static_cast<size_t>(j)]);
                if (h) ++counters["n_refit_per_head_extra_candidates"];
            }
        }
    }
    const auto rank = params.get_int("final_rank");
    if (rank >= size_of(retained)) {
        set_error(ctx, "final_rank is outside the available finite refit rows");
        return N4M_ERR_INVALID_ARGUMENT;
    }

    // Batch identical parameter grids. A head-wide union may score extra
    // cells for efficiency; these never enter the retained set.
    st = n4m_config_set_aom_pls_score_mode(cfg, static_cast<n4m_aom_pls_score_mode_t>(0));
    auto policy = [&](const char* name) {
        const auto value = params.get_int(name);
        return value == 0 ? N4M_OK : n4m_config_set_aom_moment_policy(
            cfg, static_cast<n4m_aom_moment_policy_t>(value - 1));
    };
    if (st == N4M_OK) st = policy("refit_moment_policy");
    if (st != N4M_OK) return st;
    using Signature = std::set<double>;
    std::map<std::pair<int, int>, Signature> by_chain;
    std::map<int, Signature> by_head;
    for (const auto& c : retained) {
        by_chain[{c.head, c.canonical}].insert(c.param);
        by_head[c.head].insert(c.param);
    }
    using Batch = std::tuple<int, Signature, int>;
    std::map<Batch, std::vector<int>> batches;
    size_t union_size = 0;
    for (const auto& [key, values] : by_chain) {
        batches[{key.first, values, 0}].push_back(key.second);
        union_size += by_head[key.first].size();
    }
    auto mode = params.get_int("refit_execution");
    if (mode == 0) {
        const auto budget = params.get_double("refit_auto_max_extra_fraction") * static_cast<double>(retained.size());
        mode = by_head.size() < batches.size() && static_cast<double>(union_size - retained.size()) <= budget ? 2 : 1;
    }
    if (mode != 1) {
        batches.clear();
        if (mode == 4) {
            for (const auto& c : retained)
                batches[{c.head, {c.param}, c.canonical}].push_back(c.canonical);
        } else {
            for (const auto& [key, values] : by_chain)
                batches[{key.first, mode == 2 ? by_head[key.first] : values, mode == 3 ? key.second : 0}]
                    .push_back(key.second);
        }
    }
    std::map<Key, double> scores;
    for (const auto& [batch, indices] : batches) {
        CampaignBank bank;
        for (auto id : indices) bank.append(chains[static_cast<size_t>(id)]);
        Grid g;
        g.heads = 1 << std::get<0>(batch);
        for (auto value : std::get<1>(batch)) {
            if (g.heads == 1) g.lambdas.push_back(value);
            else g.components.push_back(static_cast<int32_t>(value));
        }
        ResultPtr result;
        st = score(bank, g, "refit_", result);
        if (st != N4M_OK) return st;
        const auto& a = result->double_arrays.at("candidate_scores");
        for (size_t i = 0; i < a.size(); i += 5)
            scores[{indices[static_cast<size_t>(a[i + 1])], std::get<0>(batch), a[i + 3]}] = a[i + 4];
    }
    std::vector<double> exact;
    std::vector<size_t> order;
    for (size_t i = 0; i < retained.size(); ++i) {
        auto& c = retained[i];
        c.score = scores.at(c.key());
        exact.insert(exact.end(), {double(c.stage), double(c.chain), double(c.head), c.param, c.score});
        if (std::isfinite(c.score)) order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return retained[a].score < retained[b].score;
    });
    if (rank >= size_of(order)) {
        set_error(ctx, "not enough finite exact CV scores for final_rank");
        return N4M_ERR_NUMERICAL_FAILURE;
    }
    const auto& best = retained[order[static_cast<size_t>(rank)]];
    CampaignBank final_bank;
    final_bank.append(chains[static_cast<size_t>(best.chain)]);
    const auto& op = final_bank.ops;
    st = n4m_config_set_aom_score_only(cfg, 0);
    if (st == N4M_OK) st = policy("final_moment_policy");
    if (st != N4M_OK) return st;
    n4m_method_result_t* raw = nullptr;
    st = n4m_model_selection_aom_chain_fixed_fit_run(
        ctx, cfg, in.X, in.Y, final_bank.offsets.data(), 2, op.kinds.data(), size_of(op.kinds),
        op.offsets.data(), size_of(op.offsets), data_or_null(op.values), size_of(op.values),
        best.head, best.param, &raw);
    ResultPtr result(raw);
    if (st != N4M_OK) return st;
    const auto rows = size_of(screen) / 5;
    result->set_double_matrix("screen_scores", std::move(screen), rows, 5);
    result->set_double_matrix("exact_scores", std::move(exact), size_of(retained), 5);
    result->set_scalar("selected_source_index", static_cast<double>(order[static_cast<size_t>(rank)]));
    result->set_scalar("selected_bank_chain", best.chain);
    result->set_scalar("selected_stage", best.stage);
    result->set_scalar("selected_cv_rmse", best.score);
    result->double_arrays.at("candidate_scores").back() = best.score;
    result->set_scalar("refit_execution", static_cast<double>(mode));
    result->set_scalar("n_refit_groups", static_cast<double>(batches.size()));
    for (const auto& [key, value] : counters) result->set_scalar(key, value);
    *out = result.release();
    return N4M_OK;
}

// One chain (the operator list) with one head and parameter, fitted on every
// row without CV.
n4m_status_t fit_aom_chain_fixed(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                                 const FitInputs& in, n4m_method_result_t** out) {
    const n4m_status_t st = set_moment_policy(params, cfg);
    if (st != N4M_OK) return st;
    const Operators ops = operators_of(params, "chain_params");
    const std::int32_t chain[] = {0, static_cast<std::int32_t>(ops.kinds.size())};
    return n4m_model_selection_aom_chain_fixed_fit_run(
        ctx, cfg, in.X, in.Y, chain, 2, data_or_null(ops.kinds), size_of(ops.kinds),
        data_or_null(ops.offsets), size_of(ops.offsets), data_or_null(ops.values),
        size_of(ops.values), to_i32(params.get_int("head")), params.get_double("param"), out);
}

// One operator per chain, Ridge head only: the operator and alpha with the
// lowest CV RMSE.
n4m_status_t fit_aom_ridge_global(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                                  const FitInputs& in, n4m_method_result_t** out) {
    const n4m_status_t st = set_moment_policy(params, cfg);
    if (st != N4M_OK) return st;
    const Folds f = folds_of(params, in);
    const Operators ops = operators_of(params, "op_params");
    const std::vector<std::int32_t> chains = single_operator_chains(ops.kinds.size());
    const std::vector<double> lambdas = params.get_doubles("ridge_lambdas");
    return n4m_model_selection_aom_chain_sweep_run(
        ctx, cfg, in.X, in.Y, f.cv, data_or_null(f.ids), size_of(f.ids), chains.data(),
        size_of(chains), data_or_null(ops.kinds), size_of(ops.kinds), data_or_null(ops.offsets),
        size_of(ops.offsets), data_or_null(ops.values), size_of(ops.values),
        data_or_null(lambdas), size_of(lambdas), nullptr, 0, 1, out);
}

n4m_status_t fit_aom_robust_hpo(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                                const FitInputs& in, n4m_method_result_t** out) {
    return n4m_model_selection_robust_hpo_fit(ctx, cfg, in.X, in.Y,
                                              to_i32(params.get_int("profile")),
                                              to_i32(params.get_int("cv")), heads_mask(params),
                                              out);
}

n4m_status_t fit_aom_ridge_blender(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                                   const FitInputs& in, n4m_method_result_t** out) {
    const Folds f = folds_of(params, in);
    const std::vector<double> lambdas = params.get_doubles("ridge_lambdas");
    return n4m_ensemble_aom_ridge_blender_fit(
        ctx, cfg, in.X, in.Y, to_i32(params.get_int("profile")), f.cv, data_or_null(f.ids),
        size_of(f.ids), data_or_null(lambdas), size_of(lambdas),
        params.get_double("regularizer"), out);
}

n4m_status_t fit_aom_operator_pls_stack(n4m_context_t* ctx, n4m_config_t* cfg,
                                        const Params& params, const FitInputs& in,
                                        n4m_method_result_t** out) {
    const Folds f = folds_of(params, in);
    const std::vector<std::int32_t> components = i32s(params.get_ints("components"));
    const std::vector<double> alphas = params.get_doubles("alphas");
    return n4m_ensemble_aom_operator_pls_stack_fit(
        ctx, cfg, in.X, in.Y, to_i32(params.get_int("profile")), f.cv, data_or_null(f.ids),
        size_of(f.ids), data_or_null(components), size_of(components), data_or_null(alphas),
        size_of(alphas), params.get_double("std_penalty"), params.get_double("gap_penalty"),
        out);
}

// ---- Operator superblocks and the chain Ridge-PLS --------------------------

n4m_status_t fit_superblock(n4m_context_t* ctx, const Params& params, const FitInputs& in,
                            core::SuperblockOptions options, n4m_method_result_t** out) {
    BankPtr bank;
    std::vector<std::int32_t> ids;
    std::int32_t k = 0;
    n4m_status_t st = operator_bank(ctx, params, bank);
    if (st == N4M_OK) st = fold_ids(ctx, params, in, ids, k);
    if (st != N4M_OK) return st;
    options.rms_scaling = params.get_int("block_scaling") == 0;
    options.center_x = params.get_bool("center_x");
    auto result = std::make_unique<n4m_method_result_s>();
    st = core::fit_aom_superblock(*ctx, bank->entries(), *in.X, *in.Y, ids, options, *result);
    if (st == N4M_OK) *out = result.release();
    return st;
}

n4m_status_t fit_ridge_superblock(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                  const FitInputs& in, n4m_method_result_t** out) {
    core::SuperblockOptions o;
    o.one_se = params.get_int("selection_rule") == 1;
    o.lambdas = params.get_doubles("alphas");
    o.center_y = params.get_bool("center_y");
    return fit_superblock(ctx, params, in, std::move(o), out);
}

n4m_status_t fit_ridge_mkl_superblock(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                      const FitInputs& in, n4m_method_result_t** out) {
    core::SuperblockOptions o;
    o.selection = core::BlockSelection::kMkl;
    o.lambdas = params.get_doubles("alphas");
    o.center_y = params.get_bool("center_y");
    o.mkl_top_k = to_i32(params.get_int("mkl_top_k"));
    o.one_se = params.get_int("selection_rule") == 1;
    o.weight_strategy = to_i32(params.get_int("weight_strategy"));
    o.weights = params.get_doubles("weights");
    o.identity_shrinkage = params.get_double("identity_shrinkage");
    o.trace_scaling = params.get_int("block_scaling") == 2;
    o.drop_zero = params.get_int("zero_trace_policy") == 1;
    o.trace_threshold = params.get_double("zero_trace_threshold");
    o.return_kernels = params.get_bool("return_kernels");
    o.nnls_iters = to_i32(params.get_int("nnls_iters"));
    o.max_chains = to_i32(params.get_int("max_chains"));
    return fit_superblock(ctx, params, in, std::move(o), out);
}

n4m_status_t fit_ridge_active_superblock(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                         const FitInputs& in, n4m_method_result_t** out) {
    core::SuperblockOptions o;
    o.selection = core::BlockSelection::kActive;
    o.lambdas = params.get_doubles("alphas");
    o.center_y = params.get_bool("center_y");
    o.active_top_m = to_i32(params.get_int("active_top_m"));
    o.active_diversity_threshold = params.get_double("active_diversity_threshold");
    o.active_score = static_cast<core::ActiveScore>(to_i32(params.get_int("active_score_method")));
    o.active_max_per_family = to_i32(params.get_int("active_max_per_family"));
    o.keep_identity = params.get_bool("keep_identity");
    return fit_superblock(ctx, params, in, std::move(o), out);
}

n4m_status_t fit_pls_superblock(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                const FitInputs& in, n4m_method_result_t** out) {
    core::SuperblockOptions o;
    o.head = core::SuperblockHead::kPls;
    o.components = i32s(params.get_ints("pls_components"));
    o.center_y = params.get_bool("center_y");
    return fit_superblock(ctx, params, in, std::move(o), out);
}

n4m_status_t fit_ridge_pls_superblock(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                      const FitInputs& in, n4m_method_result_t** out) {
    core::SuperblockOptions o;
    o.head = core::SuperblockHead::kRidgePls;
    o.score_ridge = params.get_int("ridge_space") == 1;
    o.relative_alpha = params.get_int("ridge_alpha_mode") == 1;
    o.penalty_exponent = params.get_double("per_component_penalty");
    o.components = i32s(params.get_ints("pls_components"));
    o.lambdas = params.get_doubles("ridge_lambdas");
    return fit_superblock(ctx, params, in, std::move(o), out);
}

// Chains from the flat descriptor: chain c holds the operators
// chain_offsets[c] .. chain_offsets[c + 1] of the operator list.
n4m_status_t chains_of(n4m_context_t* ctx, const Params& params,
                       std::vector<std::vector<core::OperatorEntry>>& out) {
    const std::vector<std::int32_t> chains = i32s(params.get_ints("chain_offsets"));
    const Operators ops = operators_of(params, "chain_params");
    const std::size_t n = ops.kinds.size();
    bool valid = chains.size() >= 2 && chains.front() == 0 && chains.back() == size_of(ops.kinds) &&
                 ops.offsets.size() == n + 1 && ops.offsets.front() == 0 &&
                 ops.offsets.back() == size_of(ops.values);
    for (std::size_t c = 0; valid && c + 1 < chains.size(); ++c) valid = chains[c] < chains[c + 1];
    for (std::size_t i = 0; valid && i < n; ++i) valid = ops.offsets[i] <= ops.offsets[i + 1];
    if (!valid) {
        set_error(ctx, "chain_offsets, op_kinds, param_offsets and chain_params do not describe "
                       "non-empty operator chains");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    out.assign(chains.size() - 1, {});
    for (std::size_t c = 0; c + 1 < chains.size(); ++c) {
        const auto end = static_cast<std::size_t>(chains[c + 1]);
        for (auto i = static_cast<std::size_t>(chains[c]); i < end; ++i) {
            const std::int32_t count = ops.offsets[i + 1] - ops.offsets[i];
            out[c].emplace_back(static_cast<n4m_operator_kind_t>(ops.kinds[i]),
                                count > 0 ? ops.values.data() + ops.offsets[i] : nullptr, count);
        }
    }
    return N4M_OK;
}

n4m_status_t fit_chain_ridge_pls(n4m_context_t* ctx, n4m_config_t*, const Params& params,
                                 const FitInputs& in, n4m_method_result_t** out) {
    std::vector<std::vector<core::OperatorEntry>> chains;
    std::vector<std::int32_t> ids;
    std::int32_t k = 0;
    n4m_status_t st = chains_of(ctx, params, chains);
    if (st == N4M_OK) st = fold_ids(ctx, params, in, ids, k);
    if (st != N4M_OK) return st;
    core::ChainRidgePlsOptions o;
    o.policy = static_cast<core::ChainRidgePlsOptions::Policy>(params.get_int("policy"));
    o.screen_rank = to_i32(params.get_int("screen_rank"));
    o.screen_top_k = to_i32(params.get_int("screen_top_k"));
    o.gamma = params.get_double("component_shrinkage_gamma");
    o.patience = to_i32(params.get_int("early_stop_patience"));
    o.mixture_size = to_i32(params.get_int("max_mixture_size"));
    o.cd_iters = to_i32(params.get_int("cd_iters"));
    o.rho = params.get_double("rho");
    o.components = i32s(params.get_ints("pls_components"));
    o.lambdas = params.get_doubles("ridge_lambdas");
    o.center_x = params.get_bool("center_x");
    o.center_y = params.get_bool("center_y");
    auto result = std::make_unique<n4m_method_result_s>();
    st = core::fit_aom_chain_ridge_pls(*ctx, chains, *in.X, *in.Y, ids, o, *result);
    if (st == N4M_OK) *out = result.release();
    return st;
}

// AOM / POP-PLS selectors return their own result handles; their outputs are
// copied into a MethodResult under the getter names.
template <typename R>
using MatrixGetter = n4m_status_t (*)(const R*, const double**, std::int64_t*, std::int64_t*);

template <typename R>
n4m_status_t copy_matrix(n4m_method_result_s& out, const char* name, const R* r,
                         MatrixGetter<R> get) {
    const double* data = nullptr;
    std::int64_t rows = 0, cols = 0;
    const n4m_status_t st = get(r, &data, &rows, &cols);
    if (st == N4M_OK) {
        out.set_double_matrix(name, std::vector<double>(data, data + rows * cols), rows, cols);
    }
    return st;
}

// The selectors' PLS: regression SIMPLS, as the n4m reference configures it.
// The screened operator list, echoed in a fit result so hosts can describe the
// candidates without re-deriving the method's defaults: operator_kinds
// (N4M_OP_*), operator_param_offsets and operator_params (one column).
void set_operators(n4m_method_result_s& out, const std::vector<std::int32_t>& kinds,
                   const std::vector<std::int32_t>& offsets, const std::vector<double>& values) {
    out.set_string_vector("operator_names", core::operator_names(kinds, offsets, values));
    out.set_int_vector("operator_kinds", kinds);
    out.set_int_vector("operator_param_offsets", offsets);
    out.set_double_matrix("operator_params", values, size_of(values), 1);
}

void set_operators(n4m_method_result_s& out, const Params& params) {
    const Operators ops = operators_of(params, "op_params");
    set_operators(out, ops.kinds, ops.offsets, ops.values);
}

// An int32-shaped score buffer of an AOM selection result, as a double matrix.
template <typename R>
n4m_status_t copy_scores(n4m_method_result_s& out, const char* name, const R* r,
                         n4m_status_t (*get)(const R*, const double**, std::int32_t*,
                                             std::int32_t*)) {
    const double* data = nullptr;
    std::int32_t rows = 0, cols = 0;
    const n4m_status_t st = get(r, &data, &rows, &cols);
    if (st == N4M_OK) {
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        std::vector<double> values;
        if (data) values.assign(data, data + n);
        out.set_double_matrix(name, std::move(values), rows, cols);
    }
    return st;
}

template <typename R>
n4m_status_t copy_scores(n4m_method_result_s& out, const char* name, const R* r,
                         n4m_status_t (*get)(const R*, const double**, std::int32_t*)) {
    const double* data = nullptr;
    std::int32_t size = 0;
    const n4m_status_t st = get(r, &data, &size);
    if (st == N4M_OK) {
        std::vector<double> values;
        if (data) values.assign(data, data + size);
        out.set_double_matrix(name, std::move(values), size, 1);
    }
    return st;
}

n4m_status_t selector_setup(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                            const FitInputs& in, BankPtr& bank, PlanPtr& plan) {
    n4m_status_t st = n4m_config_set_algorithm(cfg, N4M_ALGO_PLS_REGRESSION);
    if (st == N4M_OK) st = n4m_config_set_solver(cfg, N4M_SOLVER_SIMPLS);
    if (st == N4M_OK) st = n4m_config_set_deflation(cfg, N4M_DEFLATION_REGRESSION);
    if (st == N4M_OK) st = operator_bank(ctx, params, bank);
    if (st == N4M_OK) st = validation_plan(ctx, params, in, plan);
    return st;
}

n4m_status_t fit_aom_pls(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                         const FitInputs& in, n4m_method_result_t** out) {
    BankPtr bank;
    PlanPtr plan;
    n4m_status_t st = selector_setup(ctx, cfg, params, in, bank, plan);
    if (st != N4M_OK) return st;
    n4m_aom_global_result_t* raw = nullptr;
    st = n4m_model_selection_aom_pls_select(ctx, cfg, bank.get(), in.X, in.Y, plan.get(),
                                            to_i32(params.get_int("max_components")), &raw);
    const std::unique_ptr<n4m_aom_global_result_t, void (*)(n4m_aom_global_result_t*)> r(
        raw, n4m_model_selection_aom_pls_result_destroy);
    if (st != N4M_OK) return st;
    using G = n4m_aom_global_result_t;
    auto result = std::make_unique<n4m_method_result_s>();
    st = copy_matrix<G>(*result, "predictions", r.get(),
                        n4m_model_selection_aom_pls_result_get_predictions);
    if (st == N4M_OK) {
        st = copy_matrix<G>(*result, "coefficients", r.get(),
                            n4m_model_selection_aom_pls_result_get_coefficients);
    }
    if (st == N4M_OK) {
        st = copy_matrix<G>(*result, "input_coefficients", r.get(),
                            n4m_model_selection_aom_pls_result_get_input_coefficients);
    }
    if (st == N4M_OK) {
        st = copy_matrix<G>(*result, "intercept", r.get(),
                            n4m_model_selection_aom_pls_result_get_intercept);
    }
    std::int32_t op = 0, k = 0;
    double score = 0.0;
    if (st == N4M_OK) {
        st = n4m_model_selection_aom_pls_result_get_selected_operator_index(r.get(), &op);
    }
    if (st == N4M_OK) {
        st = n4m_model_selection_aom_pls_result_get_selected_n_components(r.get(), &k);
    }
    if (st == N4M_OK) st = n4m_model_selection_aom_pls_result_get_best_score(r.get(), &score);
    if (st != N4M_OK) return st;
    st = copy_scores<G>(*result, "operator_scores", r.get(),
                        n4m_model_selection_aom_pls_result_get_operator_scores);
    if (st == N4M_OK) {
        st = copy_scores<G>(*result, "rmse_curves", r.get(),
                            n4m_model_selection_aom_pls_result_get_rmse_curves);
    }
    if (st != N4M_OK) return st;
    set_operators(*result, params);
    result->set_scalar("selected_operator_index", op);
    result->set_scalar("selected_n_components", k);
    result->set_scalar("best_score", score);
    *out = result.release();
    return N4M_OK;
}

n4m_status_t fit_pop_pls(n4m_context_t* ctx, n4m_config_t* cfg, const Params& params,
                         const FitInputs& in, n4m_method_result_t** out) {
    BankPtr bank;
    PlanPtr plan;
    n4m_status_t st = selector_setup(ctx, cfg, params, in, bank, plan);
    if (st != N4M_OK) return st;
    n4m_aom_per_component_result_t* raw = nullptr;
    st = n4m_model_selection_pop_pls_select(ctx, cfg, bank.get(), in.X, in.Y, plan.get(),
                                            to_i32(params.get_int("max_components")), &raw);
    const std::unique_ptr<n4m_aom_per_component_result_t,
                          void (*)(n4m_aom_per_component_result_t*)>
        r(raw, n4m_model_selection_pop_pls_result_destroy);
    if (st != N4M_OK) return st;
    using P = n4m_aom_per_component_result_t;
    auto result = std::make_unique<n4m_method_result_s>();
    st = copy_matrix<P>(*result, "predictions", r.get(),
                        n4m_model_selection_pop_pls_result_get_predictions);
    if (st == N4M_OK) {
        st = copy_matrix<P>(*result, "input_coefficients", r.get(),
                            n4m_model_selection_pop_pls_result_get_input_coefficients);
    }
    if (st == N4M_OK) {
        st = copy_matrix<P>(*result, "intercept", r.get(),
                            n4m_model_selection_pop_pls_result_get_intercept);
    }
    const std::int32_t* ops = nullptr;
    std::int32_t n_ops = 0, k = 0;
    double score = 0.0;
    if (st == N4M_OK) {
        st = n4m_model_selection_pop_pls_result_get_selected_operator_indices(r.get(), &ops,
                                                                              &n_ops);
    }
    if (st == N4M_OK) {
        st = n4m_model_selection_pop_pls_result_get_selected_n_components(r.get(), &k);
    }
    if (st == N4M_OK) st = n4m_model_selection_pop_pls_result_get_best_score(r.get(), &score);
    if (st != N4M_OK) return st;
    st = copy_scores<P>(*result, "component_scores", r.get(),
                        n4m_model_selection_pop_pls_result_get_component_scores);
    if (st == N4M_OK) {
        st = copy_scores<P>(*result, "prefix_scores", r.get(),
                            n4m_model_selection_pop_pls_result_get_prefix_scores);
    }
    if (st != N4M_OK) return st;
    set_operators(*result, params);
    result->set_int64_vector("selected_operator_indices",
                             std::vector<std::int64_t>(ops, ops + n_ops));
    result->set_scalar("selected_n_components", k);
    result->set_scalar("best_score", score);
    *out = result.release();
    return N4M_OK;
}

// ---- Branch calibration ---------------------------------------------------

// The versioned strict10-gaussian-density-v2 operator bank of the n4m reference
// (n4m.model_selection.aom_calibration.BANK): widths in samples.
struct BankOperator {
    const char* name;
    n4m_operator_kind_t kind;
    double params[3];
    std::int32_t n_params;
};

constexpr BankOperator kStrict10[] = {
    {"identity", N4M_OP_IDENTITY, {0.0, 0.0, 0.0}, 0},
    {"sg_smooth_w11_p2", N4M_OP_SAVGOL_SMOOTH, {11.0, 2.0, 0.0}, 2},
    {"sg_smooth_w21_p3", N4M_OP_SAVGOL_SMOOTH, {21.0, 3.0, 0.0}, 2},
    {"sg_d1_w11_p2", N4M_OP_SAVGOL_DERIVATIVE, {11.0, 2.0, 1.0}, 3},
    {"sg_d1_w21_p3", N4M_OP_SAVGOL_DERIVATIVE, {21.0, 3.0, 1.0}, 3},
    {"sg_d2_w11_p2", N4M_OP_SAVGOL_DERIVATIVE, {11.0, 2.0, 2.0}, 3},
    {"detrend_d1", N4M_OP_DETREND_POLY, {1.0, 0.0, 0.0}, 1},
    {"detrend_d2", N4M_OP_DETREND_POLY, {2.0, 0.0, 0.0}, 1},
    {"gauss_d0_s1", N4M_OP_GAUSSIAN, {1.0, 4.0, 2.0}, 3},
    {"gauss_d0_s2", N4M_OP_GAUSSIAN, {2.0, 4.0, 2.0}, 3},
};

// Operators of the smoother, derivative and detrend roles in kStrict10.
struct Role {
    std::size_t ops[4];
    std::size_t n;
};
constexpr Role kRoles[] = {{{1, 2, 8, 9}, 4}, {{3, 4, 5, 0}, 3}, {{6, 7, 0, 0}, 2}};

void extend_chains(std::vector<std::size_t>& chain, std::uint32_t used, std::int64_t max_depth,
                   std::vector<std::vector<std::size_t>>& out) {
    for (std::size_t role = 0; role < 3; ++role) {
        if ((used & (1u << role)) != 0) continue;
        for (std::size_t k = 0; k < kRoles[role].n; ++k) {
            chain.push_back(kRoles[role].ops[k]);
            out.push_back(chain);
            if (static_cast<std::int64_t>(chain.size()) < max_depth) {
                extend_chains(chain, used | (1u << role), max_depth, out);
            }
            chain.pop_back();
        }
    }
}

// strict_chain_bank(max_depth) of the n4m reference: identity, then every
// chain of distinct roles in any order, sorted by length and by the operator
// names joined with '>'.
std::vector<std::vector<std::size_t>> strict_chains(std::int64_t max_depth) {
    std::vector<std::vector<std::size_t>> chains = {{0}};
    std::vector<std::size_t> chain;
    extend_chains(chain, 0, max_depth, chains);
    auto key = [](const std::vector<std::size_t>& c) {
        std::string name;
        for (std::size_t op : c) {
            name += (name.empty() ? "" : ">") + std::string(kStrict10[op].name);
        }
        return name;
    };
    std::stable_sort(chains.begin(), chains.end(), [&](const auto& a, const auto& b) {
        return a.size() != b.size() ? a.size() < b.size() : key(a) < key(b);
    });
    return chains;
}

// numpy.logspace(-6, 6, 50): the trace-relative Ridge grid of the reference.
std::vector<double> relative_alphas() {
    constexpr int kCount = 50;
    const double step = 12.0 / (kCount - 1);
    std::vector<double> alphas(kCount);
    for (int i = 0; i < kCount; ++i) {
        const double exponent = i == kCount - 1 ? 6.0 : static_cast<double>(i) * step + -6.0;
        alphas[static_cast<std::size_t>(i)] = std::pow(10.0, exponent);
    }
    return alphas;
}

constexpr std::uint32_t kTagCalibration = 0x314C4143u;  // "CAL1"
// Calibration heads of n4m_model_selection_aom_calibration_fit.
constexpr std::int32_t kHeadPls = 0;
constexpr std::int32_t kHeadRidgeAbsolute = 1;
constexpr std::int32_t kHeadRidgeRelative = 2;

// Global (or Fast leader-screened) branch x chain x parameter calibration.
// State: the selected branch (0 raw, 1 SNV, 2 MSC), the input-space
// coefficients and the kernel state vector (branch mean, MSC reference,
// intercept, alpha base).
class CalibrationAdapter final : public Adapter {
  public:
    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_PREDICT | N4M_CAP_SERIALIZABLE;
    }
    std::int64_t n_features_in() const noexcept override { return size_of(coef_); }
    std::int64_t n_outputs() const noexcept override { return coef_.empty() ? 0 : 1; }
    const n4m_method_result_t* fit_result() const noexcept override { return result_.get(); }

    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        reset();
        if (in.Y->cols != 1) {
            set_error(ctx, "AOM calibration requires one target");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const std::vector<std::int32_t> branches = i32s(params.get_ints("branches"));
        std::vector<std::int32_t> sorted(branches);
        std::sort(sorted.begin(), sorted.end());
        if (branches.empty() || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            set_error(ctx, "branches must be non-empty and unique");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::int32_t> folds;
        std::int32_t n_folds = 0;
        n4m_status_t st = fold_ids(ctx, params, in, folds, n_folds);
        if (st != N4M_OK) return st;

        const auto chains = strict_chains(params.get_int("max_depth"));
        n4m_operator_bank_t* raw_bank = nullptr;
        st = n4m_operator_bank_create(&raw_bank);
        if (st != N4M_OK) return st;
        const BankPtr bank(raw_bank);
        std::vector<std::int32_t> offsets = {0}, op_kinds, param_offsets = {0};
        std::vector<double> op_params;
        for (const auto& chain : chains) {
            for (std::size_t op : chain) {
                const BankOperator& b = kStrict10[op];
                st = n4m_operator_bank_add(raw_bank, b.kind, b.n_params > 0 ? b.params : nullptr,
                                           b.n_params);
                if (st != N4M_OK) return st;
                op_kinds.push_back(static_cast<std::int32_t>(b.kind));
                op_params.insert(op_params.end(), b.params, b.params + b.n_params);
                param_offsets.push_back(static_cast<std::int32_t>(op_params.size()));
            }
            offsets.push_back(offsets.back() + static_cast<std::int32_t>(chain.size()));
        }

        const bool ridge = params.get_int("head") == 1;
        std::vector<double> alphas = params.get_doubles("alphas");
        std::int32_t head = kHeadPls;
        if (ridge) {
            head = alphas.empty() ? kHeadRidgeRelative : kHeadRidgeAbsolute;
            if (alphas.empty()) alphas = relative_alphas();
        } else {
            alphas.clear();
        }
        const std::int32_t count = ridge ? static_cast<std::int32_t>(alphas.size())
                                         : to_i32(params.get_int("max_components"));
        const bool fast = params.get_bool("fast");
        const std::int64_t n_chains = size_of(chains);
        const std::int64_t p = in.X->cols;
        // The kernel itself (not its C wrapper) so the Fast screening criteria
        // reach the fit result; the inputs were validated above and by the
        // estimator layer, and the kernel translates exceptions to status.
        core::AomCalibrationResult fitted;
        st = core::fit_aom_calibration(
            *ctx, *in.X, *in.Y, *bank, offsets.data(), static_cast<std::int32_t>(n_chains),
            branches.data(), static_cast<std::int32_t>(branches.size()), folds.data(), n_folds,
            head, fast, to_i32(params.get_int("rank")), data_or_null(alphas), count, fitted);
        if (st != N4M_OK) {
            set_error(ctx, "AOM calibration failed; check folds, branch/operator parameters and "
                           "numerical rank");
            return st;
        }
        const std::size_t selected_branch = static_cast<std::size_t>(fitted.branch);
        const std::size_t selected_parameter = static_cast<std::size_t>(fitted.parameter);
        const double alpha_base = fitted.state[static_cast<std::size_t>(2 * p + 1)];

        // Fit diagnostics. Rows of cv_scores and screen_scores are the
        // (branch, chain) pairs, branch-major in the order of `branches`;
        // chain c holds operators chain_offsets[c] .. chain_offsets[c + 1] of
        // operator_kinds / operator_params. cv_scores columns are the
        // components 1..max_components (PLS) or the absolute `alphas` (Ridge).
        auto result = std::make_unique<n4m_method_result_s>();
        const std::int64_t score_rows = fast ? 1 : size_of(branches) * n_chains;
        result->set_double_matrix("cv_scores", std::move(fitted.scores), score_rows, count);
        if (fast) {
            result->set_double_matrix("screen_scores", std::move(fitted.screen_scores),
                                      size_of(branches) * n_chains, 1);
        }
        result->set_int_vector("branches", branches);
        result->set_int_vector("chain_offsets", offsets);
        set_operators(*result, op_kinds, param_offsets, op_params);
        result->set_string_vector("chain_names",
                                  core::chain_names(offsets, result->string_arrays.at("operator_names")));
        result->set_double_matrix("coefficients", fitted.coefficients, p, 1);
        result->set_double_matrix("intercept", {fitted.state[static_cast<std::size_t>(2 * p)]}, 1,
                                  1);
        result->set_scalar("selected_branch", branches[selected_branch]);
        result->set_scalar("selected_chain_index", fitted.chain);
        result->set_scalar("selected_parameter_index", fitted.parameter);
        if (ridge) {
            std::vector<double> absolute(alphas);
            for (double& a : absolute) a *= alpha_base;
            result->set_scalar("selected_alpha", absolute[selected_parameter]);
            result->set_double_matrix("alphas", std::move(absolute), 1, count);
        } else {
            result->set_scalar("selected_n_components", fitted.parameter + 1);
        }
        branch_ = branches[selected_branch];
        coef_ = std::move(fitted.coefficients);
        state_ = std::move(fitted.state);
        result_.reset(result.release());
        return N4M_OK;
    }

    n4m_status_t predict(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                         n4m_matrix_view_t& out) const override {
        const n4m_status_t st = n4m_model_selection_aom_calibration_predict(
            &X, branch_, coef_.data(), size_of(coef_), state_.data(), size_of(state_), &out);
        if (st != N4M_OK) set_error(ctx, "AOM calibration predict failed");
        return st;
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        n4m_state_write_i64(&w, branch_);
        n4m_state_write_f64_array(&w, coef_.data(), size_of(coef_));
        n4m_state_write_f64_array(&w, state_.data(), size_of(state_));
        StateBlock block;
        block.tag = kTagCalibration;
        block.bytes = std::move(w.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params&,
                            const std::vector<StateBlock>& blocks) override {
        reset();
        std::int64_t branch = -1, p = 0;
        bool ok = blocks.size() == 1 && blocks[0].tag == kTagCalibration;
        n4m_state_reader_t r(ok ? blocks[0].bytes.data() : nullptr,
                             ok ? blocks[0].bytes.size() : 0);
        ok = ok && n4m_state_read_i64(&r, &branch) && branch >= 0 && branch <= 2 &&
             n4m_state_peek_array_length(&r, std::int64_t{1} << 31, &p) && p > 0;
        if (ok) {
            coef_.resize(static_cast<std::size_t>(p));
            state_.resize(static_cast<std::size_t>(2 * p + 2));
            ok = n4m_state_read_f64_array(&r, coef_.data(), p) &&
                 n4m_state_read_f64_array(&r, state_.data(), 2 * p + 2) && r.remaining() == 0;
        }
        if (!ok) {
            reset();
            set_error(ctx, "AOM calibration state does not match the method");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        branch_ = static_cast<std::int32_t>(branch);
        return N4M_OK;
    }

    // The selected branch is one of the requested branches, and the ridge
    // penalties are relative to the data scale only with head ridge and no
    // explicit alphas (the alpha base is 1 otherwise). The other parameters
    // only shaped the calibration search.
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        const std::vector<std::int64_t> branches = params.get_ints("branches");
        if (std::find(branches.begin(), branches.end(), branch_) == branches.end()) {
            return contradicts(ctx, "branches");
        }
        const bool relative = params.get_int("head") == 1 && params.get_doubles("alphas").empty();
        if (!relative && state_[coef_.size() * 2 + 1] != 1.0) return contradicts(ctx, "head, alphas");
        return N4M_OK;
    }

  private:
    void reset() noexcept {
        branch_ = 0;
        coef_.clear();
        state_.clear();
        result_.reset();
    }
    std::int32_t branch_ = 0;
    std::vector<double> coef_;
    std::vector<double> state_;
    ResultPtr result_;
};

// ---- AOM preprocessing ------------------------------------------------------

constexpr std::uint32_t kTagWidth = 0x31504F41u;  // "AOP1"

// The strict-linear operator bank mixed by the gating weights (soft: mean of
// the operator outputs, hard: the first operator). Row-wise and stateless:
// the fitted state is the input width.
class AomPreprocessingAdapter final : public Adapter {
  public:
    std::uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE;
    }
    std::int64_t n_features_in() const noexcept override { return width_; }
    std::int64_t n_outputs() const noexcept override { return 0; }
    std::int64_t transform_cols() const noexcept override { return width_; }

    const n4m_method_result_t* fit_result() const noexcept override { return projection_.get(); }

    // Fit checks the operators on the training rows.
    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        n4m_status_t st = build(ctx, params, in.X->cols);
        ResultPtr result;
        if (st == N4M_OK && !projection_) st = apply(ctx, *in.X, result);
        if (st != N4M_OK) width_ = 0;
        return st;
    }

    n4m_status_t transform(n4m_context_t* ctx, const n4m_matrix_view_t& X,
                           n4m_matrix_view_t& out) const override {
        ResultPtr result;
        if (projection_) {
            if (out.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
            if (out.rows != X.rows || out.cols != width_ || X.cols != width_)
                return N4M_ERR_SHAPE_MISMATCH;
            const auto p = static_cast<std::size_t>(width_);
            const auto n = static_cast<std::size_t>(X.rows);
            const auto& matrix = projection_->double_arrays.at("operator_matrix");
            std::vector<double> storage, product(n * p);
            const auto x = contiguous_view(X, storage);
            n4m::linalg::gemm(n4m::linalg::Trans_No, n4m::linalg::Trans_No, n, p, p, 1.0,
                static_cast<const double*>(x.data), p, matrix.data(), p, 0.0, product.data(), p);
            auto* values = static_cast<double*>(out.data);
            for (std::int64_t i = 0; i < out.rows; ++i)
                for (std::int64_t j = 0; j < width_; ++j)
                    values[i * out.row_stride + j * out.col_stride] =
                        product[static_cast<std::size_t>(i * width_ + j)];
            return N4M_OK;
        }
        n4m_status_t st = apply(ctx, X, result);
        const double* values = nullptr;
        std::int64_t rows = 0, cols = 0;
        if (st == N4M_OK) {
            st = n4m_method_result_get_double_matrix(result.get(), "transformed", &values, &rows,
                                                     &cols);
        }
        if (st != N4M_OK) return st;
        if (out.dtype != N4M_DTYPE_F64) return N4M_ERR_DTYPE_MISMATCH;
        if (rows != out.rows || cols != out.cols) return N4M_ERR_SHAPE_MISMATCH;
        auto* dst = static_cast<double*>(out.data);
        for (std::int64_t i = 0; i < rows; ++i) {
            for (std::int64_t j = 0; j < cols; ++j) {
                dst[i * out.row_stride + j * out.col_stride] = values[i * cols + j];
            }
        }
        return N4M_OK;
    }

    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        n4m_state_write_i64(&w, width_);
        StateBlock block;
        block.tag = kTagWidth;
        block.bytes = std::move(w.bytes);
        out.push_back(std::move(block));
        return N4M_OK;
    }

    n4m_status_t load_state(n4m_context_t* ctx, const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        width_ = 0;
        std::int64_t width = 0;
        bool ok = blocks.size() == 1 && blocks[0].tag == kTagWidth;
        n4m_state_reader_t r(ok ? blocks[0].bytes.data() : nullptr,
                             ok ? blocks[0].bytes.size() : 0);
        ok = ok && n4m_state_read_i64(&r, &width) && width > 0 &&
             width <= (std::int64_t{1} << 31) && r.remaining() == 0;
        if (!ok) {
            set_error(ctx, "AOM preprocessing state must be one AOP1 block");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return build(ctx, params, width);
    }

    // The state is the input width; the operator bank and gating mode are
    // replayed by build().
    n4m_status_t check_params(n4m_context_t*, const Params&) const override { return N4M_OK; }

  private:
    n4m_status_t build(n4m_context_t* ctx, const Params& params, std::int64_t width) {
        width_ = 0;
        gate_.reset();
        projection_.reset();
        n4m_status_t st = operator_bank(ctx, params, bank_);
        if (st != N4M_OK) return st;
        if (params.get_int("gating_mode") == 2) {
            const auto p = static_cast<std::size_t>(width);
            const auto matrix = params.get_doubles("input_matrix");
            const auto shift = params.get_int("fixed_shift");
            if (width <= 0 || p > std::vector<double>().max_size() / p ||
                (!matrix.empty() && matrix.size() != p * p) || shift <= -width || shift >= width) {
                set_error(ctx, "compose requires a square input_matrix and a shift smaller than the width");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            std::vector<double> input(p * p, 0.0), product;
            for (std::size_t i = 0; i < p; ++i) {
                for (std::int64_t j = 0; j < width; ++j) {
                    const auto src = j - shift;
                    if (src < 0 || src >= width) continue;
                    const auto k = static_cast<std::size_t>(src);
                    input[i * p + static_cast<std::size_t>(j)] =
                        matrix.empty() ? static_cast<double>(i == k) : matrix[i * p + k];
                }
            }
            st = core::apply_aom_chain(*ctx, bank_->entries(), input, p, p, product);
            if (st != N4M_OK) return st;
            projection_ = std::make_unique<n4m_method_result_s>();
            projection_->set_double_matrix("operator_matrix", std::move(product), width, width);
            width_ = width;
            return N4M_OK;
        }
        n4m_gating_strategy_t* gate = nullptr;
        st = n4m_gating_strategy_create(
            &gate, static_cast<n4m_gating_mode_t>(params.get_int("gating_mode")));
        if (st != N4M_OK) return st;
        gate_.reset(gate);
        width_ = width;
        return N4M_OK;
    }

    n4m_status_t apply(n4m_context_t* ctx, const n4m_matrix_view_t& X, ResultPtr& out) const {
        n4m_method_result_t* raw = nullptr;
        const n4m_status_t st = n4m_model_selection_aom_preprocessing_fit(
            ctx, bank_.get(), gate_.get(), &X, nullptr, &raw);
        out.reset(raw);
        return st;
    }

    BankPtr bank_;
    GatePtr gate_;
    std::unique_ptr<n4m_method_result_s> projection_;
    std::int64_t width_ = 0;
};

}  // namespace

std::unique_ptr<Adapter> make_aom_sweep(const MethodSpec&) {
    return input_affine(fit_aom_sweep, "intercept");
}

std::unique_ptr<Adapter> make_aom_chain_screen_refit(const MethodSpec&) {
    return input_affine(fit_campaign<false>, "intercept");
}

std::unique_ptr<Adapter> make_aom_staged_chain_campaign(const MethodSpec&) {
    return input_affine(fit_campaign<true>, "intercept");
}

std::unique_ptr<Adapter> make_aom_chain_sweep(const MethodSpec&) {
    return input_affine(fit_aom_chain_sweep, "intercept");
}

std::unique_ptr<Adapter> make_aom_chain_fixed_fit(const MethodSpec&) {
    return input_affine(fit_aom_chain_fixed, "intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_global(const MethodSpec&) {
    return input_affine(fit_aom_ridge_global, "intercept");
}

std::unique_ptr<Adapter> make_aom_robust_hpo(const MethodSpec&) {
    return input_affine(fit_aom_robust_hpo, "intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_blender(const MethodSpec&) {
    return input_affine(fit_aom_ridge_blender, "intercept");
}

std::unique_ptr<Adapter> make_aom_operator_pls_stack(const MethodSpec&) {
    return input_affine(fit_aom_operator_pls_stack, "input_intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_superblock(const MethodSpec&) {
    return input_affine(fit_ridge_superblock, "intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_mkl_superblock(const MethodSpec&) {
    return input_affine(fit_ridge_mkl_superblock, "intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_active_superblock(const MethodSpec&) {
    return input_affine(fit_ridge_active_superblock, "intercept");
}

std::unique_ptr<Adapter> make_aom_pls_superblock(const MethodSpec&) {
    return input_affine(fit_pls_superblock, "intercept");
}

std::unique_ptr<Adapter> make_aom_ridge_pls_superblock(const MethodSpec&) {
    return input_affine(fit_ridge_pls_superblock, "intercept");
}

std::unique_ptr<Adapter> make_aom_chain_ridge_pls(const MethodSpec&) {
    return input_affine(fit_chain_ridge_pls, "intercept");
}

std::unique_ptr<Adapter> make_aom_pls(const MethodSpec&) {
    return input_affine(fit_aom_pls, "intercept");
}

std::unique_ptr<Adapter> make_pop_pls(const MethodSpec&) {
    return input_affine(fit_pop_pls, "intercept");
}

std::unique_ptr<Adapter> make_aom_calibration(const MethodSpec&) {
    return std::make_unique<CalibrationAdapter>();
}

std::unique_ptr<Adapter> make_aom_preprocessing(const MethodSpec&) {
    return std::make_unique<AomPreprocessingAdapter>();
}

n4m_status_t run_aom_chain_scores(n4m_context_t* ctx, const Params& params,
                                  const FitInputs& inputs, n4m_method_result_t** out) {
    n4m_config_t* raw = nullptr;
    n4m_status_t status = n4m_config_create(&raw);
    if (status != N4M_OK) return status;
    const std::unique_ptr<n4m_config_t, decltype(&n4m_config_destroy)> config(raw, n4m_config_destroy);
    status = n4m_config_set_aom_score_only(raw, 1);
    if (status == N4M_OK) status = n4m_config_set_center_x(raw, params.get_bool("center_x"));
    if (status == N4M_OK) status = n4m_config_set_scale_x(raw, params.get_bool("scale_x"));
    if (status == N4M_OK) status = n4m_config_set_center_y(raw, params.get_bool("center_y"));
    if (status == N4M_OK) status = n4m_config_set_scale_y(raw, params.get_bool("scale_y"));
    if (status == N4M_OK) {
        status = n4m_config_set_aom_pls_score_mode(
            raw, static_cast<n4m_aom_pls_score_mode_t>(params.get_int("pls_score_mode")));
    }
    if (status != N4M_OK) return status;
    return fit_aom_chain_sweep(ctx, raw, params, inputs, out);
}

}  // namespace n4m::estimator
