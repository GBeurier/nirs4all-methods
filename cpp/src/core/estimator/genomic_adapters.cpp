// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "genomic_adapters.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <unordered_map>

#include "core/genomic/prediction.hpp"
#include "core/genomic/prune.hpp"
#include "core/mixed/inference.hpp"
#include "generated_factories.hpp"
#include "state_io.hpp"

namespace n4m::estimator {
namespace {
namespace g = core::genomic;
namespace m = core::mixed;
using g::Indices;
using g::Vector;
using IDs = std::vector<int64_t>;
using g::Kernel;
using std::size_t;
constexpr uint32_t tag = 0x314e4547;  // GEN1

g::Calls calls(const n4m_matrix_view_t& x) {
    g::Calls a{static_cast<size_t>(x.rows), static_cast<size_t>(x.cols)};
    a.doses = {static_cast<const double*>(x.data), x.row_stride, x.col_stride};
    return a;
}
n4m_status_t invalid(n4m_context_t* ctx, const char* message) {
    set_error(ctx, message);
    return N4M_ERR_INVALID_ARGUMENT;
}
Indices sequence(size_t n) {
    Indices v(n);
    std::iota(v.begin(), v.end(), size_t{0});
    return v;
}
void column(core::MethodResult& r, const char* name, const Vector& values) {
    r.set_double_matrix(name, values, static_cast<int64_t>(values.size()), 1);
}
n4m_status_t training(
    n4m_context_t* ctx, const g::Calls& a, const int64_t* groups, const g::Filters& f, g::QC& q) {
    if (!a.valid())
        return invalid(ctx, "invalid marker matrix or strides");
    auto st = g::qc(a, sequence(a.samples), f, q, groups);
    if (st != N4M_OK) {
        set_error(ctx,
                  groups
                      ? "expected doses in [0, 2] or NaN and identical calls within each genotype"
                  : f.min_hwe > 0 ? "Hardy-Weinberg filtering requires calls 0, 1, 2 or NaN"
                                  : "expected marker doses in [0, 2] or NaN");
        return st;
    }
    if (q.kept.empty())
        return invalid(ctx, "no marker variation remains after filtering");
    return N4M_OK;
}
}  // namespace
n4m_status_t check_doses(n4m_context_t* ctx, const n4m_matrix_view_t& x) {
    auto a = calls(x);
    if (!a.valid())
        return invalid(ctx, "invalid marker matrix or strides");
    for (size_t i = 0; i < a.samples; ++i)
        for (size_t j = 0; j < a.markers; ++j) {
            double v = m::at(a.doses, i, j);
            if (v < 0 || v > 2)
                return invalid(ctx, "expected marker doses in [0, 2] or NaN");
        }
    return N4M_OK;
}
n4m_status_t select_markers(n4m_context_t* ctx,
                            const Params& p,
                            const FitInputs& in,
                            n4m_method_result_t** out) {
    auto a = calls(*in.X);
    g::QC q;
    g::Filters f;
    if (!in.feature_groups) {
        f.min_maf = p.get_double("min_maf");
        f.max_missing = p.get_double("max_missing");
        f.min_hwe = p.get_double("min_hwe");
    }
    auto st = training(ctx, a, nullptr, f, q);
    if (st != N4M_OK)
        return st;
    if (in.feature_groups) {
        Vector positions;
        if (!in.axis) {
            positions.resize(a.markers);
            std::iota(positions.begin(), positions.end(), 0.);
        }
        st = g::prune(a,
                      q,
                      in.feature_groups,
                      in.axis ? in.axis : positions.data(),
                      q.kept,
                      static_cast<size_t>(p.get_int("window_size")),
                      p.get_double("threshold"));
        if (st != N4M_OK) {
            set_error(
                ctx,
                "LD pruning requires contiguous chromosomes and nondecreasing finite positions within each");
            return st;
        }
    }
    auto r = std::make_unique<n4m_method_result_t>();
    r->set_int64_vector("selected_indices", IDs(q.kept.begin(), q.kept.end()));
    r->set_int64_vector("qc_reason", IDs(q.reason.begin(), q.reason.end()));
    column(*r, "frequency", q.frequency);
    column(*r, "call_rate", q.rate);
    column(*r, "hwe", q.hwe);
    *out = r.release();
    return N4M_OK;
}

namespace {
// Each segment keeps input column order. Order the terms by first occurrence,
// then additive before the optional second relationship.
struct Terms {
    std::vector<g::Spec> specs;
    IDs labels;
    bool build(const g::QC& q, Kernel kind, double gamma, const int64_t* segments) {
        std::unordered_map<int64_t, size_t> index;
        for (size_t j = 0; j < q.frequency.size(); ++j) {
            auto id = segments ? segments[j] : 0;
            auto [it, added] = index.emplace(id, index.size());
            if (added) {
                specs.push_back({kind, gamma, {}});
                labels.push_back(id);
            }
            if (!q.reason[j])
                specs[it->second].markers.push_back(j);
        }
        for (const auto& s : specs)
            if (s.markers.empty())
                return false;
        if (kind == Kernel::dominance || kind == Kernel::epistasis) {
            auto blocks = std::move(specs);
            auto ids = std::move(labels);
            for (size_t i = 0; i < blocks.size(); ++i) {
                specs.push_back({Kernel::additive, gamma, blocks[i].markers});
                specs.push_back(std::move(blocks[i]));
                labels.insert(labels.end(), 2, ids[i]);
            }
        }
        return true;
    }
};
n4m_status_t explain(n4m_context_t* ctx, const g::Model& model, n4m_status_t st) {
    if (model.refusal != g::Refusal::none) {
        ctx->set_errorf(
            "exact fit needs %llu bytes, over memory_limit. Consider method=approximate for additive, standardized or dominance REML",
            static_cast<unsigned long long>(model.required_bytes));
        return st;
    }
    const char* msg = "invalid genomic fit inputs or unobserved genotype";
    using R = m::Reason;
    switch (model.fit.report.reason) {
    case R::no_variation:
        msg = "no response variation after fitting the intercept";
        break;
    case R::saturated:
        msg = "no residual degrees of freedom";
        break;
    case R::confounded:
        msg = "confounded variance terms after intercept projection";
        break;
    case R::residual_boundary:
        msg = "zero residual variance at the likelihood boundary";
        break;
    case R::kernel:
        msg = "invalid genomic relationship matrix";
        break;
    case R::factor:
        msg = "covariance factorization failed";
        break;
    case R::line_search:
        msg = "variance optimization line search failed";
        break;
    case R::budget:
        msg = "variance optimization iteration limit reached";
        break;
    case R::memory:
        msg = "insufficient memory for genomic fit";
        break;
    default:
        break;
    }
    switch (model.approximation.failure) {
    case m::Failure::lanczos_limit:
        msg = "Lanczos iteration limit reached";
        break;
    case m::Failure::cg_limit:
        msg = "conjugate gradient iteration limit reached";
        break;
    case m::Failure::cg_breakdown:
        msg = "conjugate gradient solver breakdown";
        break;
    case m::Failure::uncertainty:
        msg = "Monte Carlo uncertainty unavailable";
        break;
    default:
        break;
    }
    set_error(ctx, msg);
    return st;
}

void diagnostics(n4m_method_result_t& r,
                 const g::Model& model,
                 const g::QC& q,
                 const Terms& terms) {
    const auto& fit = model.fit;
    const auto& mc = model.approximation;
    const bool approx = model.method == g::Method::approximate;
    const size_t k = fit.variance.size();
    Vector se(k, std::numeric_limits<double>::quiet_NaN());
    if (!approx)
        for (size_t i = 0; i < k; ++i) {
            m::Delta delta;
            auto component = [i](const Vector& v, Vector& gradient) {
                gradient.assign(v.size(), 0);
                gradient[i] = 1;
                return v[i];
            };
            if (m::variance_function(fit, component, delta) == N4M_OK && delta.se)
                se[i] = *delta.se;
        }
    column(r, "variance", fit.variance);
    column(r, "variance_se", se);
    column(r, "variance_mcse", approx ? mc.variance_se : Vector(k));
    r.set_scalar("likelihood", fit.likelihood);
    r.set_scalar("likelihood_mcse", mc.likelihood_se);
    r.set_scalar("intercept", fit.blue[0]);
    double total = std::accumulate(fit.variance.begin(), fit.variance.end() - 1, 0.);
    r.set_scalar("heritability", total / (total + fit.variance.back()));
    r.set_string_vector(
        "heritability_definition",
        {"sum of genetic variances / (sum of genetic variances + residual variance), unit plot weight and unit kernel diagonals"});
    r.set_string_vector("method", {approx ? "approximate" : "exact"});
    r.set_string_vector("criterion", {fit.reml ? "REML" : "ML"});
    r.set_scalar("iterations", static_cast<double>(fit.report.iterations));
    r.set_scalar("cg_iterations", static_cast<double>(mc.cg_iterations));
    r.set_scalar("lanczos_steps", static_cast<double>(mc.lanczos_steps));
    if (approx)
        column(r, "solver_residuals", mc.residuals);
    r.set_double_matrix(
        "blup", model.genetic, static_cast<int64_t>(k - 1), static_cast<int64_t>(q.rows.size()));
    r.set_int64_vector("genotype_rows", IDs(q.rows.begin(), q.rows.end()));
    r.set_int64_vector("term_segments", terms.labels);
    column(r, "frequency", q.frequency);
    if (terms.specs.front().kind != Kernel::gaussian)
        column(r, "marker_effects", model.effects.slope);
}
bool read_vector(n4m_state_reader_t& reader, Vector& v, int64_t length = -1) {
    int64_t n;
    if (!n4m_state_peek_array_length(&reader, INT_MAX, &n) || n <= 0
        || (length >= 0 && n != length))
        return false;
    v.resize(static_cast<size_t>(n));
    return n4m_state_read_f64_array(&reader, v.data(), n) != 0;
}
bool finite_values(const Vector& v) {
    return std::all_of(v.begin(), v.end(), [](double x) {
        return std::isfinite(x);
    });
}
class Genomic final : public Adapter {
    bool gaussian_;
    Kernel kind_ = Kernel::additive;
    double gamma_ = 1;
    g::Model point_;
    Vector reference_;
    IDs segments_;
    std::unique_ptr<n4m_method_result_t> result_;

    bool nonlinear() const {
        return kind_ != Kernel::additive && kind_ != Kernel::standardized;
    }
    g::Calls reference() const {
        g::Calls a{point_.fit.dual.size(), point_.effects.slope.size()};
        a.doses = {reference_.data(), n_features_in(), 1};
        return a;
    }
    Kernel kind(const Params& p) const {
        return gaussian_ ? Kernel::gaussian : static_cast<Kernel>(p.get_int("relationship"));
    }
    bool segmented(const Params& p) const {
        return !gaussian_ && p.get_bool("by_segment");
    }

public:
    explicit Genomic(bool gaussian) : gaussian_(gaussian) {
    }
    uint64_t capabilities() const noexcept override {
        return N4M_CAP_PREDICT | N4M_CAP_SERIALIZABLE
               | (gaussian_ || (nonlinear() && !reference_.empty()) ? N4M_CAP_RETAINS_TRAINING_ROWS : 0);
    }
    int64_t n_features_in() const noexcept override {
        return static_cast<int64_t>(point_.effects.slope.size());
    }
    int64_t n_outputs() const noexcept override {
        return 1;
    }
    const n4m_method_result_t* fit_result() const noexcept override {
        return result_.get();
    }

    n4m_status_t fit(n4m_context_t* ctx, const Params& p, const FitInputs& in) override {
        if (in.Y->cols != 1)
            return invalid(ctx, "genomic regression requires one response column");
        kind_ = kind(p);
        g::FitOptions opt;
        opt.solver.reml = p.get_bool("reml");
        if (gaussian_) {
            gamma_ = p.get_double("gamma");
            if (!(gamma_ > 0))
                return invalid(ctx, "gamma must be positive");
        } else {
            auto limit = static_cast<uint64_t>(p.get_int("memory_limit"));
            if (limit)
                opt.memory_limit = static_cast<size_t>(std::min<uint64_t>(limit, SIZE_MAX));
            if (p.get_int("method")) {
                if (!opt.solver.reml || kind_ == Kernel::epistasis)
                    return invalid(
                        ctx,
                        "approximate fitting requires REML and additive, standardized or dominance relationships");
                opt.method = g::Method::approximate;
                opt.approximate = {static_cast<size_t>(p.get_int("n_probes")),
                                   p.get_double("solver_tol"),
                                   static_cast<size_t>(p.get_int("max_iter")),
                                   static_cast<uint64_t>(p.get_int("random_state"))};
                if (!(opt.approximate.solver_tol > 0 && opt.approximate.solver_tol < 1))
                    return invalid(ctx, "solver_tol must be strictly between zero and one");
            }
        }
        auto a = calls(*in.X);
        g::QC q;
        auto st = training(ctx, a, in.groups, {}, q);
        if (st != N4M_OK)
            return st;
        if (kind_ == Kernel::dominance)
            for (auto j : q.kept)
                if (!std::isfinite(q.hwe[j]))
                    return invalid(ctx, "dominance requires calls 0, 1, 2 or NaN");
        Terms terms;
        if (!terms.build(q, kind_, gamma_, segmented(p) ? in.feature_groups : nullptr))
            return invalid(ctx, "no marker variation in a requested segment");
        Vector y(a.samples), ones(a.samples, 1.);
        Indices incidence = sequence(a.samples);
        std::unordered_map<int64_t, size_t> index;
        for (size_t i = 0; i < a.samples; ++i) {
            if (in.groups)
                incidence[i] = index.emplace(in.groups[i], index.size()).first->second;
            y[i] =
                static_cast<const double*>(in.Y->data)[i * static_cast<size_t>(in.Y->row_stride)];
            if (!std::isfinite(y[i]))
                return invalid(ctx, "genomic training responses must be finite");
            if (in.sample_weight
                && (!std::isfinite(in.sample_weight[i]) || in.sample_weight[i] <= 0))
                return invalid(ctx, "sample_weight must be finite and positive");
        }
        if (std::all_of(y.begin(), y.end(), [&](double v) {
                return v == y.front();
            }))
            return invalid(ctx, "no response variation after fitting the intercept");
        m::Data data{a.samples,
                     1,
                     q.rows.size(),
                     {ones.data(), 1, 1},
                     y.data(),
                     incidence.data(),
                     in.sample_weight,
                     {}};
        g::Model model;
        st = g::fit(a, q, data, terms.specs, opt, model);
        if (st != N4M_OK)
            return explain(ctx, model, st);
        result_ = std::make_unique<n4m_method_result_t>();
        diagnostics(*result_, model, q, terms);
        // The live exact fit also serves uncertainty queries. GEN1 retains
        // its compact point-only format. Only nonlinear point predictions
        // need reference rows in that file.
        point_ = std::move(model);
        if (nonlinear() || (point_.method == g::Method::exact && point_.space == g::Space::entity)) {
            if (nonlinear() && segmented(p))
                segments_.assign(in.feature_groups, in.feature_groups + a.markers);
            for (auto& term : point_.terms)
                term.rows = sequence(q.rows.size());
            reference_.reserve(q.rows.size() * a.markers);
            for (auto i : q.rows)
                for (size_t j = 0; j < a.markers; ++j)
                    reference_.push_back(a(i, j));
        }
        return N4M_OK;
    }
    n4m_status_t
    predict(n4m_context_t* ctx, const n4m_matrix_view_t& x, n4m_matrix_view_t& out) const override {
        auto st = check_doses(ctx, x);
        if (st != N4M_OK)
            return st;
        auto ref = reference();
        Vector values;
        st = g::predict_intercept(point_, calls(x), values, nonlinear() ? &ref : nullptr);
        if (st != N4M_OK) {
            set_error(ctx,
                      kind_ == Kernel::dominance ? "dominance requires calls 0, 1, 2 or NaN"
                                                 : "genomic point prediction failed");
            return st;
        }
        for (int64_t i = 0; i < x.rows; ++i)
            static_cast<double*>(out.data)[i * out.row_stride] = values[static_cast<size_t>(i)];
        return N4M_OK;
    }
    n4m_status_t query(n4m_context_t* ctx, const std::string& op, const FitInputs& in,
                       n4m_method_result_t** out) const override {
        if (op != "predict")
            return N4M_ERR_UNSUPPORTED;
        if (point_.method == g::Method::approximate)
            return invalid(ctx, "prediction uncertainty unavailable for an approximate fit");
        if (point_.fit.reduced.d.empty())
            return invalid(ctx, "GEN1 stores point predictions only, refit for uncertainty");
        if (in.X->cols != n_features_in())
            return invalid(ctx, "wrong marker count for predict");
        auto st = check_doses(ctx, *in.X);
        if (st != N4M_OK)
            return st;
        auto ref = reference();
        g::Prediction prediction;
        auto x = calls(*in.X);
        st = g::predict(point_, x, Vector(x.samples, 1.), prediction, &ref);
        if (st != N4M_OK) {
            set_error(ctx, "genomic prediction with uncertainty failed");
            return st;
        }
        auto result = std::make_unique<n4m_method_result_t>();
        column(*result, "mean", prediction.mean);
        column(*result, "pev", prediction.pev);
        column(*result, "genetic_pev", prediction.genetic_pev);
        column(*result, "reliability", prediction.reliability);
        *out = result.release();
        return N4M_OK;
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        n4m_state_writer_t w;
        auto write = [&](const Vector& v) {
            n4m_state_write_f64_array(&w, v.data(), static_cast<int64_t>(v.size()));
        };
        n4m_state_write_i64(&w, static_cast<int64_t>(kind_));
        n4m_state_write_f64(&w, point_.fit.blue[0]);
        write(point_.effects.slope);
        write(point_.effects.mean);
        if (nonlinear()) {
            n4m_state_write_f64(&w, gamma_);
            n4m_state_write_i64_array(&w, segments_.data(), static_cast<int64_t>(segments_.size()));
            write(point_.fit.dual);
            write(point_.fit.variance);
            write(reference_);
        }
        out.push_back({tag, std::move(w.bytes)});
        return N4M_OK;
    }
    n4m_status_t load_state(n4m_context_t* ctx,
                            const Params& p,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks.front().tag != tag)
            return N4M_ERR_CORRUPT_BUFFER;
        auto& bytes = blocks.front().bytes;
        n4m_state_reader_t r(bytes.data(), bytes.size());
        int64_t code;
        kind_ = kind(p);
        auto& fit = point_.fit;
        fit.blue.resize(1);
        auto& e = point_.effects;
        if (!n4m_state_read_i64(&r, &code) || code != static_cast<int64_t>(kind_)
            || !n4m_state_read_f64(&r, fit.blue.data()) || !finite_values(fit.blue)
            || !read_vector(r, e.slope) || !finite_values(e.slope)
            || !read_vector(r, e.mean, n_features_in()))
            return N4M_ERR_CORRUPT_BUFFER;
        for (double x : e.mean)
            if (!(x >= 0 && x <= 2))
                return N4M_ERR_CORRUPT_BUFFER;
        if (nonlinear()) {
            int64_t n = segmented(p) ? n_features_in() : 0;
            segments_.resize(static_cast<size_t>(n));
            if (!n4m_state_read_f64(&r, &gamma_)
                || gamma_ != (gaussian_ ? p.get_double("gamma") : 1.) || !(gamma_ > 0)
                || !n4m_state_read_i64_array(&r, segments_.data(), n) || !read_vector(r, fit.dual)
                || !finite_values(fit.dual) || !read_vector(r, fit.variance)
                || !finite_values(fit.variance) || fit.variance.back() <= 0
                || *std::min_element(fit.variance.begin(), fit.variance.end()) < 0
                || !read_vector(
                    r, reference_, n_features_in() * static_cast<int64_t>(fit.dual.size())))
                return N4M_ERR_CORRUPT_BUFFER;
            g::QC q;
            Terms terms;
            if (training(ctx, reference(), nullptr, {}, q) != N4M_OK
                || !terms.build(q, kind_, gamma_, n ? segments_.data() : nullptr)
                || fit.variance.size() != terms.specs.size() + 1)
                return N4M_ERR_CORRUPT_BUFFER;
            for (auto j : q.kept)
                if ((kind_ == Kernel::dominance && !std::isfinite(q.hwe[j]))
                    || (!gaussian_ && e.mean[j] != 2 * q.frequency[j]))
                    return N4M_ERR_CORRUPT_BUFFER;
            for (const auto& s : terms.specs) {
                point_.terms.emplace_back();
                if (g::coding(q, s, point_.terms.back()) != N4M_OK)
                    return N4M_ERR_CORRUPT_BUFFER;
            }
        }
        fit.report.status = N4M_OK;
        return r.remaining() ? N4M_ERR_CORRUPT_BUFFER : N4M_OK;
    }
    n4m_status_t check_params(n4m_context_t*, const Params&) const override {
        // Relationship and bandwidth are checked before rebuilding the codings.
        return N4M_OK;
    }
};
}  // namespace
std::unique_ptr<Adapter> make_gblup(const MethodSpec&) {
    return std::make_unique<Genomic>(false);
}
std::unique_ptr<Adapter> make_rkhs(const MethodSpec&) {
    return std::make_unique<Genomic>(true);
}
}  // namespace n4m::estimator
