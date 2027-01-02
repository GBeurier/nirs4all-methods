// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/genomic/crosses.hpp"
#include "core/genomic/rank.hpp"
#include "core/genomic/relationship.hpp"
#include "core/genomic/stability.hpp"
#include "core/genomic/stages.hpp"
#include "labelled.hpp"

namespace n4m::estimator {
namespace {
using namespace labelled;
namespace g = core::genomic;
using IDs = std::vector<int64_t>;

m::Matrix matrix(const Vector& v, size_t width) {
    return {v.data(), static_cast<int64_t>(width), 1};
}
g::Calls calls(const n4m_matrix_view_t& x) {
    return {static_cast<size_t>(x.rows),
            static_cast<size_t>(x.cols),
            nullptr,
            nullptr,
            0,
            {static_cast<const double*>(x.data), x.row_stride, x.col_stride}};
}
const Named* field(Inputs& in, int kind, const string& name, size_t n, bool required = true) {
    auto v = in.take(kind, name);
    if (!v)
        v = in.take(kind, ".data." + name);
    require(!required || v, "missing " + name);
    if (v)
        require(static_cast<size_t>(v->matrix->rows) == n, "wrong length for " + name);
    return v;
}
Strings factor(Inputs& in, const string& key, size_t n, bool required = true) {
    auto v = field(in, 1, key, n, required);
    if (!v)
        return {};
    Field f;
    Observations obs;
    decode(*v, f, obs, true, false);
    Strings result;
    for (auto i : obs.codes)
        result.push_back(f.levels[i]);
    return result;
}
Codes sequence(size_t n) {
    Codes v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}
void disjoint(const Strings& mother, const Strings& father) {
    std::set<string> pool(mother.begin(), mother.end());
    for (auto& id : father)
        require(!pool.count(id),
                "C1: shared parents, selfs and reciprocal crosses are unsupported");
}
struct Panel {
    Strings keys;
    Vector reference;
    g::Coding coding{};
    g::Calls view(size_t width) const {
        return {keys.size(), width, nullptr, nullptr, 0, matrix(reference, width)};
    }
    void initialize(size_t width, bool inbred) {
        require(!keys.empty() && width && product(keys.size(), width) == reference.size(),
                "marker dimensions");
        labels_unique();
        if (inbred)
            for (double v : reference)
                require(v == 0 || v == 2 || std::isnan(v),
                        "C3/C4/C5: inbred diploid parents require 0, 2 or missing");
        g::QC qc;
        require(g::qc(view(width), sequence(keys.size()), {}, qc) == N4M_OK
                    && g::coding(qc, {}, coding) == N4M_OK,
                "invalid marker dose or no variable training markers");
    }
    void labels_unique() const {
        std::set<string> seen;
        for (auto& key : keys)
            require(!key.empty() && seen.insert(key).second, "duplicate or empty id");
    }
    // A named query can contain new lines, but cannot change a reference
    // genotype or assign two marker profiles to the same new id.
    Codes identify(const Strings& names, const g::Calls& x, size_t offset) const {
        Map index;
        for (size_t i = 0; i < keys.size(); ++i)
            index.emplace(keys[i], i);
        Codes result;
        for (size_t i = 0; i < names.size(); ++i) {
            auto [it, added] = index.emplace(names[i], keys.size() + i);
            const size_t k = it->second;
            result.push_back(k);
            if (added)
                continue;
            for (size_t j = 0; j < coding.width; ++j) {
                double old = k < keys.size() ? reference[k * coding.width + j]
                                             : m::at(x.doses, k - keys.size(), offset + j);
                double value = m::at(x.doses, i, offset + j);
                require(value == old || (std::isnan(value) && std::isnan(old)),
                        "conflicting calls for ", names[i]);
            }
        }
        return result;
    }
    Vector kernel() const {
        Vector K;
        require(g::relationship(view(coding.width), coding, K) == N4M_OK, "relationship failed");
        return K;
    }
    Codes train(const Strings& names,
                const g::Calls& x,
                const Vector& y,
                size_t offset,
                size_t width,
                bool inbred) {
        Map index;
        Codes ids;
        for (size_t i = 0; i < names.size(); ++i) {
            if (std::isnan(y[i]))
                continue;
            auto [it, added] = index.emplace(names[i], index.size());
            if (added)
                keys.push_back(names[i]);
            ids.push_back(it->second);
            for (size_t j = 0; j < width; ++j) {
                double v = m::at(x.doses, i, j + offset);
                if (added)
                    reference.push_back(v);
                else {
                    double old = reference[it->second * width + j];
                    require(v == old || (std::isnan(v) && std::isnan(old)),
                            "conflicting calls for ", names[i]);
                }
            }
        }
        initialize(width, inbred);
        return ids;
    }
    void cross(g::Calls x, size_t offset, bool inbred, Vector& rows, Vector& diag) const {
        x.markers = coding.width;
        x.doses.data += offset * static_cast<size_t>(x.doses.across);
        for (size_t i = 0; i < x.samples; ++i)
            for (size_t j = 0; j < x.markers; ++j) {
                double v = m::at(x.doses, i, j);
                require(!(v < 0 || v > 2) && (!inbred || std::isnan(v) || v == 0 || v == 2),
                        "invalid query dose (C3: no heterozygous parents)");
            }
        require(g::cross_rows(view(coding.width), coding, x, rows, diag) == N4M_OK,
                "invalid query markers");
    }
};

class Breeding final : public Adapter, public FixedDesign {
    bool hybrid;
    size_t width = 0;
    Panel a, b;
    Strings markers;
    Codes left, right, offsets;
    std::vector<Vector> whitening;
    Vector average, means, covariance, stage_variances;
    Strings trial_names, mean_names;
    m::Result model;
    Result report;
    void diagnostics() {
        col(report, "blue", model.blue);
        col(report, "blup", model.blup);
        col(report, "variance", model.variance);
        col(report, "score", model.score);
        ids(report, "dropped", model.report.dropped);
        ids(report, "aliases", model.report.aliases);
        ids(report, "active", model.report.active);
        report.set_string_vector("fixed_names", blue_names);
        report.set_string_vector("variance_names",
                                 hybrid ? Strings{"mother", "father", "mother:father", "units!R"}
                                        : Strings{"vm(genotype, K)", "units!R"});
        report.set_scalar("likelihood", model.likelihood);
        report.set_scalar("rank", static_cast<double>(model.reduced.design.rank));
        report.set_scalar("iterations", static_cast<double>(model.report.iterations));
        report.set_scalar("projected_score", model.report.projected_score);
        report.set_scalar("n_dropped", static_cast<double>(model.report.dropped.size()));
        if (hybrid) {
            Strings maternal, paternal;
            for (auto j : left)
                maternal.push_back(a.keys.at(j));
            for (auto j : right)
                paternal.push_back(b.keys.at(j));
            report.set_string_vector("mother", maternal);
            report.set_string_vector("father", paternal);
        } else {
            report.set_string_vector("genotype", a.keys);
            report.set_string_vector("trials", trial_names);
            report.set_string_vector("mean_genotype", mean_names);
            ids(report, "trial_offsets", offsets);
            col(report, "stage_means", means);
            square(report, "stage_covariance", covariance, means.size());
            col(report, "stage_variance", stage_variances);
        }
    }
    n4m_status_t crosses(const Codes& mom,
                         const Codes& dad,
                         const Vector& y,
                         const Vector& weights,
                         const Vector& design_rows,
                         const m::Options& opt,
                         const Vector& variance) {
        auto A = a.kernel(), B = b.kernel();
        g::Pool u{IDs(a.keys.size()), matrix(A, a.keys.size())},
            v{IDs(b.keys.size()), matrix(B, b.keys.size())};
        std::iota(u.ids.begin(), u.ids.end(), 0);
        std::iota(v.ids.begin(), v.ids.end(), static_cast<int64_t>(a.keys.size()));
        std::map<std::pair<size_t, size_t>, size_t> index;
        std::vector<g::Cross> pairs;
        Codes id;
        for (size_t i = 0; i < y.size(); ++i) {
            auto [it, added] = index.emplace(std::make_pair(mom[i], dad[i]), index.size());
            if (added) {
                pairs.push_back({u.ids[mom[i]], v.ids[dad[i]]});
                left.push_back(mom[i]);
                right.push_back(dad[i]);
            }
            id.push_back(it->second);
        }
        size_t p = blue_names.size();
        m::Data data{y.size(),
                     p,
                     pairs.size(),
                     matrix(design_rows, p),
                     y.data(),
                     id.data(),
                     weights.data(),
                     {}};
        g::Combining fit;
        auto status = g::crosses(u, v, pairs, data, opt, fit, variance);
        model = std::move(fit.fit);
        return status;
    }
    n4m_status_t stages(const Codes& genotype,
                        const Strings& trials,
                        const Strings& block,
                        const Vector& y,
                        const Vector& weights,
                        const Vector& design_rows,
                        const m::Options& opt,
                        const Vector& variance,
                        const Vector& field_variance) {
        size_t p = blue_names.size(), components = block.empty() ? 1 : 2;
        std::map<string, Codes> by_trial;
        for (size_t i = 0; i < y.size(); ++i)
            by_trial[trials[i]].push_back(i);
        require(field_variance.empty() || field_variance.size() == components
                    || field_variance.size() == components * by_trial.size(),
                "stage_variance needs block (if present) and residual per trial");
        Vector stage_design;
        std::vector<g::Trial> estimates;
        offsets.push_back(0);
        for (auto& [key, plots] : by_trial) {
            std::map<size_t, size_t> entries;
            Map blocks;
            for (auto i : plots)
                entries.emplace(genotype[i], entries.size());
            size_t n = plots.size(), k = entries.size();
            Vector x(product(n, k)), response, w, grid(product(k, k)), trial_design(product(k, p));
            IDs keys(k);
            Codes id(n), codes;
            std::vector<bool> seen(k);
            for (size_t j = 0; j < n; ++j) {
                auto i = plots[j], l = entries.at(genotype[i]);
                keys[l] = static_cast<int64_t>(genotype[i]);
                x[j * k + l] = grid[l * k + l] = 1;
                for (size_t h = 0; h < p; ++h) {
                    auto& z = trial_design[l * p + h];
                    require(
                        !seen[l] || z == design_rows[i * p + h],
                        "second-stage predictors must be constant within each trial and genotype");
                    z = design_rows[i * p + h];
                }
                seen[l] = true;
                response.push_back(y[i]);
                w.push_back(weights[i]);
                if (!block.empty())
                    codes.push_back(blocks.emplace(block[i], blocks.size()).first->second);
            }
            m::Data data{n, k, 1, matrix(x, k), response.data(), id.data(), w.data(), {}};
            if (!block.empty())
                data.terms.push_back({m::Covariance::idv, blocks.size(), codes.data()});
            m::Result first;
            auto options = opt;
            options.reml = true;
            size_t start = field_variance.size() == components ? 0 : estimates.size() * components;
            auto status = field_variance.empty()
                              ? m::fit(data, options, first)
                              : m::evaluate(data,
                                            options,
                                            Vector(field_variance.data() + start,
                                                   field_variance.data() + start + components),
                                            first);
            require(status == N4M_OK,
                    "stage one failed in " + key
                        + " (check replication, block identifiability or stage_variance)");
            estimates.emplace_back();
            auto& t = estimates.back();
            require(g::stage_means(data, first, keys, matrix(grid, k), t) == N4M_OK
                        && t.basis.empty(),
                    "non-estimable genotype means in " + key);
            trial_names.push_back(key);
            for (auto l : keys) {
                left.push_back(static_cast<size_t>(l));
                mean_names.push_back(a.keys[left.back()]);
            }
            offsets.push_back(left.size());
            means.insert(means.end(), t.means.begin(), t.means.end());
            stage_design.insert(stage_design.end(), trial_design.begin(), trial_design.end());
            stage_variances.insert(
                stage_variances.end(), first.variance.begin(), first.variance.end());
        }
        covariance.resize(product(means.size(), means.size()));
        for (size_t j = 0; j < estimates.size(); ++j) {
            auto& t = estimates[j];
            size_t n = t.means.size();
            for (size_t i = 0; i < n; ++i)
                std::copy_n(t.covariance.data() + i * n,
                            n,
                            covariance.data() + (offsets[j] + i) * means.size() + offsets[j]);
        }
        auto K = a.kernel();
        IDs keys(a.keys.size());
        std::iota(keys.begin(), keys.end(), 0);
        g::Staged fit;
        auto st =
            g::stage_fit(estimates,
                         keys,
                         matrix(K, keys.size()),
                         p,
                         matrix(stage_design, p),
                         opt,
                         fit,
                         variance.empty() ? std::nullopt : std::optional<double>(variance.front()));
        if (st != N4M_OK)
            return st;
        model = std::move(fit.fit);
        model.blup = std::move(fit.blup);
        whitening = std::move(fit.whitening);
        return N4M_OK;
    }

public:
    explicit Breeding(bool crosses) : hybrid(crosses) {
    }
    uint64_t capabilities() const noexcept override {
        return N4M_CAP_PREDICT | N4M_CAP_SERIALIZABLE | N4M_CAP_RETAINS_TRAINING_ROWS;
    }
    int64_t n_features_in() const noexcept override {
        return static_cast<int64_t>(width * (hybrid ? 2 : 1));
    }
    int64_t n_outputs() const noexcept override {
        return 1;
    }
    const Result* fit_result() const noexcept override {
        return &report;
    }
    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& raw) override {
        Inputs in(raw);
        auto x = calls(*raw.X);
        size_t n = x.samples;
        require(raw.Y->cols == 1 && (!hybrid || x.markers % 2 == 0),
                "expected one response and paired parent marker columns for hybrids");
        width = x.markers / (hybrid ? 2 : 1);
        markers = factor(in, "marker", width, false);
        require(std::set<string>(markers.begin(), markers.end()).size() == markers.size(),
                "duplicate marker id");
        auto key = factor(in, hybrid ? "mother" : "genotype", n);
        auto dad = hybrid ? factor(in, "father", n) : Strings{};
        auto block = hybrid ? Strings{} : factor(in, "block", n, false);
        if (hybrid)
            disjoint(key, dad);
        auto formula = m::parse_formula(params.get_string("fixed"));
        Batch batch;
        if (!hybrid) {
            auto random = m::parse_formula(params.get_string("random"));
            require(random.response.empty() && random.terms.size() == 1
                        && random.terms[0].size() == 1,
                    "stage two requires ~ vm(genotype, K)");
            auto& term = random.terms[0][0];
            require(term.name == "genotype" && term.function == "vm"
                        && term.arg("source", "K") == "K" && !term.args.count("singG"),
                    "stage two requires ~ vm(genotype, K) from X");
            auto t = field(in, 1, "trial", n);
            decode(*t, fields["trial"], batch["trial"], true, false);
        }
        for (auto& term : formula.terms)
            for (auto& atom : term) {
                if (atom.function == "mbf")
                    atom.error("use numeric columns in the genomic fixed design");
                if (fields.count(atom.name))
                    continue;
                auto v = field(in, 1, atom.name, n, false);
                if (!v)
                    v = field(in, 2, atom.name, n);
                decode(*v, fields[atom.name], batch[atom.name], true, false);
            }
        prepare_fixed(formula, batch, in);
        in.finish();
        Vector y(n), kept, weights, design_rows;
        Codes dropped;
        Strings trials, blocks;
        average.resize(blue_names.size());
        for (size_t i = 0; i < n; ++i) {
            y[i] = value(*raw.Y, i);
            double w = raw.sample_weight ? raw.sample_weight[i] : 1.;
            require(!std::isinf(y[i]) && w > 0 && std::isfinite(w), "invalid response or weight");
            if (std::isnan(y[i])) {
                dropped.push_back(i);
                continue;
            }
            kept.push_back(y[i]);
            weights.push_back(w);
            if (!block.empty())
                blocks.push_back(block[i]);
            auto row = row_at(batch, fields, i);
            if (!hybrid)
                trials.push_back(fields.at("trial").levels[batch.at("trial").codes[i]]);
            auto z = design(row);
            design_rows.insert(design_rows.end(), z.begin(), z.end());
            for (size_t j = 0; j < z.size(); ++j)
                average[j] += z[j];
        }
        require(!kept.empty(), "no observed responses");
        for (auto& v : average)
            v /= static_cast<double>(kept.size());
        auto id = a.train(key, x, y, 0, width, hybrid);
        auto variance = params.get_doubles("variance");
        require(variance.empty() || variance.size() == (hybrid ? 4u : 1u),
                "wrong number of fixed variances");
        m::Options opt;
        opt.reml = params.get_bool("reml");
        opt.max_iterations = static_cast<size_t>(params.get_int("max_iter"));
        auto status = hybrid ? crosses(id,
                                       b.train(dad, x, y, width, width, true),
                                       kept,
                                       weights,
                                       design_rows,
                                       opt,
                                       variance)
                             : stages(id,
                                      trials,
                                      blocks,
                                      kept,
                                      weights,
                                      design_rows,
                                      opt,
                                      variance,
                                      params.get_doubles("stage_variance"));
        if (status != N4M_OK) {
            ctx->set_errorf(
                "%s failed, check marker variation, variance identifiability, replication and bounds (reason %d, iteration %zu)",
                hybrid ? "hybrid fit" : "stage two",
                static_cast<int>(model.report.reason),
                model.report.iterations);
            return status;
        }
        model.report.dropped = std::move(dropped);
        diagnostics();
        return N4M_OK;
    }

private:
    Vector predictions(const FitInputs& raw, Result* result) const {
        Inputs in(raw);
        auto x = calls(*raw.X);
        size_t n = x.samples;
        require(raw.X->cols == n_features_in(), "wrong marker width");
        auto names = factor(in, "marker", width, !markers.empty());
        Vector ordered;
        if (names != markers) {
            Map order;
            for (size_t j = 0; j < names.size(); ++j)
                order.emplace(names[j], j);
            require(order.size() == width && markers.size() == width,
                    "duplicate or unexpected marker ids");
            ordered.reserve(product(n, x.markers));
            for (size_t i = 0; i < n; ++i)
                for (size_t start = 0; start < x.markers; start += width)
                    for (auto& id : markers) {
                        require(order.count(id), "missing marker ", id);
                        ordered.push_back(m::at(x.doses, i, start + order.at(id)));
                    }
            x.doses = matrix(ordered, x.markers);
        }
        auto key = factor(in, hybrid ? "mother" : "genotype", n, false);
        if (!key.empty()) {
            auto first = a.identify(key, x, 0);
            Codes unseen(n);
            if (hybrid) {
                auto dad = factor(in, "father", n);
                disjoint(key, dad);
                disjoint(key, b.keys);
                disjoint(a.keys, dad);
                auto second = b.identify(dad, x, width);
                std::set<std::pair<size_t, size_t>> pairs;
                for (size_t j = 0; j < left.size(); ++j)
                    pairs.emplace(left[j], right[j]);
                for (size_t i = 0; i < n; ++i)
                    unseen[i] = !pairs.count({first[i], second[i]});
            } else {
                for (size_t i = 0; i < n; ++i)
                    unseen[i] = first[i] >= a.keys.size();
            }
            if (result)
                ids(*result, "unseen", unseen);
        }
        Vector fixed_rows;
        Batch batch;
        for (auto& name : fixed_keys) {
            auto f = fields.at(name);
            auto v = field(in, f.factor() ? 1 : 2, name, n, false);
            if (v)
                decode(*v, f, batch[name], false, false);
        }
        require(batch.empty() || batch.size() == fixed_keys.size(),
                "supply every fixed predictor or none");
        for (size_t i = 0; i < n; ++i) {
            auto z = batch.empty() ? average : design(row_at(batch, fields, i));
            fixed_rows.insert(fixed_rows.end(), z.begin(), z.end());
        }
        in.finish();
        Vector A, B, da, db, cross, prior;
        a.cross(x, 0, hybrid, A, da);
        if (hybrid)
            b.cross(x, width, true, B, db);
        const size_t r = left.size(), terms = hybrid ? 3 : 1;
        cross.resize(product(product(n, r), terms));
        for (size_t i = 0; i < n; ++i) {
            if (hybrid) {
                prior.insert(prior.end(), {da[i], db[i], da[i] * db[i]});
                for (size_t j = 0; j < r; ++j) {
                    double u = A[i * a.keys.size() + left[j]], v = B[i * b.keys.size() + right[j]];
                    cross[3 * i * r + j] = u;
                    cross[(3 * i + 1) * r + j] = v;
                    cross[(3 * i + 2) * r + j] = u * v;
                }
            } else {
                prior.push_back(da[i]);
                for (size_t j = 0; j < whitening.size(); ++j) {
                    size_t first = offsets[j], len = offsets[j + 1] - first;
                    for (size_t l = 0; l < len; ++l)
                        for (size_t h = 0; h < len; ++h)
                            cross[i * r + first + l] +=
                                whitening[j][l * len + h] * A[i * a.keys.size() + left[first + h]];
                }
            }
        }
        std::vector<m::Prediction> pred;
        require(m::predict_derived(model, n, fixed_rows, cross, prior, pred) == N4M_OK,
                "non-estimable prediction or invalid covariance");
        Vector y, pev, contributions;
        for (auto& row : pred) {
            y.push_back(row.mean);
            pev.push_back(row.pev);
            contributions.insert(contributions.end(), row.terms.begin(), row.terms.end());
        }
        if (result) {
            col(*result, "mean", y);
            col(*result, "pev", pev);
            result->set_double_matrix(
                "effects", contributions, raw.X->rows, static_cast<int64_t>(terms));
            std::fill(fixed_rows.begin(), fixed_rows.end(), 0);
            require(m::predict_derived(model, n, fixed_rows, cross, prior, pred) == N4M_OK,
                    "genetic prediction failed");
            Vector reliability, genetic;
            for (size_t i = 0; i < n; ++i) {
                double v = 0;
                for (size_t h = 0; h < terms; ++h)
                    v += prior[i * terms + h] * model.variance[h];
                genetic.push_back(pred[i].pev);
                reliability.push_back(v > 0 ? 1 - pred[i].pev / v : missing);
            }
            col(*result, "genetic_pev", genetic);
            col(*result, "reliability", reliability);
        }
        return y;
    }
    template<class IO, class State>
    static void transfer(IO& io, State& s) {
        io(s.width,
           s.markers,
           s.a.keys,
           s.a.reference,
           s.b.keys,
           s.b.reference,
           s.left,
           s.right,
           s.offsets,
           s.whitening,
           s.average,
           s.means,
           s.covariance,
           s.stage_variances,
           s.trial_names,
           s.mean_names,
           s.intercept,
           s.blue_names);
        transfer_design(io, s);
        transfer_fit(io, s.model);
    }
    void validate() {
        a.initialize(width, hybrid);
        if (hybrid) {
            b.initialize(width, true);
            disjoint(a.keys, b.keys);
        }
        size_t n = left.size(), p = blue_names.size(), r = model.reduced.design.rank;
        auto& d = model.reduced;
        auto& qr = d.design;
        require(n && p && p <= 16384 && r <= p && d.d.size() == n && d.origin.size() == p + 1
                    && d.scale.size() == p + 1 && d.intercept <= p && qr.order.size() == p
                    && qr.scales.size() == p && qr.rows.size() == product(r, p)
                    && model.coefficients.size() == r && model.upper.size() == product(r, r)
                    && model.precision.size() == product(n, n)
                    && model.projection.size() >= product(n, r) && model.dual.size() == n
                    && model.variance.size() == (hybrid ? 4u : 2u) && average.size() == p
                    && model.blue.size() == p
                    && (model.report.route == m::Route::general
                        || (!hybrid && model.diagonal.size() >= n))
                    && (markers.empty() || markers.size() == width),
                "invalid fitted dimensions");
        for (auto j : qr.order)
            require(j < p, "invalid pivot");
        for (auto j : left)
            require(j < a.keys.size(), "invalid incidence");
        for (auto& [key, v] : fields)
            require(v.width && v.width <= 16384 && (v.factor() || v.means.size() == v.width),
                    "field width");
        for (auto& term : fixed)
            for (auto& basis : term.bases)
                require(fields.count(basis.name) && basis.width <= p && basis.first <= 1,
                        "fixed basis dimensions");
        if (hybrid) {
            require(right.size() == n, "missing paternal rows");
            for (auto j : right)
                require(j < b.keys.size(), "invalid paternal index");
        } else {
            require(offsets.size() == whitening.size() + 1 && offsets.front() == 0
                        && offsets.back() == n && means.size() == n
                        && covariance.size() == product(n, n),
                    "stage dimensions");
            for (size_t j = 0; j < whitening.size(); ++j) {
                require(offsets[j + 1] > offsets[j] && offsets[j + 1] <= n, "stage offsets");
                auto len = offsets[j + 1] - offsets[j];
                require(whitening[j].size() == product(len, len), "whitening dimensions");
            }
        }
    }

public:
    n4m_status_t
    predict(n4m_context_t*, const n4m_matrix_view_t& X, n4m_matrix_view_t& out) const override {
        FitInputs in{};
        in.X = &X;
        auto pred = predictions(in, nullptr);
        for (int64_t i = 0; i < X.rows; ++i)
            static_cast<double*>(out.data)[i * out.row_stride] = pred[static_cast<size_t>(i)];
        return N4M_OK;
    }
    n4m_status_t
    query(n4m_context_t*, const string& op, const FitInputs& raw, Result** out) const override {
        if (op != "predict")
            return N4M_ERR_UNSUPPORTED;
        auto result = std::make_unique<Result>();
        predictions(raw, result.get());
        *out = result.release();
        return N4M_OK;
    }
    n4m_status_t check_params(n4m_context_t* ctx, const Params& p) const override {
        return model.reml == p.get_bool("reml") ? N4M_OK : contradicts(ctx, "reml");
    }
    uint32_t tag() const {
        return hybrid ? 0x31425948u : 0x31475453u;
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        Writer io;
        transfer(io, *this);
        out.push_back({tag(), std::move(io.w.bytes)});
        return N4M_OK;
    }
    n4m_status_t load_state(n4m_context_t* ctx,
                            const Params& p,
                            const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks.front().tag != tag())
            return N4M_ERR_CORRUPT_BUFFER;
        auto& bytes = blocks.front().bytes;
        Reader io{{bytes.data(), bytes.size()}};
        try {
            transfer(io, *this);
            require(!io.r.remaining() && model.reml == p.get_bool("reml"),
                    "incompatible breeding state");
            validate();
            diagnostics();
        } catch (const std::exception& e) {
            set_error(ctx, e.what());
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }
};
IDs encode(const Strings& names) {
    Strings sorted = names;
    std::sort(sorted.begin(), sorted.end());
    std::unordered_map<string, int64_t> index;
    for (auto& id : sorted)
        index.emplace(id, static_cast<int64_t>(index.size()));
    IDs ids;
    for (auto& id : names)
        ids.push_back(index.at(id));
    return ids;
}
}  // namespace

std::unique_ptr<Adapter> make_hybrid_gblup(const MethodSpec&) {
    return std::make_unique<Breeding>(true);
}
std::unique_ptr<Adapter> make_two_stage(const MethodSpec&) {
    return std::make_unique<Breeding>(false);
}

n4m_status_t
run_candidate_rank(n4m_context_t*, const Params& p, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    auto x = calls(*raw.X);
    require(x.markers == 1, "one score column required");
    auto key = factor(in, "id", x.samples);
    auto group = factor(in, "group", x.samples, false);
    in.finish();
    Vector scores;
    for (size_t i = 0; i < x.samples; ++i)
        scores.push_back(value(*raw.X, i));
    g::Ranking ranks;
    require(g::candidate_rank(
                encode(key), scores, ranks, encode(group), static_cast<size_t>(p.get_int("cutoff")))
                == N4M_OK,
            "expected unique candidate ids and finite scores");
    auto result = std::make_unique<Result>();
    ids(*result, "rank", ranks.rank);
    ids(*result, "order", ranks.order);
    Strings selected;
    for (auto i : ranks.order)
        selected.push_back(key[i]);
    result->set_string_vector("selected", selected);
    *out = result.release();
    return N4M_OK;
}
n4m_status_t run_inbred_parents(n4m_context_t*, const Params&, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    auto x = calls(*raw.X);
    auto mom = factor(in, "mother", x.samples), dad = factor(in, "father", x.samples);
    in.finish();
    disjoint(mom, dad);
    Map index;
    Strings names;
    auto id = [&](const string& key) {
        if (!index.count(key)) {
            index.emplace(key, index.size());
            names.push_back(key);
        }
        return static_cast<int64_t>(index.at(key));
    };
    std::vector<g::Cross> pairs;
    for (size_t i = 0; i < x.samples; ++i)
        pairs.push_back({id(mom[i]), id(dad[i])});
    g::Parents parents;
    require(g::parents(x, pairs, parents) == N4M_OK, "expected exact F1 calls 0, 1, 2 or missing");
    auto result = std::make_unique<Result>();
    Strings keys;
    for (auto j : parents.ids)
        keys.push_back(names[static_cast<size_t>(j)]);
    result->set_string_vector("parents", keys);
    auto emit = [&](const char* key, const auto& values) {
        Vector v;
        for (size_t i = 0; i < keys.size(); ++i)
            for (size_t j = 0; j < x.markers; ++j)
                v.push_back(static_cast<double>(values[j * keys.size() + i]));
        result->set_double_matrix(key, v, static_cast<int64_t>(keys.size()), raw.X->cols);
    };
    emit("dose", parents.dose);
    emit("ambiguous", parents.ambiguous);
    emit("inconsistent", parents.inconsistent);
    *out = result.release();
    return N4M_OK;
}
n4m_status_t
run_panel_stability(n4m_context_t*, const Params& p, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    auto x = calls(*raw.X);
    auto chr = encode(factor(in, "chromosome", x.markers));
    auto maf = encode(factor(in, "maf_bin", x.markers, false));
    in.finish();
    auto panels = [&](const n4m_matrix_view_t& v, size_t start) {
        g::Panels result(x.samples);
        for (size_t i = 0; i < x.samples; ++i)
            for (size_t j = 0; j < x.markers; ++j) {
                auto z = value(v, start + i, j);
                require(z == 0 || z == 1, "panels require binary membership");
                if (z == 1)
                    result[i].push_back(j);
            }
        return result;
    };
    g::Reference ref;
    ref.seed = static_cast<uint64_t>(p.get_int("seed"));
    ref.draws = static_cast<size_t>(p.get_int("n_draws"));
    ref.exhaustive = p.get_bool("exhaustive");
    std::vector<g::Panels> draws;
    if (raw.X_target) {
        auto n = static_cast<size_t>(raw.X_target->rows);
        require(n && n % x.samples == 0, "stack complete null panel sets");
        for (size_t i = 0; i < n; i += x.samples)
            draws.push_back(panels(*raw.X_target, i));
        ref.recorded = &draws;
    }
    g::Stability stability;
    require(
        g::panel_stability(panels(*raw.X, 0), chr, Codes(maf.begin(), maf.end()), stability, ref)
            == N4M_OK,
        "expected nonempty unions and matching strata in every recorded draw, exhaustive requires recorded draws");
    auto result = std::make_unique<Result>();
    col(*result, "jaccard", stability.jaccard);
    col(*result, "inclusion", stability.inclusion);
    col(*result, "null_means", stability.null_means);
    result->set_scalar("mean", stability.mean);
    result->set_scalar("excess", stability.excess);
    result->set_scalar("upper_tail", stability.upper_tail);
    *out = result.release();
    return N4M_OK;
}
}  // namespace n4m::estimator
