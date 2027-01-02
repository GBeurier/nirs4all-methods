// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <array>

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
Codes sequence(size_t n) {
    Codes v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}
void disjoint(const Strings& mother, const Strings& father) {
    std::set<string> pool(mother.begin(), mother.end());
    for (auto& id : father)
        require(!pool.count(id), "a parent is used as mother and father, set pools=\"shared\"");
}
// Names and first marker column of one parent. X holds one or two sides.
struct Side {
    const Strings* names;
    size_t offset;
};
using Sides = std::vector<Side>;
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
                require(
                    v == 0 || v == 2 || std::isnan(v),
                    "inbred diploid parents require 0, 2 or missing, otherwise set parents=\"any\"");
        g::Filters filters;
        filters.segregating = !inbred;
        g::QC qc;
        require(g::qc(view(width), sequence(keys.size()), filters, qc) == N4M_OK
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
    // Codes of the rows of each side in turn.
    Codes identify(const Sides& sides, const g::Calls& x) const {
        Map index;
        for (size_t i = 0; i < keys.size(); ++i)
            index.emplace(keys[i], i);
        Codes result;
        for (size_t s = 0; s < sides.size(); ++s) {
            auto& names = *sides[s].names;
            for (size_t i = 0; i < names.size(); ++i) {
                auto [it, added] = index.emplace(names[i], keys.size() + s * x.samples + i);
                const size_t k = it->second;
                result.push_back(k);
                if (added)
                    continue;
                const size_t row = k < keys.size() ? 0 : k - keys.size();
                for (size_t j = 0; j < coding.width; ++j) {
                    double old =
                        k < keys.size()
                            ? reference[k * coding.width + j]
                            : m::at(x.doses, row % x.samples, sides[row / x.samples].offset + j);
                    double value = m::at(x.doses, i, sides[s].offset + j);
                    require(value == old || (std::isnan(value) && std::isnan(old)),
                            "conflicting calls for ",
                            names[i]);
                }
            }
        }
        return result;
    }
    Vector kernel() const {
        Vector K;
        require(g::relationship(view(coding.width), coding, K) == N4M_OK, "relationship failed");
        return K;
    }
    Codes train(const Sides& sides, const g::Calls& x, const Vector& y, size_t width, bool inbred) {
        Map index;
        Codes ids;
        for (auto& side : sides)
            for (size_t i = 0; i < y.size(); ++i) {
                if (std::isnan(y[i]))
                    continue;
                auto& name = (*side.names)[i];
                auto [it, added] = index.emplace(name, index.size());
                if (added)
                    keys.push_back(name);
                ids.push_back(it->second);
                for (size_t j = 0; j < width; ++j) {
                    double v = m::at(x.doses, i, j + side.offset);
                    if (added)
                        reference.push_back(v);
                    else {
                        double old = reference[it->second * width + j];
                        require(v == old || (std::isnan(v) && std::isnan(old)),
                                "conflicting calls for ",
                                name);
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
                        "invalid query dose, heterozygous parents need parents=\"any\"");
            }
        require(g::cross_rows(view(coding.width), coding, x, rows, diag) == N4M_OK,
                "invalid query markers");
    }
    // Relationship between two marker blocks of the same row.
    double between(const g::Calls& x, size_t row, size_t first, size_t second) const {
        double sum = 0;
        for (size_t k = 0; k < coding.markers.size(); ++k)
            sum += coding.code(m::at(x.doses, row, first + coding.markers[k]), k)
                   * coding.code(m::at(x.doses, row, second + coding.markers[k]), k);
        return sum / coding.denominator;
    }
};

class Breeding final : public Adapter, public FixedDesign {
    bool hybrid;
    size_t width = 0;
    g::Crossing crossing;
    bool inbred = true;
    // A shared pool keeps every parent in the first panel.
    Panel a, b;
    Strings markers;
    Codes left, right, offsets;
    std::vector<Vector> whitening;
    Vector average, means, covariance, stage_variances;
    Strings trial_names, mean_names;
    m::Result model;
    Result report;
    const Panel& fathers() const {
        return crossing.shared ? a : b;
    }
    size_t terms() const {
        return hybrid ? crossing.terms() : 1;
    }
    Strings component_names() const {
        Strings names{"mother", "father", "mother:father"};
        if (crossing.shared) {
            names = {"general", "specific"};
            if (crossing.general_reciprocal)
                names.push_back("general_reciprocal");
            if (crossing.specific_reciprocal)
                names.push_back("specific_reciprocal");
        }
        names.push_back("units!R");
        return names;
    }
    void configure(const Params& p) {
        if (!hybrid)
            return;
        auto reciprocal = p.get_int("reciprocal");
        crossing = {p.get_int("pools") == 1, reciprocal > 0, reciprocal == 2};
        inbred = p.get_int("parents") == 0;
        require(crossing.shared || !reciprocal, "reciprocal effects need pools=\"shared\"");
    }
    void diagnostics() {
        col(report, "blue", model.blue);
        col(report, "blup", model.blup);
        col(report, "variance", model.variance);
        col(report, "score", model.score);
        ids(report, "dropped", model.report.dropped);
        ids(report, "aliases", model.report.aliases);
        ids(report, "active", model.report.active);
        report.set_string_vector("fixed_names", blue_names);
        report.set_string_vector(
            "variance_names", hybrid ? component_names() : Strings{"vm(genotype, K)", "units!R"});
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
                paternal.push_back(fathers().keys.at(j));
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
    // `parents` holds the mothers of the plots, then their fathers.
    n4m_status_t crosses(const Codes& parents,
                         const Vector& plants,
                         const Vector& y,
                         const Vector& weights,
                         const Vector& design_rows,
                         const m::Options& opt,
                         const Vector& variance) {
        const size_t n = y.size();
        auto& sires = fathers();
        auto A = a.kernel(), B = crossing.shared ? Vector{} : b.kernel();
        g::Pool u{IDs(a.keys.size()), matrix(A, a.keys.size())}, v = u;
        std::iota(u.ids.begin(), u.ids.end(), 0);
        v.ids = u.ids;
        if (!crossing.shared) {
            v = {IDs(b.keys.size()), matrix(B, b.keys.size())};
            std::iota(v.ids.begin(), v.ids.end(), static_cast<int64_t>(a.keys.size()));
        }
        // Records of one cross share their value, unless they hold different
        // plants of a segregating cross.
        Vector hm, hf;
        if (!plants.empty())
            require(g::heterozygosity(a.view(width), a.coding, hm) == N4M_OK
                        && g::heterozygosity(sires.view(width), sires.coding, hf) == N4M_OK,
                    "plants needs observed marker calls for every parent");
        std::map<std::array<size_t, 3>, size_t> index;
        std::vector<g::Cross> pairs, rows;
        Codes id;
        Vector counts, extra;
        for (size_t i = 0; i < n; ++i) {
            const size_t mom = parents[i], dad = parents[n + i];
            const bool segregates = !plants.empty() && (hm[mom] > 0 || hf[dad] > 0);
            auto [it, added] = index.emplace(
                std::array<size_t, 3>{mom, dad, segregates ? i + 1 : 0}, index.size());
            if (added) {
                pairs.push_back({u.ids[mom], v.ids[dad]});
                rows.push_back({static_cast<int64_t>(mom), static_cast<int64_t>(dad)});
                left.push_back(mom);
                right.push_back(dad);
                counts.push_back(plants.empty() ? 1. : plants[i]);
            }
            id.push_back(it->second);
        }
        if (!plants.empty())
            require(g::segregation(a.view(width),
                                   a.coding,
                                   sires.view(width),
                                   sires.coding,
                                   rows,
                                   counts,
                                   crossing,
                                   extra)
                        == N4M_OK,
                    "invalid number of plants");
        size_t p = blue_names.size();
        m::Data data{
            n, p, pairs.size(), matrix(design_rows, p), y.data(), id.data(), weights.data(), {}};
        g::Combining fit;
        auto status = g::crosses(u, v, pairs, data, opt, fit, variance, crossing, extra);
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
        configure(params);
        if (hybrid && !crossing.shared)
            disjoint(key, dad);
        auto counts = hybrid && !inbred ? field(in, 2, "plants", n, false) : nullptr;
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
                // The number of plants can also be a fixed covariate.
                auto v =
                    counts && atom.name == "plants" ? counts : field(in, 1, atom.name, n, false);
                if (!v)
                    v = field(in, 2, atom.name, n);
                decode(*v, fields[atom.name], batch[atom.name], true, false);
            }
        prepare_fixed(formula, batch, in);
        in.finish();
        Vector y(n), kept, weights, design_rows, plants;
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
            if (counts) {
                plants.push_back(value(*counts->matrix, i));
                require(counts->matrix->cols == 1 && plants.back() >= 1
                            && std::isfinite(plants.back()),
                        "plants needs one finite count of at least 1 per record");
            }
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
        Sides sides{{&key, 0}};
        if (crossing.shared)
            sides.push_back({&dad, width});
        auto id = a.train(sides, x, y, width, hybrid && inbred);
        if (hybrid && !crossing.shared) {
            auto second = b.train({{&dad, width}}, x, y, width, inbred);
            id.insert(id.end(), second.begin(), second.end());
        }
        auto variance = params.get_doubles("variance");
        require(variance.empty() || variance.size() == terms() + hybrid,
                "wrong number of fixed variances");
        m::Options opt;
        opt.reml = params.get_bool("reml");
        opt.max_iterations = static_cast<size_t>(params.get_int("max_iter"));
        auto status = hybrid ? crosses(id, plants, kept, weights, design_rows, opt, variance)
                             : stages(id,
                                      trials,
                                      blocks,
                                      kept,
                                      weights,
                                      design_rows,
                                      opt,
                                      variance,
                                      params.get_doubles("stage_variance"));
        if (hybrid && status != N4M_OK) {
            const auto names = component_names();
            const auto& diagnosis = model.report;
            string mixed_up;
            for (auto h : diagnosis.confounded)
                mixed_up += (mixed_up.empty() ? "" : ", ") + names.at(h);
            require(mixed_up.empty(), "these crosses do not separate the variances of ", mixed_up);
            require(diagnosis.reason != m::Reason::no_variation || diagnosis.component >= terms(),
                    "these crosses do not identify the variance of ",
                    names.at(std::min(diagnosis.component, terms())),
                    ", its effect is the same for all of them");
        }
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
            auto dad = hybrid ? factor(in, "father", n) : Strings{};
            Sides sides{{&key, 0}};
            if (crossing.shared)
                sides.push_back({&dad, width});
            auto first = a.identify(sides, x);
            Codes unseen(n);
            if (hybrid) {
                if (!crossing.shared) {
                    disjoint(key, dad);
                    disjoint(key, b.keys);
                    disjoint(a.keys, dad);
                    auto second = b.identify({{&dad, width}}, x);
                    first.insert(first.end(), second.begin(), second.end());
                }
                // A cross and its reciprocal are one cross without reciprocal effects.
                auto pair = [&](size_t i, size_t j) {
                    if (crossing.shared && !crossing.general_reciprocal && j < i)
                        std::swap(i, j);
                    return std::make_pair(i, j);
                };
                std::set<std::pair<size_t, size_t>> pairs;
                for (size_t j = 0; j < left.size(); ++j)
                    pairs.insert(pair(left[j], right[j]));
                for (size_t i = 0; i < n; ++i)
                    unseen[i] = !pairs.count(pair(first[i], first[n + i]));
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
        a.cross(x, 0, hybrid && inbred, A, da);
        const auto& sires = fathers();
        if (hybrid)
            sires.cross(x, width, inbred, B, db);
        const size_t r = left.size(), count = terms();
        cross.resize(product(product(n, r), count));
        for (size_t i = 0; i < n; ++i) {
            if (hybrid) {
                const double same = crossing.shared ? a.between(x, i, 0, width) : 0;
                crossing.variances(da[i], same, db[i], [&](size_t, double v) {
                    prior.push_back(v);
                });
                const double *u = A.data() + i * a.keys.size(),
                             *v = B.data() + i * sires.keys.size();
                for (size_t j = 0; j < r; ++j)
                    crossing.covariances(u[left[j]],
                                         crossing.shared ? u[right[j]] : 0,
                                         crossing.shared ? v[left[j]] : 0,
                                         v[right[j]],
                                         [&](size_t h, double k) {
                                             cross[(count * i + h) * r + j] =
                                                 prior[count * i + h] > 0 ? k : 0;
                                         });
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
                "effects", contributions, raw.X->rows, static_cast<int64_t>(count));
            std::fill(fixed_rows.begin(), fixed_rows.end(), 0);
            require(m::predict_derived(model, n, fixed_rows, cross, prior, pred) == N4M_OK,
                    "genetic prediction failed");
            Vector reliability, genetic;
            for (size_t i = 0; i < n; ++i) {
                double v = 0;
                for (size_t h = 0; h < count; ++h)
                    v += prior[i * count + h] * model.variance[h];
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
        a.initialize(width, hybrid && inbred);
        if (hybrid && !crossing.shared) {
            b.initialize(width, inbred);
            disjoint(a.keys, b.keys);
        } else
            require(b.keys.empty() && b.reference.empty(), "unexpected second pool");
        size_t n = left.size(), p = blue_names.size(), r = model.reduced.design.rank;
        auto& d = model.reduced;
        auto& qr = d.design;
        require(n && p && p <= 16384 && r <= p && d.d.size() == n && d.origin.size() == p + 1
                    && d.scale.size() == p + 1 && d.intercept <= p && qr.order.size() == p
                    && qr.scales.size() == p && qr.rows.size() == product(r, p)
                    && model.coefficients.size() == r && model.upper.size() == product(r, r)
                    && model.precision.size() == product(n, n)
                    && model.projection.size() >= product(n, r) && model.dual.size() == n
                    && model.variance.size() == terms() + 1 && average.size() == p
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
                require(j < fathers().keys.size(), "invalid paternal index");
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
            configure(p);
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
