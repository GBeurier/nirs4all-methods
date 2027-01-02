// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/genomic/parentage.hpp"
#include "core/genomic/pedigree.hpp"
#include "labelled.hpp"

namespace n4m::estimator {
namespace {
using namespace labelled;
namespace g = core::genomic;

// Symmetric finite matrix in the order of its row labels.
Vector relationship(Inputs& in, const string& name, Strings& keys) {
    const auto* v = in.take(N4M_NAMED_KERNEL, name);
    require(v, "missing kernel ", name);
    keys = labels(v->row_ids, v->n_row_ids);
    const auto columns = v->n_column_ids ? labels(v->column_ids, v->n_column_ids) : keys;
    const size_t n = keys.size();
    require(n && v->matrix->rows == v->matrix->cols && columns.size() == n,
            "kernel needs square labelled rows and columns");
    Map index;
    for (size_t j = 0; j < n; ++j)
        index.emplace(columns[j], j);
    Codes order;
    for (auto& key : keys) {
        require(index.count(key), "missing kernel column ", key, " in ", name);
        order.push_back(index.at(key));
    }
    Vector K(product(n, n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            K[i * n + j] = value(*v->matrix, i, order[j]);
    size_t pivot = 0;
    double minimum = 0;
    try {
        m::validate_kernel({K.data(), static_cast<int64_t>(n), 1}, n, false, pivot, minimum);
    } catch (n4m_status_t) {
        throw std::invalid_argument("asymmetric or nonfinite kernel " + name);
    }
    return K;
}
// One row per entry: row, column and value.
void report_inverse(Result& result, const g::Triplets& inverse) {
    Vector entries;
    entries.reserve(3 * inverse.values.size());
    for (size_t e = 0; e < inverse.values.size(); ++e)
        entries.insert(entries.end(),
                       {static_cast<double>(inverse.rows[e]),
                        static_cast<double>(inverse.columns[e]),
                        inverse.values[e]});
    result.set_double_matrix("inverse", entries, static_cast<int64_t>(inverse.values.size()), 3);
}
}  // namespace

n4m_status_t run_pedigree(n4m_context_t*, const Params& p, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    auto keys = factor(in, "id", SIZE_MAX);
    const size_t rows = keys.size();
    const auto mother = factor(in, "mother", rows), father = factor(in, "father", rows);
    const auto* selfed = field(in, N4M_NAMED_COVARIATE, "selfed", rows, false);
    in.finish();

    const std::unordered_set<string> absent{"0", "*", "NA"};
    g::Founding base;
    base.inbreeding = p.get_double("inbreeding");
    base.selfing = p.get_double("selfing");
    base.groups = static_cast<size_t>(p.get_int("groups"));
    base.grandsire = p.get_bool("maternal_grandsire");
    require(base.groups < rows, "groups must leave at least one individual");
    require(!base.grandsire || (!base.groups && base.selfing == 0),
            "maternal_grandsire does not combine with groups or selfing");
    Map index;
    for (size_t i = 0; i < rows; ++i) {
        require(!absent.count(keys[i]), "0, * and NA mean an unknown parent, row ", i + 1);
        require(index.emplace(keys[i], i).second, "duplicate id ", keys[i]);
    }
    // A parent without its own row is a founder, added after the given rows.
    auto parent = [&](const string& key) {
        if (absent.count(key))
            return g::unknown;
        const auto [it, added] = index.emplace(key, keys.size());
        if (added) {
            require(!base.groups, "with groups every parent needs a row, missing ", key);
            keys.push_back(key);
        }
        return it->second;
    };
    std::vector<g::Individual> individuals;
    for (size_t i = 0; i < rows; ++i) {
        const double generations = selfed ? value(*selfed->matrix, i) : 0;
        require(generations >= 0, "selfed must be zero, positive or infinite for ", keys[i]);
        const size_t first = parent(mother[i]);
        individuals.push_back({first, parent(father[i]), generations});
    }
    individuals.resize(keys.size());
    g::Lineage tree;
    size_t row = 0;
    if (g::lineage(individuals, base, tree, row) != N4M_OK)
        throw std::invalid_argument(
            row < keys.size()
                ? "invalid pedigree at " + keys[row]
                      + ", expected no cycle, groups without parents and, with groups, no unknown parent"
                : "invalid pedigree options");
    const bool table = p.get_bool("relationship");
    require(table || p.get_bool("inverse"), "set relationship, inverse or both");
    g::Kinship kin;
    require((table ? g::kinship(tree, base, kin) : g::inbreeding(tree, base, kin)) == N4M_OK,
            "pedigree relationship failed");
    auto result = std::make_unique<Result>();
    const auto split = keys.begin() + static_cast<std::ptrdiff_t>(base.groups);
    const Strings names(split, keys.end());
    result->set_string_vector("ids", names);
    if (table)
        square(*result, "relationship", kin.relationship, names.size());
    col(*result, "inbreeding", kin.inbreeding);
    col(*result, "mendelian", kin.mendelian);
    if (base.groups) {
        result->set_string_vector("groups", Strings(keys.begin(), split));
        result->set_double_matrix("contributions",
                                  tree.contributions,
                                  static_cast<int64_t>(names.size()),
                                  static_cast<int64_t>(base.groups));
    }
    if (p.get_bool("inverse")) {
        for (size_t i = 0; i < names.size(); ++i)
            require(kin.mendelian[i] >= 1e-300,
                    "no inverse, ",
                    names[i],
                    " is genetically identical to its parents");
        g::Triplets inverse;
        require(g::inverse_kinship(tree, kin.mendelian, inverse) == N4M_OK,
                "pedigree inverse failed");
        report_inverse(*result, inverse);
    }
    *out = result.release();
    return N4M_OK;
}

n4m_status_t
run_parent_probabilities(n4m_context_t*, const Params& p, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    const auto x = calls(*raw.X);
    const auto mother = factor(in, "mother", x.samples), father = factor(in, "father", x.samples);
    in.finish();
    Map index;
    Strings names;
    auto id = [&](const string& key) {
        const auto [it, added] = index.emplace(key, names.size());
        if (added)
            names.push_back(key);
        return it->second;
    };
    std::vector<g::Offspring> offspring;
    for (size_t i = 0; i < x.samples; ++i) {
        const size_t first = id(mother[i]);
        offspring.push_back({first, id(father[i])});
    }
    g::Transmission options;
    options.error = p.get_double("error");
    options.inbreeding = p.get_double("inbreeding");
    options.approximate = p.get_bool("approximate");
    require(options.error > 0 || !options.approximate,
            "approximate needs an error above 0, it cannot prove that calls are impossible");
    g::Parentage parents;
    const auto status = g::parentage(x, offspring, names.size(), options, parents);
    require(status != N4M_ERR_UNSUPPORTED,
            "the exact calculation needs a joint table of ",
            parents.clique,
            " or more parents, the limit is ",
            g::largest_clique,
            ", set approximate");
    require(status == N4M_OK, "expected calls 0, 1, 2 or missing");
    auto result = std::make_unique<Result>();
    result->set_string_vector("parents", names);
    const auto rows = static_cast<int64_t>(names.size());
    Vector dose(parents.inconsistent.size());
    for (size_t i = 0; i < dose.size(); ++i)
        dose[i] = parents.probability[1][i] + 2 * parents.probability[2][i];
    result->set_double_matrix("dose", dose, rows, raw.X->cols);
    for (size_t k = 0; k < 3; ++k)
        result->set_double_matrix(
            "probability_" + std::to_string(k), parents.probability[k], rows, raw.X->cols);
    result->set_double_matrix("inconsistent",
                              Vector(parents.inconsistent.begin(), parents.inconsistent.end()),
                              rows,
                              raw.X->cols);
    result->set_double_matrix("call_error", parents.call_error, raw.X->rows, raw.X->cols);
    col(*result, "frequency", parents.frequency);
    if (options.approximate)
        ids(*result, "converged", Codes(parents.converged.begin(), parents.converged.end()));
    else
        col(*result, "log_likelihood", parents.log_likelihood);
    *out = result.release();
    return N4M_OK;
}

n4m_status_t run_single_step(n4m_context_t*, const Params& p, const FitInputs& raw, Result** out) {
    Inputs in(raw);
    Strings names, markers;
    Vector A;
    g::Triplets inverse;
    const auto* sparse = in.take(N4M_NAMED_PRECISION, "A");
    if (sparse) {
        Field individuals;
        auto P = precision(*sparse, individuals);
        names = individuals.levels;
        inverse = {std::move(P.rows), std::move(P.columns), std::move(P.values)};
    } else
        A = relationship(in, "A", names);
    const auto G = relationship(in, "G", markers);
    in.finish();
    Map index;
    for (size_t i = 0; i < names.size(); ++i)
        index.emplace(names[i], i);
    Codes genotyped;
    for (auto& key : markers) {
        require(index.count(key), "genotyped individual ", key, " is not in A");
        genotyped.push_back(index.at(key));
    }
    g::Blend blend;
    blend.weight = p.get_double("weight");
    blend.align = p.get_bool("align");
    blend.tau = p.get_double("tau");
    blend.omega = p.get_double("omega");
    g::Mismatch failure;
    g::Triplets combined;
    const auto status =
        sparse ? g::single_step(inverse, names.size(), G, genotyped, blend, combined, failure)
               : g::single_step(A, G, genotyped, blend, failure);
    require(
        failure != g::Mismatch::pedigree,
        sparse
            ? "the sparse inverse A is not positive definite"
            : "the pedigree relationship of the genotyped individuals is singular, keep one plant per clone");
    require(failure != g::Mismatch::scale,
            "align needs different genotyped individuals in both relationships");
    require(
        failure != g::Mismatch::genomic,
        "the blended genomic relationship is not positive definite, increase weight, set align to false or change tau and omega");
    require(status == N4M_OK, "single-step relationship failed");
    auto result = std::make_unique<Result>();
    result->set_string_vector("ids", names);
    if (sparse)
        report_inverse(*result, combined);
    else
        square(*result, "relationship", A, names.size());
    *out = result.release();
    return N4M_OK;
}
}  // namespace n4m::estimator
