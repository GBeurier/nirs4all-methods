// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "core/mixed/equations.hpp"
#include "core/mixed/structured.hpp"
#include "labelled.hpp"

namespace n4m::estimator {
namespace {
using namespace labelled;
void table(const Named& v, Field& f) {
    auto rows = labels(v.row_ids, v.n_row_ids);
    auto& x = *v.matrix;
    f.columns = labels(v.column_ids, v.n_column_ids);
    f.width = static_cast<size_t>(x.cols);
    Map map;
    for (auto& id : rows)
        map.emplace(id, map.size());
    for (auto& l : f.levels) {
        require(map.count(l), "missing table row ", l);
        for (size_t j = 0; j < f.width; ++j) {
            double z = value(x, map.at(l), j);
            require(std::isfinite(z), "non-finite lookup");
            f.table.push_back(z);
        }
    }
}
Vector kernel(const Named& v, Field& f, bool inverse, bool extend) {
    auto r = labels(v.row_ids, v.n_row_ids);
    auto c = v.n_column_ids ? labels(v.column_ids, v.n_column_ids) : r;
    size_t n = r.size();
    require(n && v.matrix->rows == v.matrix->cols && n == c.size(),
            "kernel needs square labelled rows and columns");
    Map rows, cols;
    for (size_t i = 0; i < n; ++i) {
        rows.emplace(r[i], i);
        cols.emplace(c[i], i);
        if (!f.codes.count(r[i]) && extend) {
            f.codes[r[i]] = f.levels.size();
            f.levels.push_back(r[i]);
        }
    }
    Codes a, b;
    for (auto& l : f.levels) {
        require(rows.count(l) && cols.count(l), "missing kernel row or column ", l, " in ", v.name);
        a.push_back(rows.at(l));
        b.push_back(cols.at(l));
    }
    require(a.size() == n, "unexpected kernel ids");
    Vector K(product(n, n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            K[i * n + j] = value(*v.matrix, a[i], b[j]);
    size_t pivot = 0;
    double minimum = 0;
    try {
        m::validate_kernel({K.data(), static_cast<int64_t>(n), 1}, n, true, pivot, minimum);
    } catch (n4m_status_t) {
        throw std::invalid_argument("asymmetric, nonfinite or negative kernel " + string(v.name)
                                    + " at pivot " + std::to_string(pivot));
    }
    if (inverse) {
        require(core::spd::factor(K.data(), n, n) == n, "inverse kernel must be positive definite");
        Vector eye(K.size());
        for (size_t i = 0; i < n; ++i)
            eye[i * n + i] = 1;
        for (bool tr : {false, true})
            core::spd::solve(K.data(), n, n, eye.data(), n, n, tr);
        K.swap(eye);
    }
    return K;
}
// Add the ids of a relationship to the levels of its factor, which must all be
// present. Gives the level of each id.
Codes extend(const Named& v, Field& f) {
    const auto names = labels(v.row_ids, v.n_row_ids);
    Codes level;
    for (const auto& id : names) {
        const auto [it, added] = f.codes.emplace(id, f.levels.size());
        if (added)
            f.levels.push_back(id);
        level.push_back(it->second);
    }
    if (names.size() < f.levels.size()) {
        const std::set<string> known(names.begin(), names.end());
        for (const auto& l : f.levels)
            require(known.count(l), "missing kernel row ", l, " in ", v.name);
    }
    return level;
}
m::Precision precision(const Named& v, Field& f) {
    const auto level = extend(v, f);
    const auto& x = *v.matrix;
    m::Precision P{level.size(), {}, {}, {}};
    std::vector<std::pair<size_t, size_t>> pairs;
    for (int64_t e = 0; e < x.rows; ++e) {
        size_t place[2];
        for (size_t side = 0; side < 2; ++side) {
            const double i = value(x, static_cast<size_t>(e), side);
            require(i >= 0 && i < static_cast<double>(level.size()) && i == std::floor(i),
                    "row ",
                    e + 1,
                    " of the sparse inverse ",
                    v.name,
                    " does not point to one of its ids, counted from 0");
            place[side] = level[static_cast<size_t>(i)];
        }
        const double entry = value(x, static_cast<size_t>(e), 2);
        require(std::isfinite(entry), "nonfinite entry in the sparse inverse ", v.name);
        P.rows.push_back(std::max(place[0], place[1]));
        P.columns.push_back(std::min(place[0], place[1]));
        P.values.push_back(entry);
        pairs.emplace_back(P.rows.back(), P.columns.back());
    }
    std::sort(pairs.begin(), pairs.end());
    const auto twice = std::adjacent_find(pairs.begin(), pairs.end());
    require(twice == pairs.end(), "the sparse inverse ", v.name, " gives one pair twice");
    return P;
}
// The relationship itself, for the structures without sparse equations.
Vector expand(const m::Precision& P, const char* name, size_t limit) {
    const size_t n = P.levels, bytes = product(product(n, n), sizeof(double));
    require(bytes <= limit,
            "the relationship of ",
            name,
            " needs ",
            bytes,
            " bytes, over memory_limit");
    Vector K(product(n, n));
    for (size_t e = 0; e < P.values.size(); ++e)
        K[P.rows[e] * n + P.columns[e]] = P.values[e];
    Vector diagonal(n);
    for (size_t i = 0; i < n; ++i)
        diagonal[i] = K[i * n + i];
    bool definite = core::spd::factor(K.data(), n, n) == n;
    for (size_t i = 0; i < n; ++i)
        definite = definite && K[i * n + i] * K[i * n + i] >= 1e-12 * diagonal[i];
    require(definite && core::spd::inverse(K.data(), n, n) == N4M_OK,
            "the sparse inverse ",
            name,
            " must be positive definite");
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < i; ++j)
            K[j * n + i] = K[i * n + j];
    return K;
}
// One relationship as the formula names it: itself, its inverse, or the
// entries of its inverse.
struct Relationship {
    const Named* input = nullptr;
    enum Form { kernel, inverse, sparse } form = kernel;
    static Relationship take(Inputs& in, const Atom& a, const string& source) {
        for (auto [prefix, kind, form] : {std::make_tuple("", N4M_NAMED_KERNEL, kernel),
                                          std::make_tuple(".inverse.", N4M_NAMED_KERNEL, inverse),
                                          std::make_tuple("", N4M_NAMED_PRECISION, sparse)})
            if (const auto* v = in.take(kind, prefix + source))
                return {v, form};
        a.error("missing kernel " + source);
    }
};
struct Random {
    Strings keys;
    string source, name;
    size_t groups = 1, levels = 1, vm = SIZE_MAX, diag = SIZE_MAX;
    Codes codes, group, selected;
    Vector K;
    // Instead of K, until the end of the fit.
    bool sparse = false;
    m::Precision P;
    bool ide = false, shared = false;
    std::vector<Basis> slopes;
    Codes component;
    Vector multipliers;
    double multiplier(const Row& row, const Fields& fields) const {
        double z = 1;
        for (size_t j = 0; j < slopes.size(); ++j) {
            auto& b = slopes[j];
            z *= b.eval(row, fields.at(b.name)).at(component[j]);
        }
        require(std::isfinite(z), "invalid random covariate");
        return z;
    }
    size_t code(const Row& row, const Fields& fields) const {
        size_t l = 0;
        for (auto& key : keys)
            l = l * fields.at(key).levels.size() + static_cast<size_t>(row.at(key)[0]);
        return l;
    }
    void layout(const Fields& fields, size_t limit = INT32_MAX) {
        levels = 1;
        size_t stride = 1;
        for (size_t j = 0; j < keys.size(); ++j) {
            auto n = fields.at(keys[j]).levels.size();
            levels = product(levels, n);
            if (j > diag)
                stride *= n;
        }
        require(levels && levels <= limit, "random level count");
        if (diag != SIZE_MAX) {
            auto n = fields.at(keys[diag]).levels.size();
            group.resize(levels);
            for (size_t i = 0; i < levels; ++i) {
                auto it = std::find(selected.begin(), selected.end(), (i / stride) % n);
                group[i] =
                    it == selected.end() ? SIZE_MAX : static_cast<size_t>(it - selected.begin());
            }
        }
    }
    m::Term view() const {
        using C = m::Covariance;
        return {ide                ? C::ide
                : vm != SIZE_MAX   ? C::vm
                : diag != SIZE_MAX ? C::diag
                                   : C::idv,
                levels,
                codes.data(),
                {K.data(), static_cast<int64_t>(levels), 1},
                diag == SIZE_MAX ? nullptr : group.data(),
                groups,
                multipliers.empty() ? nullptr : multipliers.data(),
                shared,
                sparse ? &P : nullptr};
    }
};
class Mixed final : public Adapter, public FixedDesign {
    std::vector<Random> random;
    Strings variance_names, blup_names;
    bool explicit_scale = false;
    size_t strata = 1;
    m::Result model;
    Result report;
    void prepare_random(const Formula& formula,
                        const Batch& batch,
                        Inputs& in,
                        Strings& initial,
                        bool reml,
                        size_t limit) {
        std::map<string, string> sources;
        std::map<string, Relationship> matrices;
        for (auto& term : formula.terms) {
            Random t;
            Strings init;
            string scale_name;
            size_t scales = 0, width = 1;
            bool separate = false, conditional = false;
            size_t condition_pos = 0;
            for (auto& a : term) {
                auto& f = fields.at(a.name);
                auto fn = a.function;
                string label = a.name;
                bool numeric = !f.factor() || (fn == "mbf" && (term.size() > 1 || a.diagonal))
                               || fn == "lin" || fn == "C";
                if (numeric) {
                    if (fn == "and" || fn == "dsum")
                        a.error("expected a random covariate");
                    Basis b;
                    b.prepare(a, f, batch.at(a.name), true, in);
                    if (a.diagonal) {
                        if (separate || t.diag != SIZE_MAX || width != 1)
                            a.error("multiple variance groups");
                        separate = true;
                        ++scales;
                    } else if (separate && b.width != 1)
                        a.error("multiple grouped bases");
                    width = product(width, b.width);
                    require(width && width <= 2048, "too many random columns");
                    t.slopes.push_back(std::move(b));
                    label = a.label;
                } else if (fn == "vm") {
                    if (t.vm != SIZE_MAX)
                        a.error("two relationship structures in one term");
                    auto mode = m::literal(a.arg("singG", "NULL"));
                    if (mode != "NULL" && mode != "PD" && mode != "PSD" && mode != "ND"
                        && mode != "NSD")
                        a.error("unknown singG");
                    t.source = m::literal(a.arg("source", a.name));
                    sources[a.name] = t.source;
                    if (!matrices.count(t.source))
                        matrices[t.source] = Relationship::take(in, a, t.source);
                    const auto [v, form] = matrices.at(t.source);
                    if (form == Relationship::sparse) {
                        t.P = precision(*v, f);
                        t.sparse = reml;
                        if (!reml)
                            t.K = expand(t.P, v->name, limit);
                    } else
                        t.K = kernel(*v, f, form == Relationship::inverse, true);
                    t.vm = t.keys.size();
                    retains = true;
                    label = "vm(" + a.name + ", " + t.source + ")";
                } else if (fn == "mbf") {
                    if (t.vm != SIZE_MAX)
                        a.error("two relationship structures in one term");
                    // Independent coefficients on table columns give the
                    // same random contribution as their row Gram matrix.
                    const size_t n = f.levels.size();
                    t.K.resize(product(n, n));
                    for (size_t i = 0; i < n; ++i)
                        for (size_t j = 0; j < n; ++j)
                            for (size_t h = 0; h < f.width; ++h)
                                t.K[i * n + j] +=
                                    f.table.at(i * f.width + h) * f.table.at(j * f.width + h);
                    t.vm = t.keys.size();
                    label = a.label;
                } else if (fn == "ide") {
                    if (!sources.count(a.name)
                        || m::literal(a.arg("source", sources[a.name])) != sources[a.name])
                        a.error("ide needs a preceding vm with the same source");
                    t.ide = true;
                    label = "ide(" + a.name + ")";
                } else if (fn == "diag" || fn == "idh" || fn == "at") {
                    if (t.diag != SIZE_MAX || separate)
                        a.error("multiple variance groups in a product are not identifiable");
                    conditional = fn == "at";
                    condition_pos = t.name.empty() ? 0 : t.name.size() + 1;
                    t.diag = t.keys.size();
                    t.selected = selected(a, f);
                    t.groups = t.selected.size();
                    if (fn != "at")
                        ++scales;
                } else if (fn == "idv") {
                    ++scales;
                    scale_name = a.name;
                } else if (!fn.empty() && fn != "id")
                    a.error(
                        "recognised, not available yet in random terms (methods/write_mixed_model.html#coverage)");
                if (scales > 1)
                    a.error("two free variance scales in a product are not identifiable");
                if (a.args.count("init"))
                    init = a.values("init");
                if (!t.name.empty())
                    t.name += ":";
                t.name += label;
                if (!numeric)
                    t.keys.push_back(a.name);
            }
            if (t.vm != SIZE_MAX && t.keys.size() > 1 && scales == 0)
                term.front().error("use vm(f,K):idv(g) for one free scale");
            if (t.ide && term.size() != 1)
                term.front().error("ide must accompany a single vm term");
            if (t.keys.empty() && t.slopes.empty())
                term.front().error("missing random design");
            if (!init.empty() && init.size() != (separate ? width : t.groups))
                term.front().error("wrong init length");
            for (size_t g = 0; g < (separate ? width : t.groups); ++g) {
                string name = t.name;
                if (t.diag != SIZE_MAX) {
                    auto& key = t.keys[t.diag];
                    auto& l = fields.at(key).levels[t.selected[g]];
                    if (conditional) {
                        name.replace(condition_pos, key.size(), "at(" + key + ", " + l + ")");
                    } else
                        name += "!" + key + "_" + l;
                }
                if (separate)
                    name += "!" + std::to_string(g + 1);
                if (!scale_name.empty())
                    name += "!" + scale_name;
                variance_names.push_back(name);
                initial.push_back(init.empty() ? "NA" : init[g]);
            }
            require(random.size() + width <= 2048, "too many random columns");
            for (size_t i = 0; i < width; ++i) {
                auto col = t;
                col.shared = i > 0 && !separate;
                size_t index = i;
                for (auto& basis : t.slopes) {
                    col.component.push_back(index % basis.width);
                    index /= basis.width;
                }
                if (width > 1)
                    col.name += "_" + std::to_string(i + 1);
                random.push_back(std::move(col));
            }
        }
        for (auto& t : random) {
            t.layout(fields, 1000000);
            if (t.vm != SIZE_MAX)
                require(t.sparse ? t.P.levels == fields.at(t.keys[t.vm]).levels.size()
                                 : t.K.size()
                                       == product(fields.at(t.keys[t.vm]).levels.size(),
                                                  fields.at(t.keys[t.vm]).levels.size()),
                        "inconsistent relationship levels");
            if (t.vm != SIZE_MAX && t.keys.size() > 1) {
                size_t n = fields.at(t.keys[t.vm]).levels.size(), stride = 1;
                for (size_t j = t.vm + 1; j < t.keys.size(); ++j)
                    stride *= fields.at(t.keys[j]).levels.size();
                if (t.sparse) {
                    // One copy for each combination of the other factors.
                    m::Precision all{t.levels, {}, {}, {}};
                    for (size_t i = 0; i < t.levels; ++i)
                        if (i / stride % n == 0)
                            for (size_t e = 0; e < t.P.values.size(); ++e) {
                                all.rows.push_back(i + t.P.rows[e] * stride);
                                all.columns.push_back(i + t.P.columns[e] * stride);
                                all.values.push_back(t.P.values[e]);
                            }
                    t.P = std::move(all);
                }
                Vector block(t.sparse ? 0 : product(t.levels, t.levels));
                for (size_t i = 0; i < t.levels && !t.sparse; ++i) {
                    size_t l = i / stride % n;
                    for (size_t j = 0; j < n; ++j)
                        block[i * t.levels + i - l * stride + j * stride] = t.K[l * n + j];
                }
                t.K.swap(block);
            }
            for (size_t i = 0; i < t.levels; ++i) {
                string label;
                size_t l = i;
                for (auto it = t.keys.rbegin(); it != t.keys.rend(); ++it) {
                    auto& v = fields.at(*it).levels;
                    label = *it + "_" + v[l % v.size()] + (label.empty() ? "" : ":" + label);
                    l /= v.size();
                }
                blup_names.push_back(t.name + "!" + label);
            }
        }
    }
    void block_names(
        m::Structure& b, const string& key, const Strings& levels, Strings init, Strings& initial) {
        size_t n = b.width, count = m::parameter_count(b);
        b.offset = initial.size();
        require(init.empty() || init.size() == count, "wrong init length for ", b.kind);
        if (init.empty())
            init.resize(count, "NA");
        initial.insert(initial.end(), init.begin(), init.end());
        auto prefix = b.name + "!" + key + "_";
        auto diagonal = [&]() {
            for (auto& l : levels)
                variance_names.push_back(prefix + l);
        };
        if (b.kind == "idv")
            variance_names.push_back(b.name);
        else if (b.kind == "diag")
            diagonal();
        else if (b.rank) {
            if (b.kind == "fa")
                diagonal();
            for (size_t j = 0; j < b.rank; ++j)
                for (auto& l : levels)
                    variance_names.push_back(prefix + l + ":fa" + std::to_string(j + 1));
        } else {
            if (b.kind == "corv" || b.kind == "corh")
                variance_names.push_back(b.name + "!" + key + "!cor");
            else
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = 0; j < i + size_t(b.kind == "us"); ++j)
                        variance_names.push_back(prefix + levels[i] + ":" + levels[j]);
            if (b.kind == "corv" || b.kind == "corgv")
                variance_names.push_back(b.name + "!" + key);
            if (b.kind == "corh" || b.kind == "corgh")
                diagonal();
        }
        model.structured.blocks.push_back(b);
    }

    void prepare_blocks(
        const Formula& formula, const Batch& batch, Inputs& in, Strings& initial, size_t limit) {
        std::map<string, Relationship> matrices;
        for (auto& term : formula.terms) {
            m::Structure b;
            b.first = random.size();
            Random t;
            Basis basis;
            Strings init, levels;
            string key;
            const Atom* axis = nullptr;
            Relationship relationship;
            b.kind = "idv";
            for (auto& a : term) {
                auto& f = fields.at(a.name);
                auto& fn = a.function;
                string label = a.name;
                if (!a.structure.empty() || fn == "diag" || fn == "idh") {
                    if (axis)
                        a.error("multiple variance structures in a product");
                    axis = &a;
                    b.kind = a.structure.empty() ? "diag" : a.structure;
                    if (fn == "cor" || fn == "corg")
                        b.kind += "v";
                    key = a.name;
                    if (fn == "str") {
                        if (f.factor() || f.width != 1 || f.high == f.low)
                            a.error("str requires a varying numeric slope");
                        auto& group = fields.at(a.arg("group"));
                        if (a.args.count("size")
                            && m::number(a.arg("size")) != static_cast<double>(group.levels.size()))
                            a.error("id size does not match the grouping factor");
                        basis.name = a.name;
                        basis.fn = "str";
                        basis.width = 2;
                        b.center = basis.offset = f.means[0];
                        b.spread = basis.power = (f.high - f.low) * .5;
                        levels = {"Intercept", a.name};
                        label = a.label;
                    } else if (fn == "pol" || fn == "leg" || fn == "grp" || fn == "mbf") {
                        basis.prepare(a, f, batch.at(a.name), true, in);
                        for (size_t j = 0; j < basis.width; ++j)
                            levels.push_back(std::to_string(j + basis.first));
                        label = a.label;
                    } else {
                        if (!f.factor())
                            a.error("variance structure requires a factor");
                        levels = f.levels;
                        basis.name = a.name;
                        basis.width = levels.size();
                    }
                    b.width = levels.size();
                    if (b.width < 2 || b.width > 64)
                        a.error("expected 2 to 64 covariance levels");
                    if (fn == "fa" || fn == "rr") {
                        double rank = m::number(a.arg("k", "1"), a.column);
                        if (rank < 1 || rank > static_cast<double>(b.width)
                            || rank != std::floor(rank))
                            a.error("invalid factor rank");
                        b.rank = static_cast<size_t>(rank);
                        if (m::parameter_count(b) - b.rank * (b.rank - 1) / 2
                            > b.width * (b.width + 1) / 2)
                            a.error("factor rank is not identifiable");
                    }
                    init = a.values("init");
                    if (!init.empty() && (fn == "cor" || fn == "corg")
                        && init.size() + 1 == m::parameter_count(b))
                        init.push_back("NA");
                } else {
                    if (!f.factor() || (fn != "" && fn != "id" && fn != "vm" && fn != "idv"))
                        a.error("expected an identity factor or vm beside a covariance structure");
                    if (fn == "idv") {
                        if (term.size() != 1)
                            a.error("two free variance scales are not identifiable");
                        init = a.values("init");
                    }
                    if (fn == "vm") {
                        if (relationship.input)
                            a.error("multiple relationships");
                        t.source = m::literal(a.arg("source", a.name));
                        auto mode = m::literal(a.arg("singG", "NULL"));
                        if (mode != "NULL" && mode != "PD" && mode != "PSD" && mode != "ND"
                            && mode != "NSD")
                            a.error("unknown singG");
                        if (!matrices.count(t.source))
                            matrices[t.source] = Relationship::take(in, a, t.source);
                        relationship = matrices.at(t.source);
                        label = "vm(" + a.name + ", " + t.source + ")";
                    }
                    t.keys.push_back(a.name);
                }
                if (!b.name.empty())
                    b.name += ":";
                b.name += label;
            }
            if (axis && (t.keys.size() > 1 || (!t.keys.empty() && t.keys[0] == key)))
                axis->error("expected one distinct identity factor or vm");
            if (relationship.input && t.keys.size() != 1)
                term.front().error("expected one vm factor");
            Vector K;
            if (const auto* v = relationship.input) {
                double n = static_cast<double>(v->n_row_ids);
                double bytes = 3 * n * n * sizeof(double);
                require(bytes <= static_cast<double>(limit),
                        "kernel validation needs ",
                        static_cast<uint64_t>(bytes),
                        " bytes, over memory_limit");
                auto& f = fields.at(t.keys[0]);
                K = relationship.form == Relationship::sparse
                        ? expand(precision(*v, f), v->name, limit)
                        : kernel(*v, f, relationship.form == Relationship::inverse, true);
                retains = true;
            }
            block_names(b, key, levels, init, initial);
            require(random.size() + b.width <= 2048 && initial.size() <= 2048,
                    "too many covariance parameters");
            t.layout(fields, 1000000);
            for (size_t j = 0; j < b.width; ++j) {
                auto col = t;
                if (relationship.input && !j) {
                    col.vm = 0;
                    col.K = std::move(K);
                }
                col.name = b.name;
                if (axis) {
                    col.slopes.push_back(basis);
                    col.component.push_back(j);
                    col.name += "!" + key + "_" + levels[j];
                }
                for (size_t i = 0; i < t.levels; ++i) {
                    size_t l = i;
                    string suffix;
                    for (auto it = t.keys.rbegin(); it != t.keys.rend(); ++it) {
                        auto& lev = fields.at(*it).levels;
                        suffix = "!" + *it + "_" + lev[l % lev.size()] + suffix;
                        l /= lev.size();
                    }
                    blup_names.push_back(col.name + suffix);
                }
                random.push_back(std::move(col));
            }
        }
    }

    size_t scale_index() const {
        auto& bs = model.structured.blocks;
        return !bs.empty() && bs.back().name == "units:trait" ? bs.back().offset
                                                              : model.variance.size();
    }
    void structured_diagnostics() {
        auto& state = model.structured;
        if (state.blocks.empty())
            return;
        report.set_scalar("required_bytes", static_cast<double>(model.report.required_bytes));
        report.set_scalar("starts", static_cast<double>(state.start_likelihoods.size()));
        col(report, "start_likelihoods", state.start_likelihoods);
        report.set_scalar("boundary", state.boundary ? 1 : 0);
        report.set_scalar("relative_step", model.report.relative_step);
        // A dense between-genotype solve may also have independent
        // within-plot contrasts, so the number of panels is insufficient.
        bool blocks = random.empty() || (state.blocks.size() == 2 && random.front().vm == SIZE_MAX);
        report.set_string_vector("solver",
                                 {!state.rotation.empty() ? "Kronecker"
                                  : blocks                ? "Block"
                                                          : "Dense"});
        Strings names;
        for (size_t h = 0; h < state.blocks.size(); ++h) {
            auto& b = state.blocks[h];
            bool residual = h + 1 == state.blocks.size();
            names.push_back(b.name);
            auto g = m::covariance_matrix(b, model.variance);
            size_t n = b.width;
            Vector corr(n * n, missing);
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j) {
                    double den = std::sqrt(g[i * n + i] * g[j * n + j]);
                    if (den > 0)
                        corr[i * n + j] = g[i * n + j] / den;
                }
            string suffix = residual ? "_residual" : h ? "_" + std::to_string(h + 1) : "";
            square(report, "covariance" + suffix, g, n);
            square(report, "correlation" + suffix, corr, n);
            if (b.rank) {
                auto load = m::rotated_loadings(b, model.variance);
                Vector share(n);
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < b.rank; ++j)
                        share[i] += load[i * b.rank + j] * load[i * b.rank + j];
                    share[i] = g[i * n + i] > 0 ? share[i] / g[i * n + i] : missing;
                }
                report.set_double_matrix("loadings" + suffix,
                                         load,
                                         static_cast<int64_t>(n),
                                         static_cast<int64_t>(b.rank));
                col(report, "explained" + suffix, share);
            }
        }
        report.set_string_vector("covariance_terms", names);
    }

    void diagnostics() {
        structured_diagnostics();
        auto& r = model.report;
        if (!model.equations.offset.empty()) {
            report.set_string_vector("solver", {"Sparse"});
            report.set_scalar("required_bytes", static_cast<double>(r.required_bytes));
        }
        Vector se(model.variance.size(), missing);
        for (size_t i = 0; i < se.size(); ++i) {
            m::Delta delta;
            if (m::variance_function(
                    model,
                    [i](const Vector& v, Vector& g) {
                        g.assign(v.size(), 0);
                        g[i] = 1;
                        return v[i];
                    },
                    delta)
                    == N4M_OK
                && delta.se)
                se[i] = *delta.se;
        }
        auto variance = model.variance;
        if (explicit_scale) {
            auto pos = static_cast<ptrdiff_t>(scale_index());
            variance.insert(variance.begin() + pos, 1);
            se.insert(se.begin() + pos, missing);
        }
        col(report, "variance", variance);
        col(report, "variance_se", se);
        report.set_string_vector("variance_names", variance_names);
        report.set_string_vector("fixed_names", blue_names);
        report.set_string_vector("random_names", blup_names);
        col(report, "blue", model.blue);
        col(report, "blup", model.blup);
        col(report, "score", model.score);
        col(report, "history", r.history);
        square(report, "ai", model.ai, model.variance.size());
        report.set_scalar("likelihood", model.likelihood);
        report.set_scalar("rank", static_cast<double>(model.reduced.design.rank));
        report.set_scalar("iterations", static_cast<double>(r.iterations));
        report.set_scalar("projected_score", r.projected_score);
        report.set_scalar("condition", r.condition);
        report.set_scalar("n_dropped", static_cast<double>(r.dropped.size()));
        ids(report, "dropped", r.dropped);
        ids(report, "aliases", r.aliases);
        ids(report, "active", r.active);
        for (auto& [key, v] : fields)
            if (v.factor())
                report.set_string_vector("levels_" + key, v.levels);
        m::Criteria stats;
        if (m::criteria(model, stats) == N4M_OK) {
            report.set_scalar("aic", stats.aic);
            report.set_scalar("bic", stats.bic);
        }
    }

public:
    uint64_t capabilities() const noexcept override {
        return N4M_CAP_SERIALIZABLE | (retains ? N4M_CAP_RETAINS_TRAINING_ROWS : 0);
    }
    int64_t n_features_in() const noexcept override {
        return 0;
    }
    int64_t n_outputs() const noexcept override {
        return 1;
    }
    const Result* fit_result() const noexcept override {
        return &report;
    }
    n4m_status_t fit(n4m_context_t* ctx, const Params& p, const FitInputs& raw) override {
        Inputs in(raw);
        auto ff = m::parse_formula(p.get_string("fixed")),
             rf = m::parse_formula(p.get_string("random")),
             ef = m::parse_formula(p.get_string("residual"));
        require(rf.response.empty() && ef.response.empty(), "only fixed may name a response");
        require(ef.terms.size() == 1 && !ef.terms.front().empty(),
                "expected one residual structure");
        auto& err = ef.terms.front();
        auto& e = err.front();
        bool grouped = (err.size() == 1 && e.function == "dsum")
                       || (err.size() == 2 && e.function == "at" && e.values("l").empty()
                           && err.back().name == "units" && err.back().function.empty());
        bool multi = !ff.responses.empty();
        size_t traits = multi ? ff.responses.size() : 1;
        bool structured = multi;
        for (auto& product : rf.terms) {
            for (auto& atom : product) {
                structured |= !atom.structure.empty();
                if (atom.function == "str" && product.size() != 1)
                    atom.error("str must be a complete random term");
            }
            if (product.front().function == "str") {
                Atom group;
                group.name = group.label = product.front().arg("group");
                group.column = product.front().column;
                product.push_back(std::move(group));
            }
        }
        if (multi) {
            require(traits <= 64, "at most 64 response traits");
            if (err.size() != 2 || e.name != "units" || (!e.function.empty() && e.function != "id")
                || err.back().name != "trait"
                || (err.back().function != "us" && err.back().function != "diag"
                    && err.back().function != "idh"))
                e.error("cbind requires units:us(trait) or units:diag(trait)");
        }
        explicit_scale = e.function == "idv" || grouped || multi;
        if (!multi && !grouped
            && (err.size() != 1 || e.name != "units"
                || (!e.function.empty() && e.function != "id" && !explicit_scale)))
            e.error(
                "residual recognised, not available yet, use ~ units or ~ dsum(~ units | trial) (methods/write_mixed_model.html#coverage)");
        if (grouped)
            err.resize(1);
        auto y = raw.Y;
        std::vector<const n4m_matrix_view_t*> responses;
        if (multi) {
            require(!y, "cbind names the response columns in data");
            for (auto& key : ff.responses) {
                auto* v = in.take(2, ".data." + key);
                if (!v)
                    v = in.take(2, key);
                require(v && v->matrix->cols == 1 && (!y || v->matrix->rows == y->rows),
                        "expected one numeric response column for ",
                        key);
                y = v->matrix;
                responses.push_back(y);
            }
        }
        if (!y && !ff.response.empty()) {
            auto response = in.take(2, ".data." + ff.response);
            if (!response)
                response = in.take(2, ff.response);
            if (response)
                y = response->matrix;
        }
        require(y && y->cols == 1, "supply one numeric response y or name it on the left of ~");
        size_t n = static_cast<size_t>(y->rows);
        require(!raw.sample_weight || raw.n_sample_weight == y->rows, "wrong sample_weight length");
        Batch batch;
        if (multi) {
            auto& field = fields["trait"];
            field.levels = ff.responses;
            field.index();
            batch["trait"].codes.resize(n);
        }
        std::vector<Formula*> formulas{&ff, &rf};
        if (grouped)
            formulas.push_back(&ef);
        for (auto formula : formulas)
            for (auto& term : formula->terms)
                for (auto& a : term) {
                    if (a.name == "trait" && !multi)
                        a.error("trait requires cbind in the fixed formula");
                    if (fields.count(a.name))
                        continue;
                    auto& f = fields[a.name];
                    auto& b = batch[a.name];
                    if (a.name == "units") {
                        for (size_t i = 0; i < n; ++i) {
                            f.levels.push_back(std::to_string(i + 1));
                            b.codes.push_back(i);
                        }
                        f.index();
                        continue;
                    }
                    const Named* v = nullptr;
                    for (auto prefix : {"", ".data."})
                        for (int kind : {1, 2})
                            if (!v)
                                v = in.take(kind, prefix + a.name);
                    if (!v)
                        a.error("unknown variable " + a.name);
                    if (v->matrix->rows != y->rows)
                        a.error("wrong row count");
                    decode(*v, f, b, true, false);
                }
        Strings initial;
        for (auto* form : {&ff, &rf})
            for (auto& term : form->terms)
                for (auto& a : term)
                    if (a.function == "mbf" && fields.at(a.name).table.empty()) {
                        auto t = in.take(3, a.name);
                        if (!t)
                            a.error("missing lookup table");
                        table(*t, fields.at(a.name));
                        retains = true;
                    }
        auto requested = static_cast<uint64_t>(p.get_int("memory_limit"));
        size_t limit =
            requested ? static_cast<size_t>(std::min<uint64_t>(requested, SIZE_MAX)) : SIZE_MAX;
        if (structured)
            prepare_blocks(rf, batch, in, initial, limit);
        else
            prepare_random(rf, batch, in, initial, p.get_bool("reml"), limit);
        prepare_fixed(ff, batch, in);
        in.finish();
        // The univariate sigma table lists the fitted residual component
        // before the fixed scale (ASReml-R 4.2, section 4.7).
        if (multi) {
            m::Structure residual;
            residual.first = random.size();
            residual.kind = err.back().function == "us" ? "us" : "diag";
            residual.name = "units:trait";
            residual.width = traits;
            variance_names.push_back("units:trait!R");
            block_names(residual, "trait", ff.responses, err.back().values("init"), initial);
        } else if (grouped) {
            auto& f = fields.at(e.name);
            if (!f.factor() || e.name == "units")
                e.error("residual grouping requires a factor");
            strata = f.levels.size();
            for (auto& l : f.levels) {
                variance_names.push_back(e.name + "_" + l + "!R");
                initial.push_back("NA");
            }
        } else {
            if (explicit_scale)
                variance_names.push_back("units!units");
            initial.push_back(e.arg("init", "NA"));
        }
        if (!multi) {
            variance_names.push_back("units!R");
            if (structured) {
                m::Structure residual;
                residual.first = random.size();
                residual.kind = grouped ? "diag" : "idv";
                residual.name = "units";
                residual.width = strata;
                residual.offset = initial.size() - strata;
                model.structured.blocks.push_back(residual);
            }
        }
        Vector x, yv, weights;
        size_t observations = product(n, traits);
        x.reserve(product(observations, blue_names.size()));
        Codes entity(observations);
        for (size_t l = 0; l < observations; ++l) {
            size_t i = l / traits;
            auto row = row_at(batch, fields, i);
            if (multi) {
                row["trait"] = {static_cast<double>(l % traits)};
                if (raw.sample_weight)
                    weights.push_back(raw.sample_weight[i]);
            }
            auto z = design(row);
            x.insert(x.end(), z.begin(), z.end());
            yv.push_back(value(multi ? *responses[l % traits] : *y, i));
            for (auto& t : random) {
                t.codes.push_back(t.code(row, fields));
                if (!t.slopes.empty())
                    t.multipliers.push_back(t.multiplier(row, fields));
            }
        }
        m::Data data{observations,
                     blue_names.size(),
                     1,
                     {x.data(), static_cast<int64_t>(blue_names.size()), 1},
                     yv.data(),
                     entity.data(),
                     weights.empty() ? raw.sample_weight : weights.data(),
                     {}};
        for (auto& t : random)
            data.terms.push_back(t.view());
        if (grouped) {
            data.residual = batch.at(e.name).codes.data();
            data.strata = strata;
            bool needed = fixed_keys.count(e.name);
            for (auto& t : random) {
                needed |= std::find(t.keys.begin(), t.keys.end(), e.name) != t.keys.end();
                for (auto& b : t.slopes)
                    needed |= b.name == e.name;
            }
            if (!needed)
                fields.erase(e.name);
        }
        m::Options options;
        options.reml = p.get_bool("reml");
        options.max_iterations = static_cast<size_t>(p.get_int("max_iter"));
        m::Constraints c{p.get_doubles("lower"),
                         p.get_doubles("upper"),
                         p.get_doubles("equations"),
                         p.get_doubles("rhs"),
                         p.get_doubles("start")};
        auto k = initial.size();
        if (multi)
            for (auto* v : {&c.lower, &c.upper, &c.start})
                if (v->size() == k + 1) {
                    auto index = model.structured.blocks.back().offset;
                    require((*v)[index] == 1., "units:trait!R is fixed at one");
                    v->erase(v->begin() + static_cast<ptrdiff_t>(index));
                }
        for (auto& v : {&c.lower, &c.upper, &c.start})
            require(v->empty() || v->size() == k, "wrong variance vector length");
        require(k <= 2048 || !structured, "too many covariance parameters");
        require(c.equations.size() == k * c.rhs.size(), "one equation row per rhs");
        for (size_t j = 0; j < k; ++j) {
            auto s = initial[j];
            if (s == "NA")
                continue;
            if (c.start.empty())
                c.start.assign(k, structured ? missing : 1.);
            bool fix = s.rfind("F=", 0) == 0;
            bool positive = s.rfind("P=", 0) == 0;
            if (fix || positive || (structured && s.rfind("U=", 0) == 0))
                s = s.substr(2);
            if (structured && positive) {
                if (c.lower.empty())
                    c.lower.assign(k, -std::numeric_limits<double>::infinity());
                c.lower[j] = std::max(0., c.lower[j]);
            }
            c.start[j] = m::number(s);
            if (fix) {
                if (c.lower.empty())
                    c.lower.assign(k, structured ? -std::numeric_limits<double>::infinity() : 0.);
                if (c.upper.empty())
                    c.upper.assign(k, std::numeric_limits<double>::infinity());
                c.lower[j] = c.upper[j] = c.start[j];
            }
        }
        if (!c.lower.empty() || !c.upper.empty() || !c.start.empty() || !c.rhs.empty())
            options.constraints = &c;
        n4m_status_t st = N4M_OK;
        options.square_bytes = limit;
        if (structured) {
            try {
                m::fit_structured(data, options, c, model);
            } catch (n4m_status_t failure) {
                st = failure;
            }
        } else
            st = m::fit(data, options, model);
        if (st != N4M_OK) {
            auto& r = model.report;
            if (r.reason == m::Reason::memory) {
                ctx->set_errorf("mixed model needs %llu bytes, over memory_limit",
                                static_cast<unsigned long long>(r.required_bytes));
                return st;
            }
            static const char* messages[] = {
                "failed",
                "invalid data, weights, constraints or start",
                "no residual degrees of freedom",
                "no response variation",
                "invalid kernel, not positive definite or too close to singular",
                "confounded variance terms are not identifiable",
                "factorization failed",
                "zero residual variance",
                "line search failed",
                "iteration budget exhausted",
                "memory limit exceeded"};
            ctx->set_errorf("%s at component %zu, iteration %zu, projected score %.6g",
                            messages[static_cast<int>(r.reason)],
                            r.component + 1,
                            r.iterations,
                            r.projected_score);
            return st;
        }
        diagnostics();
        for (auto& t : random) {
            Codes().swap(t.codes);
            Vector().swap(t.multipliers);
            t.P = {};
        }
        return N4M_OK;
    }
    n4m_status_t
    query(n4m_context_t* ctx, const string& op, const FitInputs& raw, Result** out) const override {
        Inputs in(raw);
        auto result = std::make_unique<Result>();
        auto& r = *result;
        if (op == "vpredict") {
            auto formula = in.option("formula");
            in.finish();
            string label;
            auto d = m::vpredict(model, variance_names, formula, label, explicit_scale);
            r.set_string_vector("name", {label});
            r.set_scalar("estimate", d.value);
            r.set_scalar("se", d.se.value_or(missing));
            if (explicit_scale)
                d.gradient.insert(d.gradient.begin() + static_cast<ptrdiff_t>(scale_index()), 0);
            col(r, "gradient", d.gradient);
        } else if (op == "predict" || op == "contrast") {
            auto classify = in.option("classify");
            auto status = predict_rows(ctx, in, classify, r, op == "contrast");
            if (status != N4M_OK)
                return status;
        } else
            return N4M_ERR_UNSUPPORTED;
        *out = result.release();
        return N4M_OK;
    }

private:
    n4m_status_t predict_rows(
        n4m_context_t* ctx, Inputs& in, const string& classify, Result& r, bool differences) const {
        Fields q = fields;
        Strings keys;
        std::map<string, std::vector<Vector>> grid;
        Batch batch;
        size_t rows = 0, averages = 1;
        if (!classify.empty()) {
            std::istringstream stream(classify);
            for (string key; std::getline(stream, key, ':');) {
                require(fields.count(key) && std::find(keys.begin(), keys.end(), key) == keys.end(),
                        "unknown or repeated classify name ",
                        key);
                keys.push_back(key);
            }
            require(!keys.empty() && classify.back() != ':',
                    "expected classify = factor or factor:factor");
            rows = 1;
        }
        auto margins = fixed_keys;
        if (!classify.empty() && !model.structured.blocks.empty())
            for (auto& t : random)
                for (auto& b : t.slopes)
                    if (fields.at(b.name).factor())
                        margins.insert(b.name);
        for (auto& [key, v] : q) {
            bool classified = std::find(keys.begin(), keys.end(), key) != keys.end();
            bool fixed_key = margins.count(key);
            auto input = in.take(v.factor() ? 1 : 2, key);
            if (!input)
                input = in.take(v.factor() ? 1 : 2, ".data." + key);
            if (input) {
                size_t n = static_cast<size_t>(input->matrix->rows);
                auto& b = batch[key];
                decode(*input, v, b, false, !fixed_key);
                if (classify.empty()) {
                    if (!rows)
                        rows = n;
                    require(rows == n, "inconsistent prediction row count");
                } else {
                    require(classified, "levels supplied outside classify for ", key);
                    for (size_t i = 0; i < n; ++i) {
                        if (v.factor())
                            grid[key].push_back({static_cast<double>(b.codes[i])});
                        else {
                            Vector z;
                            for (size_t j = 0; j < v.width; ++j)
                                z.push_back(value(*b.x, i, j));
                            grid[key].push_back(z);
                        }
                    }
                }
            } else if (classify.empty()) {
                if (key != "units")
                    throw std::invalid_argument("missing prediction input " + key);
            } else if (classified || fixed_key) {
                if (v.factor()) {
                    for (size_t j = 0; j < v.levels.size(); ++j)
                        grid[key].push_back({static_cast<double>(j)});
                } else if (classified && !v.points.empty()) {
                    for (auto z : v.points)
                        grid[key].push_back({z});
                } else
                    grid[key].push_back(v.means);
            }
            if (classified)
                rows = product(rows, grid.at(key).size());
            else if (!classify.empty() && fixed_key)
                averages = product(averages, grid.at(key).size());
        }
        if (!rows && fields.empty())
            rows = 1;
        require(rows > 0, "supply prediction rows or classify");
        require(product(rows, averages) <= 1000000, "prediction grid too large");
        m::Data data{};
        data.columns = blue_names.size();
        data.strata = strata;
        data.entities = model.reduced.d.size();
        std::vector<Vector> kernels(random.size());
        std::vector<Codes> groups(random.size());
        std::vector<std::map<Codes, size_t>> extra(random.size());
        std::map<string, const Named*> matrices;
        std::vector<bool> used(random.size(), true);
        for (size_t j = 0; j < random.size(); ++j) {
            auto& term = random[j];
            auto v = term.view();
            for (auto& key : term.keys)
                if (key == "units" || (!classify.empty() && !grid.count(key)))
                    used[j] = false;
            for (auto& b : term.slopes) {
                if (!classify.empty() && !grid.count(b.name)) {
                    auto& f = q.at(b.name);
                    if (f.factor())
                        used[j] = false;
                    else
                        grid[b.name].push_back(f.means);
                }
            }
            if (used[j] && term.sparse) {
                const auto& key = term.keys[term.vm];
                require(q.at(key).levels.size() == fields.at(key).levels.size(),
                        "unseen level ",
                        q.at(key).levels.back(),
                        " of ",
                        key,
                        ", a sparse inverse needs every level before the fit");
            } else if (used[j] && term.vm != SIZE_MAX) {
                auto& f = q.at(term.keys[term.vm]);
                if (!term.source.empty() && !matrices.count(term.source))
                    matrices[term.source] = in.take(4, term.source);
                auto* supplied = term.source.empty() ? nullptr : matrices.at(term.source);
                if (term.source.empty())
                    require(f.levels.size() == fields.at(term.keys[term.vm]).levels.size(),
                            "unseen level in mbf requires a table entry");
                size_t n = f.levels.size();
                require(model.equations.offset.empty() || (!supplied && n == term.levels),
                        "another relationship of this fit is a sparse inverse, so ",
                        term.name,
                        " needs every level before the fit");
                if (term.keys.size() == 1 && (supplied || n != term.levels)) {
                    auto& K = kernels[j];
                    if (supplied) {
                        K = kernel(*supplied, f, false, false);
                        for (size_t u = 0; u < term.levels; ++u)
                            for (size_t l = 0; l < term.levels; ++l)
                                require(K[u * n + l] == term.K[u * term.levels + l],
                                        "query kernel changes training block");
                    } else {
                        K.assign(product(n, n), 0);
                        for (size_t u = 0; u < n; ++u) {
                            if (u >= term.levels)
                                K[u * n + u] = 1;
                            else
                                std::copy_n(
                                    term.K.data() + u * term.levels, term.levels, K.data() + u * n);
                        }
                    }
                    v.levels = n;
                    v.kernel = {K.data(), static_cast<int64_t>(n), 1};
                } else
                    require(!supplied, "supply a joint kernel only for a simple vm term");
            }
            if (term.diag != SIZE_MAX)
                groups[j] = term.group;
            data.terms.push_back(v);
        }
        in.finish();
        Strings labels;
        Codes unseen(rows);
        std::vector<m::Contrast> targets;
        for (size_t i = 0; i < rows; ++i) {
            Row row;
            string label;
            if (classify.empty())
                row = row_at(batch, q, i);
            else {
                size_t idx = i;
                for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
                    auto& options = grid.at(*it);
                    auto z = options[idx % options.size()];
                    idx /= options.size();
                    auto& f = q.at(*it);
                    label =
                        (f.factor() ? f.levels[static_cast<size_t>(z[0])] : std::to_string(z[0]))
                        + (label.empty() ? "" : ":") + label;
                    row[*it] = z;
                }
            }
            if (!label.empty())
                labels.push_back(label);
            std::vector<m::Contrast> points;
            for (size_t k = 0; k < averages; ++k) {
                size_t idx = k;
                for (auto& [key, opts] : grid)
                    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                        row[key] = opts[idx % opts.size()];
                        idx /= opts.size();
                    }
                m::Contrast point;
                point.fixed = design(row);
                for (size_t j = 0; j < random.size(); ++j)
                    if (used[j]) {
                        auto& t = random[j];
                        auto& v = data.terms[j];
                        Codes tuple;
                        bool novel = false;
                        for (auto& key : t.keys) {
                            auto l = static_cast<size_t>(row.at(key)[0]);
                            tuple.push_back(l);
                            novel |= l >= fields.at(key).levels.size();
                        }
                        size_t l;
                        if (novel) {
                            unseen[i] = 1;
                            if (!model.structured.blocks.empty()
                                && model.structured.blocks[model.reduced.cells.first[j]].width
                                       > 1) {
                                require(t.keys.size() == 1, "unseen structured interaction");
                                l = tuple[0];
                                v.levels = std::max(v.levels, l + 1);
                            } else if (t.vm != SIZE_MAX) {
                                require(t.keys.size() == 1,
                                        "unseen interaction requires a simple vm term");
                                l = tuple[0];
                            } else {
                                auto it = extra[j].emplace(tuple, v.levels);
                                l = it.first->second;
                                if (it.second) {
                                    ++v.levels;
                                    if (t.diag != SIZE_MAX) {
                                        auto id = tuple[t.diag];
                                        require(id < fields.at(t.keys[t.diag]).levels.size(),
                                                "unseen variance group");
                                        auto g =
                                            std::find(t.selected.begin(), t.selected.end(), id);
                                        groups[j].push_back(
                                            g == t.selected.end()
                                                ? SIZE_MAX
                                                : static_cast<size_t>(g - t.selected.begin()));
                                    }
                                }
                            }
                        } else
                            l = t.code(row, fields);
                        if (t.diag == SIZE_MAX || groups[j][l] != SIZE_MAX)
                            point.random.push_back({j, l, t.multiplier(row, q)});
                    }
                points.push_back(std::move(point));
            }
            targets.emplace_back();
            require(m::margin(points, {}, targets.back()) == N4M_OK, "invalid prediction grid");
        }
        for (size_t j = 0; j < random.size(); ++j)
            if (!groups[j].empty())
                data.terms[j].group = groups[j].data();
        ids(r, "unseen", unseen);
        r.set_string_vector("levels", labels);
        Vector means, pev, reliability, errors;
        Strings status;
        // A table of thousands of levels keeps the errors of its rows only.
        constexpr size_t square_limit = 16000000;
        bool joint = differences || (!classify.empty() && rows <= 4000);
        require(product(joint ? rows : 1, rows) <= square_limit, "joint covariance too large");
        m::Inference joint_result;
        if (joint) {
            auto st = m::contrast(data, model, targets, {}, joint_result);
            if (st != N4M_OK) {
                set_error(ctx, "prediction covariance failed");
                return st;
            }
        }
        // Many rows of a sparse fit share one pass over the inverse.
        const bool sparse = !model.equations.offset.empty();
        const bool together = sparse && rows >= 200;
        m::RowEstimates each;
        if (together)
            each = m::equation_rows(data, model, targets);
        const size_t chunk = !sparse ? 1 : together ? rows : 64;
        for (size_t start = 0; start < rows; start += chunk) {
            if (together && !joint) {
                means = each.value;
                pev = each.error;
                for (size_t i = 0; i < rows; ++i) {
                    errors.push_back(std::sqrt(pev[i]));
                    status.push_back(each.estimable[i] ? "Estimable" : "Aliased");
                }
                reliability = each.reliability;
                break;
            }
            const auto from = targets.begin() + static_cast<std::ptrdiff_t>(start),
                       to = targets.begin()
                            + static_cast<std::ptrdiff_t>(std::min(rows, start + chunk));
            std::vector<m::Contrast> part(from, to);
            m::Inference own, genetic;
            if (!joint)
                require(m::contrast(data, model, part, {}, own) == N4M_OK, "prediction failed");
            const auto& e = joint ? joint_result.means : own.means;
            for (size_t i = 0; i < part.size(); ++i) {
                const size_t j = joint ? start + i : i;
                means.push_back(e.value[j]);
                errors.push_back(e.se[j]);
                pev.push_back(e.covariance[j * e.value.size() + j]);
                status.push_back(e.estimable[j] ? "Estimable" : "Aliased");
                part[i].fixed.assign(data.columns, 0);
            }
            if (together) {
                reliability = each.reliability;
                break;
            }
            require(m::contrast(data, model, part, {}, genetic) == N4M_OK,
                    "reliability calculation failed");
            const auto& values = genetic.means.reliability;
            reliability.insert(reliability.end(), values.begin(), values.end());
        }
        col(r, "mean", means);
        col(r, "std_error", errors);
        col(r, "pev", pev);
        col(r, "reliability", reliability);
        r.set_string_vector("status", status);
        if (joint) {
            auto& cov = joint_result.means.covariance;
            Vector sed(cov.size()), diff(cov.size());
            // Differences much smaller than the means lose digits. Then take
            // them between differences with the first row.
            m::Inference apart;
            double widest = 0, closest = std::numeric_limits<double>::infinity();
            double low = closest, high = -closest;
            for (size_t i = 0; i < rows; ++i) {
                if (!std::isfinite(means[i]))
                    continue;
                low = std::min(low, means[i]);
                high = std::max(high, means[i]);
                widest = std::max(widest, pev[i]);
                for (size_t j = 0; j < i; ++j) {
                    const double s = pev[i] + pev[j] - 2 * cov[i * rows + j];
                    if (std::isfinite(s))
                        closest = std::min(closest, s);
                }
            }
            const bool near = closest < 1e-6 * widest
                              || high - low < 1e-6 * std::max(std::abs(low), std::abs(high));
            if (near && rows > 1 && std::isfinite(means[0])) {
                std::vector<m::Contrast> from_first;
                for (size_t i = 1; i < rows; ++i) {
                    from_first.push_back(m::minus(targets[i], targets[0]));
                }
                require(m::contrast(data, model, from_first, {}, apart) == N4M_OK,
                        "difference failed");
            }
            auto precise = [&](size_t i, size_t j, double& d, double& s) {
                const auto& e = apart.means;
                const size_t n = rows - 1;
                d = e.value[i - 1] - (j ? e.value[j - 1] : 0);
                double v = e.covariance[(i - 1) * n + i - 1];
                if (j)
                    v += e.covariance[(j - 1) * n + j - 1] - 2 * e.covariance[(i - 1) * n + j - 1];
                s = std::sqrt(std::max(0., v));
            };
            for (size_t i = 0; i < rows; ++i)
                sed[i * rows + i] = missing;
            double total = 0;
            size_t count = 0;
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < i; ++j) {
                    double d = means[i] - means[j],
                           s = std::sqrt(std::max(0., pev[i] + pev[j] - 2 * cov[i * rows + j]));
                    if (std::isfinite(d) && !apart.means.value.empty())
                        precise(i, j, d, s);
                    if (!std::isfinite(d)) {
                        m::Inference pair;
                        require(m::contrast(data, model, {targets[i], targets[j]}, {{0, 1}}, pair)
                                    == N4M_OK,
                                "difference failed");
                        s = pair.differences.se[0];
                        d = pair.differences.value[0];
                    }
                    sed[i * rows + j] = sed[j * rows + i] = s;
                    diff[i * rows + j] = d;
                    diff[j * rows + i] = -d;
                    if (std::isfinite(s)) {
                        total += s;
                        ++count;
                    }
                }
            square(r, "vcov", cov, rows);
            square(r, "sed", sed, rows);
            square(r, "differences", diff, rows);
            r.set_scalar("avsed", count ? total / static_cast<double>(count) : missing);
        }
        return N4M_OK;
    }
    template<class State>
    static void check_fields(const State& s) {
        for (auto& [key, v] : s.fields)
            require(v.width && v.width <= 16384 && (v.factor() || v.means.size() == v.width)
                        && (v.points.empty() || (v.width == 1 && !v.factor())),
                    "field width");
        for (auto& t : s.fixed)
            for (auto& x : t.bases)
                require(s.fields.count(x.name) && x.width <= s.blue_names.size() && x.first <= 1,
                        "fixed dimensions");
    }
    // Save the reduced inference factors and dictionaries. No response,
    // plot rows or optimizer replay are needed at load time.
    template<class IO, class State>
    static void transfer(IO& io, State& s, bool extended, bool structured, bool equations) {
        auto& m = s.model;
        auto& d = m.reduced;
        auto& c = d.cells;
        auto& qr = d.design;
        auto& r = m.report;
        if (extended)
            io(s.strata, c.weights);
        io(s.intercept, s.explicit_scale, s.variance_names, s.blue_names, s.blup_names);
        transfer_design(io, s);
        size_t count = s.random.size();
        io(count);
        require(count <= 2048, "random term count");
        if constexpr (std::is_same_v<IO, Reader>)
            s.random.resize(count);
        for (auto& t : s.random) {
            io(t.keys, t.name, t.source, t.groups, t.vm, t.diag, t.selected, t.K, t.ide);
            if (extended) {
                io(t.shared, t.component);
                require(t.component.size() <= 64, "random product width");
                if constexpr (std::is_same_v<IO, Reader>)
                    t.slopes.resize(t.component.size());
                size_t j = 0;
                for (auto& b : t.slopes) {
                    io(b.name,
                       b.fn,
                       b.first,
                       b.width,
                       b.power,
                       b.offset,
                       b.weights,
                       b.alpha,
                       b.beta,
                       b.scale,
                       b.keep);
                    require(s.fields.count(b.name) && b.width <= 2048 && b.first <= 1
                                && t.component[j++] < b.width,
                            "random basis dimensions");
                }
            }
            if constexpr (std::is_same_v<IO, Reader>) {
                require((!t.keys.empty() || !t.slopes.empty())
                            && (t.diag == SIZE_MAX || t.diag < t.keys.size())
                            && (t.vm == SIZE_MAX || t.vm < t.keys.size()),
                        "random structure");
                if (t.vm != SIZE_MAX)
                    s.retains = true;
                t.layout(s.fields, s.blup_names.size());
            }
        }
        transfer_fit(io, m);
        if (equations) {
            auto& state = m.equations;
            double bytes = static_cast<double>(r.required_bytes);
            io(state.offset, bytes);
            core::sparse::Factor::transfer(io, state.factor);
            for (auto& t : s.random)
                io(t.sparse);
            if constexpr (std::is_same_v<IO, Reader>) {
                state.priors.resize(count);
                require(bytes >= 0 && bytes < static_cast<double>(SIZE_MAX), "workspace size");
                r.required_bytes = static_cast<size_t>(bytes);
            }
            size_t unknowns = 0;
            require(state.offset.size() == count + 1 && state.priors.size() == count,
                    "equation layout");
            for (size_t h = 0; h < count; ++h) {
                auto& t = s.random[h];
                auto& prior = state.priors[h];
                require(state.offset[h] == unknowns, "equation layout");
                unknowns += t.levels;
                if (t.vm != SIZE_MAX)
                    core::sparse::Factor::transfer(io, prior);
                if constexpr (std::is_same_v<IO, Reader>)
                    require(t.vm == SIZE_MAX || (prior.restore() && prior.size() == t.levels),
                            "relationship factor");
            }
            if constexpr (std::is_same_v<IO, Reader>) {
                const size_t w = s.blue_names.size(), k = m.variance.size(), f = m.free.size(),
                             p = qr.rank;
                require(state.offset.back() == unknowns && m.blup.size() == unknowns
                            && state.factor.restore() && state.factor.size() == unknowns + p,
                        "equation factor");
                require(w && w <= 16384 && k && p <= w && d.origin.size() == w + 1
                            && d.scale.size() == w + 1 && qr.order.size() == w
                            && qr.scales.size() == w && qr.rows.size() == p * w
                            && m.blue.size() == w && m.coefficients.size() == p
                            && m.upper.size() == p * p && m.free_information.size() == product(f, f)
                            && m.directions.size() == product(f, k) && m.ai.size() == product(k, k)
                            && s.variance_names.size() == k + s.explicit_scale && s.strata
                            && s.strata <= k && c.first.size() == count,
                        "inference dimensions");
                for (auto j : qr.order)
                    require(j < w, "pivot");
                size_t pos = 0;
                for (size_t j = 0; j < count; ++j) {
                    const auto& t = s.random[j];
                    if (t.shared) {
                        require(j && pos >= t.groups && t.groups == s.random[j - 1].groups,
                                "variance sharing");
                        pos -= t.groups;
                    }
                    require(c.first[j] == pos && t.groups && t.groups <= k, "component order");
                    pos += t.groups;
                }
                require(pos + s.strata == k, "component count");
                check_fields(s);
            }
            return;
        }
        if (structured) {
            auto& state = m.structured;
            auto& bs = state.blocks;
            size_t n = bs.size();
            double bytes = static_cast<double>(r.required_bytes);
            io(n,
               state.panels,
               state.rotation,
               state.start_likelihoods,
               state.boundary,
               bytes,
               r.relative_step);
            require(n && n <= count + 1 && !state.start_likelihoods.empty()
                        && state.start_likelihoods.size() <= 4,
                    "covariance block count");
            if constexpr (std::is_same_v<IO, Reader>) {
                bs.resize(n);
                require(bytes >= 0 && bytes < static_cast<double>(SIZE_MAX), "workspace size");
                r.required_bytes = static_cast<size_t>(bytes);
            }
            size_t first = 0, offset = 0;
            for (auto& b : bs) {
                io(b.kind,
                   b.name,
                   b.first,
                   b.offset,
                   b.width,
                   b.rank,
                   b.center,
                   b.spread,
                   b.matrix);
                require(b.kind == "idv" || b.kind == "diag" || b.kind == "us" || b.kind == "fa"
                            || b.kind == "rr" || b.kind == "corv" || b.kind == "corh"
                            || b.kind == "corgv" || b.kind == "corgh",
                        "unknown covariance structure");
                require(b.width && b.width <= 2048 && b.rank <= b.width && b.first == first
                            && b.offset == offset && b.matrix.size() == product(b.width, b.width)
                            && ((b.kind == "fa" || b.kind == "rr") == bool(b.rank))
                            && (b.width == 2 || (b.center == 0 && b.spread == 1)) && b.spread > 0,
                        "covariance block dimensions");
                if (&b != &bs.back())
                    first += b.width;
                offset += m::parameter_count(b);
            }
            require(first == count && offset == m.variance.size(), "covariance parameter count");
            size_t a = d.d.size(), rows = 0, words = 0;
            for (size_t width : state.panels) {
                require(width && width <= a - rows, "panel size");
                rows += width;
                words += product(width, width);
            }
            require(rows == a && a && words == m.precision.size(), "panel precision");
            if (!state.rotation.empty()) {
                size_t g =
                    static_cast<size_t>(std::sqrt(static_cast<double>(state.rotation.size())));
                require(g && product(g, g) == state.rotation.size() && g <= state.panels.size()
                            && product(g, state.panels.front()) <= a,
                        "kernel rotation");
            }
            for (size_t i : r.active)
                require(i < offset, "active parameter");
        }
        if constexpr (std::is_same_v<IO, Reader>) {
            bool spectral = r.route == m::Route::spectral;
            size_t p = qr.rank, a = d.d.size(), w = s.blue_names.size(), k = m.variance.size(),
                   f = m.free.size();
            require(w && w <= 16384 && a && k && p <= w && d.origin.size() == w + 1
                        && d.scale.size() == w + 1 && qr.order.size() == w && qr.scales.size() == w
                        && qr.rows.size() == p * w && m.blue.size() == w
                        && m.coefficients.size() == p && m.upper.size() == p * p
                        && m.dual.size() == a && m.projection.size() >= product(a, p)
                        && m.free_information.size() == product(f, f)
                        && m.directions.size() == product(f, k) && m.ai.size() == product(k, k)
                        && s.variance_names.size() == k + s.explicit_scale
                        && c.levels.size() == count && c.first.size() == count,
                    "inference dimensions");
            for (auto j : qr.order)
                require(j < w, "pivot");
            require(!extended || c.weights.size() == count, "random weights");
            size_t pos = 0;
            for (size_t j = 0; j < count; ++j) {
                auto& t = s.random[j];
                if (extended)
                    require(c.weights[j].size() == a, "random row count");
                if (t.shared) {
                    require(j && pos >= t.groups && t.groups == s.random[j - 1].groups,
                            "variance sharing");
                    pos -= t.groups;
                }
                if (structured) {
                    auto& bs = m.structured.blocks;
                    require(c.first[j] < bs.size() - 1, "block index");
                    auto& block = bs[c.first[j]];
                    require(j >= block.first && j < block.first + block.width
                                && t.keys == s.random[block.first].keys,
                            "covariance incidence");
                }
                require(t.levels && c.levels[j].size() == a && (structured || c.first[j] == pos)
                            && t.groups > 0 && t.groups <= k
                            && (t.vm == SIZE_MAX || t.K.size() == product(t.levels, t.levels)),
                        "incidence dimensions");
                for (auto l : c.levels[j])
                    require(l < t.levels, "incidence");
                pos += t.groups;
            }
            require(s.strata && s.strata <= k && (structured || pos + s.strata == k),
                    "component count");
            size_t b = c.representative.size();
            if (spectral || c.diagonal != SIZE_MAX)
                require(m.diagonal.size() >= a, "pivots");
            if (spectral)
                require(m.precision.size() >= product(a, a), "spectral dimensions");
            if (b) {
                require(c.base.size() == a && m.loading.size() >= a
                            && m.precision.size() >= product(b, b),
                        "loading dimensions");
                for (auto j : c.base)
                    require(j < b, "group index");
            }
            if (!structured && c.diagonal == SIZE_MAX && count)
                require(m.precision.size() >= product(a, a), "precision dimensions");
            check_fields(s);
        }
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        Writer io;
        bool extended = strata > 1 || !model.reduced.cells.weights.empty();
        bool structured = !model.structured.blocks.empty();
        bool equations = !model.equations.offset.empty();
        transfer(io, *this, extended || structured || equations, structured, equations);
        out.push_back({equations    ? 0x3458494du
                       : structured ? 0x3358494du
                       : extended   ? 0x3258494du
                                    : 0x3158494du,
                       std::move(io.w.bytes)});
        return N4M_OK;
    }
    n4m_status_t
    load_state(n4m_context_t* ctx, const Params&, const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1
            || (blocks[0].tag != 0x3158494d && blocks[0].tag != 0x3258494d
                && blocks[0].tag != 0x3358494d && blocks[0].tag != 0x3458494d))
            return N4M_ERR_CORRUPT_BUFFER;
        auto& b = blocks[0].bytes;
        Reader io{{b.data(), b.size()}};
        try {
            transfer(io,
                     *this,
                     blocks[0].tag != 0x3158494d,
                     blocks[0].tag == 0x3358494d,
                     blocks[0].tag == 0x3458494d);
            require(!io.r.remaining(), "trailing bytes");
            diagnostics();
        } catch (const std::exception& e) {
            set_error(ctx, e.what());
            return N4M_ERR_CORRUPT_BUFFER;
        }
        return N4M_OK;
    }
    n4m_status_t check_params(n4m_context_t* ctx, const Params& p) const override {
        return model.reml == p.get_bool("reml") ? N4M_OK : contradicts(ctx, "reml");
    }
};
}  // namespace
std::unique_ptr<Adapter> make_mixed_model(const MethodSpec&) {
    return std::make_unique<Mixed>();
}
}  // namespace n4m::estimator
