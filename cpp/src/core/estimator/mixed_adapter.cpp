// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

#include "core/common/spd.hpp"
#include "core/mixed/formula.hpp"
#include "generated_factories.hpp"
#include "state_io.hpp"

namespace n4m::estimator {
namespace {
namespace m = core::mixed;
using m::Atom;
using m::Formula;
using m::Strings;
using m::Vector;
using std::size_t;
using std::string;
using Codes = std::vector<size_t>;
using Named = n4m_named_input_v1_t;
using Map = std::map<string, size_t>;
using Result = n4m_method_result_t;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void require(bool ok, const string& msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
size_t product(size_t n, size_t p) {
    require(!p || n <= std::numeric_limits<int>::max() / p, "design or prediction grid too large");
    return n * p;
}
void col(Result& r, const string& name, const Vector& v) {
    if (!v.empty())
        r.set_double_matrix(name, v, static_cast<int64_t>(v.size()), 1);
}
void ids(Result& r, const string& name, const Codes& v) {
    r.set_int64_vector(name, {v.begin(), v.end()});
}
void square(Result& r, const string& name, const Vector& v, size_t n) {
    r.set_double_matrix(name, v, static_cast<int64_t>(n), static_cast<int64_t>(n));
}
Strings labels(const char* const* p, int64_t n) {
    Strings s;
    std::set<string> seen;
    for (int64_t i = 0; i < n; ++i) {
        require(p[i] && *p[i], "empty id");
        require(seen.insert(p[i]).second, "duplicate id " + string(p[i]));
        s.emplace_back(p[i]);
    }
    return s;
}
double value(const n4m_matrix_view_t& v, size_t i, size_t j = 0) {
    return static_cast<const double*>(
        v.data)[i * static_cast<size_t>(v.row_stride) + j * static_cast<size_t>(v.col_stride)];
}
struct Inputs {
    std::map<std::pair<int, string>, const Named*> entries;
    explicit Inputs(const FitInputs& in) {
        for (int64_t j = 0; j < in.n_named; ++j) {
            auto& v = in.named[j];
            require(entries.emplace(std::make_pair(v.kind, string(v.name)), &v).second,
                    "duplicate input " + string(v.name));
        }
    }
    const Named* take(int kind, const string& name) {
        auto it = entries.find({kind, name});
        if (it == entries.end())
            return nullptr;
        auto p = it->second;
        entries.erase(it);
        return p;
    }
    string option(const string& key) {
        auto p = take(1, "." + key);
        if (!p)
            return {};
        require(p->n_row_ids == 1 && p->matrix->rows == 1, "expected one " + key);
        return labels(p->row_ids, 1).front();
    }
    void finish() const {
        for (auto& kv : entries)
            if (kv.first.second.rfind(".data.", 0) != 0)
                throw std::invalid_argument("unused named input '" + kv.first.second + "'");
    }
};
struct Field {
    Strings levels, columns;
    Map codes;
    Vector table, means, points;
    size_t width = 1;
    double low = 0, high = 0;
    void index() {
        codes.clear();
        for (auto& l : levels)
            require(codes.emplace(l, codes.size()).second, "duplicate level " + l);
    }
    bool factor() const {
        return !levels.empty();
    }
};
struct Observations {
    Codes codes;
    const n4m_matrix_view_t* x = nullptr;
};
using Row = std::map<string, Vector>;
using Fields = std::map<string, Field>;
using Batch = std::map<string, Observations>;

void decode(const Named& v, Field& f, Observations& obs, bool training, bool extend) {
    auto& x = *v.matrix;
    if (v.kind == 1) {
        require(x.cols == 1 && v.n_row_ids && !v.n_column_ids,
                "expected one factor column for " + string(v.name));
        auto levels = labels(v.row_ids, v.n_row_ids);
        if (training) {
            f.levels = levels;
            f.index();
        }
        require(f.factor(), "expected numeric input " + string(v.name));
        Codes map;
        for (auto& l : levels) {
            if (!f.codes.count(l) && extend) {
                f.codes[l] = f.levels.size();
                f.levels.push_back(l);
            }
            map.push_back(f.codes.count(l) ? f.codes.at(l) : SIZE_MAX);
        }
        for (int64_t i = 0; i < x.rows; ++i) {
            auto c = static_cast<const int64_t*>(x.data)[i * x.row_stride];
            require(c >= 0 && c < v.n_row_ids, "invalid factor code");
            auto j = map[static_cast<size_t>(c)];
            require(j != SIZE_MAX, "unseen fixed level of " + string(v.name));
            obs.codes.push_back(j);
        }
    } else {
        require(!f.factor() && !v.n_row_ids && !v.n_column_ids,
                "expected factor or unlabelled numeric column " + string(v.name));
        obs.x = &x;
        if (training) {
            f.width = static_cast<size_t>(x.cols);
            f.means.resize(f.width);
            f.low = f.high = value(x, 0);
        }
        require(static_cast<size_t>(x.cols) == f.width, "wrong covariate width");
        for (size_t j = 0; j < f.width; ++j) {
            long double sum = 0;
            for (size_t i = 0; i < static_cast<size_t>(x.rows); ++i) {
                double a = value(x, i, j);
                require(std::isfinite(a), "missing covariate " + string(v.name));
                if (training) {
                    sum += static_cast<long double>(a);
                    f.low = std::min(f.low, a);
                    f.high = std::max(f.high, a);
                }
            }
            if (training)
                f.means[j] = static_cast<double>(sum / x.rows);
        }
    }
}
Row row_at(const Batch& b, const Fields& fields, size_t i) {
    Row row;
    for (auto& [key, v] : b) {
        auto& dst = row[key];
        if (v.x)
            for (size_t j = 0; j < fields.at(key).width; ++j)
                dst.push_back(value(*v.x, i, j));
        else
            dst.push_back(static_cast<double>(v.codes.at(i)));
    }
    return row;
}
void table(const Named& v, Field& f) {
    auto rows = labels(v.row_ids, v.n_row_ids);
    auto& x = *v.matrix;
    f.columns = labels(v.column_ids, v.n_column_ids);
    f.width = static_cast<size_t>(x.cols);
    Map map;
    for (auto& id : rows)
        map.emplace(id, map.size());
    for (auto& l : f.levels) {
        require(map.count(l), "missing table row " + l);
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
        require(rows.count(l) && cols.count(l),
                "missing kernel row or column " + l + " in " + v.name);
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
Codes selected(const Atom& a, const Field& f) {
    Codes out;
    for (auto& item : a.values("l")) {
        if (item.front() == '"' || item.front() == 39) {
            auto s = m::literal(item);
            if (!f.codes.count(s))
                a.error("unknown level " + s);
            out.push_back(f.codes.at(s));
        } else {
            double j = m::number(item);
            if (j < 1 || j > static_cast<double>(f.levels.size()) || j != std::floor(j))
                a.error("level index outside factor");
            out.push_back(static_cast<size_t>(j) - 1);
        }
    }
    if (out.empty()) {
        out.resize(f.levels.size());
        std::iota(out.begin(), out.end(), 0);
    }
    require(std::set<size_t>(out.begin(), out.end()).size() == out.size(), "duplicate at level");
    return out;
}
// Store the recurrence fitted to the training abscissae. Prediction never
// recomputes an orthogonal basis on the new batch.
struct Basis {
    string name, fn;
    size_t first = 0, width = 1;
    double power = 1, offset = 0;
    Vector weights, alpha, beta, norm;
    Codes keep;
    Vector eval(const Row& row, const Field& f) const {
        const auto& v = row.at(name);
        if (!f.factor()) {
            double x = v[0];
            if (fn == "pow")
                return {std::pow(x + offset, power)};
            if (fn != "pol" && fn != "leg")
                return v;
            x = 2 * ((x - f.low) / (f.high - f.low)) - 1;
            Vector z{1};
            for (size_t j = 1; j < width + first; ++j) {
                auto d = static_cast<double>(j);
                double prev = j > 1 ? z[j - 2] : 0;
                z.push_back(fn == "leg" ? ((2 * d - 1) * x * z[j - 1] - (d - 1) * prev) / d
                                        : (x - alpha.at(j - 1)) * z[j - 1] - beta.at(j - 1) * prev);
            }
            if (fn == "pol")
                for (size_t j = 1; j < z.size(); ++j)
                    z[j] /= norm.at(j);
            if (first)
                z.erase(z.begin());
            return z;
        }
        auto l = static_cast<size_t>(v[0]);
        if (fn == "lin")
            return {static_cast<double>(l + 1)};
        if (fn == "C")
            return {weights.at(l)};
        if (fn == "mbf") {
            Vector z;
            for (size_t j = 0; j < width; ++j)
                z.push_back(f.table.at(l * width + j));
            return z;
        }
        Vector z(width);
        if (fn == "at") {
            for (size_t j = 0; j < width; ++j)
                z[j] = keep.at(j) == l ? 1 : 0;
        } else if (fn == "con" && l == width)
            std::fill(z.begin(), z.end(), -1.);
        else if (l >= first && l - first < width)
            z[l - first] = 1;
        return z;
    }
    void prepare(const Atom& a, const Field& f, const Observations& obs, bool full, Inputs& in) {
        name = a.name;
        fn = a.function;
        auto n = f.levels.size();
        if (fn == "and")
            fn = "";
        if (fn == "lin" || fn == "at" || fn == "C" || fn == "con" || fn == "mbf") {
            if (!n)
                a.error("requires a factor");
        } else if (fn == "pol" || fn == "leg" || fn == "pow" || fn == "grp") {
            if (n || (fn != "grp" && f.width != 1))
                a.error("requires numeric data with the appropriate width");
        } else if (!fn.empty())
            a.error("variance structure in fixed formula");
        if (fn == "lin")
            return;
        if (fn == "mbf") {
            width = f.width;
            return;
        }
        if (fn == "C") {
            auto values = a.values("contr");
            if (values.size() == 1 && in.entries.count({2, values[0]})) {
                auto& v = *in.take(2, values[0])->matrix;
                require(v.cols == 1, "expected one contrast column");
                for (size_t i = 0; i < static_cast<size_t>(v.rows); ++i)
                    weights.push_back(value(v, i));
            } else
                for (auto& s : values)
                    weights.push_back(m::number(s, a.column));
            if (weights.size() != n)
                a.error("C needs one contrast weight per level");
        } else if (fn == "at") {
            keep = selected(a, f);
            width = keep.size();
        } else if (n) {
            first = fn == "con" || full ? 0 : 1;
            width = n - (fn == "con" ? 1 : first);
        } else if (fn == "pow") {
            power = m::number(a.arg("p"), a.column);
            offset = m::number(a.arg("offset", "0"), a.column);
        } else if (fn == "pol" || fn == "leg") {
            double t = m::number(a.arg("t", "1"), a.column);
            if (t != std::floor(t) || std::abs(t) > 32 || f.low == f.high)
                a.error("invalid polynomial degree or constant variable");
            first = t < 0 ? 1 : 0;
            width = static_cast<size_t>(std::abs(t)) + 1 - first;
            if (fn == "leg")
                return;
            size_t count = static_cast<size_t>(obs.x->rows);
            Vector x(count), prev(count), cur(count, 1);
            for (size_t i = 0; i < count; ++i)
                x[i] = 2 * ((value(*obs.x, i) - f.low) / (f.high - f.low)) - 1;
            norm.push_back(std::sqrt(static_cast<double>(count)));
            for (size_t j = 1; j < width + first; ++j) {
                double center = 0;
                for (size_t i = 0; i < count; ++i)
                    center += cur[i] * cur[i] * x[i];
                alpha.push_back(center / (norm.back() * norm.back()));
                beta.push_back(j > 1 ? std::pow(norm.back() / norm[j - 2], 2) : 0);
                double d = 0;
                for (size_t i = 0; i < count; ++i) {
                    prev[i] = (x[i] - alpha.back()) * cur[i] - beta.back() * prev[i];
                    d += prev[i] * prev[i];
                }
                if (d < 1e-26)
                    a.error("singular polynomial basis");
                norm.push_back(std::sqrt(d));
                cur.swap(prev);
            }
        } else {
            width = f.width;
            if (width != 1 && fn != "grp")
                a.error("use grp for grouped columns");
        }
    }
};
struct Fixed {
    std::vector<Basis> bases;
    double scale = 1;
    bool add = false;
};
struct Random {
    Strings keys;
    string source, name;
    size_t groups = 1, levels = 1, vm = SIZE_MAX, diag = SIZE_MAX;
    Codes codes, group, selected;
    Vector K;
    bool ide = false;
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
                groups};
    }
};
class Mixed final : public Adapter {
    Fields fields;
    std::set<string> fixed_keys;
    std::vector<Fixed> fixed;
    std::vector<Random> random;
    Strings variance_names, blue_names, blup_names;
    bool intercept = true, explicit_scale = false, retains = false;
    m::Result model;
    Result report;
    Vector design(const Row& row) const {
        Vector out;
        if (intercept)
            out.push_back(1);
        for (auto& term : fixed) {
            Vector x{term.scale};
            for (auto& basis : term.bases) {
                auto values = basis.eval(row, fields.at(basis.name));
                Vector y;
                y.reserve(product(values.size(), x.size()));
                for (double z : values)
                    for (double a : x)
                        y.push_back(z * a);
                x.swap(y);
            }
            if (term.add) {
                require(x.size() <= out.size(), "and has no matching predecessor");
                for (size_t j = 0; j < x.size(); ++j)
                    out[out.size() - x.size() + j] += x[j];
            } else
                out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    }
    void prepare_fixed(const Formula& formula, const Batch& batch, Inputs& in) {
        intercept = formula.intercept;
        if (intercept)
            blue_names.push_back("(Intercept)");
        bool need_full = !intercept;
        size_t last = 0;
        std::set<std::set<string>> prior;
        if (intercept)
            prior.insert(std::set<string>{});
        for (auto& term : formula.terms) {
            Fixed t;
            Strings labels{""};
            std::set<string> vars;
            for (auto& a : term)
                vars.insert(a.label);
            for (auto& a : term) {
                auto& f = fields.at(a.name);
                auto rest = vars;
                rest.erase(a.label);
                bool full = need_full || !prior.count(rest);
                if (f.factor() && a.function.empty())
                    need_full = false;
                fixed_keys.insert(a.name);
                Basis b;
                b.prepare(a, f, batch.at(a.name), full, in);
                if ((a.function == "pol" || a.function == "leg") && f.points.empty()) {
                    auto& x = *batch.at(a.name).x;
                    std::set<double> points;
                    for (int64_t i = 0; i < x.rows; ++i)
                        points.insert(value(x, static_cast<size_t>(i)));
                    f.points.assign(points.begin(), points.end());
                }
                if (a.function == "and") {
                    t.add = true;
                    t.scale = m::number(a.arg("t", "1"), a.column);
                }
                Strings next;
                require(product(labels.size(), b.width) <= 16384, "too many fixed columns");
                for (size_t j = 0; j < b.width; ++j) {
                    string suffix;
                    if (f.factor() && (b.fn.empty() || b.fn == "con" || b.fn == "at"))
                        suffix = "_" + f.levels[b.fn == "at" ? b.keep[j] : j + b.first];
                    else if (b.width > 1)
                        suffix = "_" + (f.columns.empty() ? std::to_string(j + 1) : f.columns[j]);
                    for (auto& l : labels)
                        next.push_back(l + (l.empty() ? "" : ":") + a.label + suffix);
                }
                labels.swap(next);
                t.bases.push_back(std::move(b));
            }
            if (t.add)
                require(last && last == labels.size(), "and needs matching preceding columns");
            else
                blue_names.insert(blue_names.end(), labels.begin(), labels.end());
            last = labels.size();
            prior.insert(vars);
            fixed.push_back(std::move(t));
        }
        require(!blue_names.empty(), "fixed formula has no columns");
    }
    void prepare_random(const Formula& formula, Inputs& in, Strings& initial) {
        std::map<string, string> sources;
        std::map<string, std::pair<const Named*, bool>> matrices;
        for (auto& term : formula.terms) {
            Random t;
            Strings init;
            string scale_name;
            size_t scales = 0;
            for (auto& a : term) {
                auto& f = fields.at(a.name);
                if (!f.factor())
                    a.error("random incidence requires a factor");
                auto fn = a.function;
                string label = a.name;
                if (fn == "vm") {
                    if (t.vm != SIZE_MAX)
                        a.error("two relationship structures in one term");
                    auto mode = m::literal(a.arg("singG", "NULL"));
                    if (mode != "NULL" && mode != "PD" && mode != "PSD" && mode != "ND"
                        && mode != "NSD")
                        a.error("unknown singG");
                    t.source = m::literal(a.arg("source", a.name));
                    sources[a.name] = t.source;
                    if (!matrices.count(t.source)) {
                        auto v = in.take(4, t.source);
                        bool inverse = !v;
                        if (inverse)
                            v = in.take(4, ".inverse." + t.source);
                        if (!v)
                            a.error("missing kernel " + t.source);
                        matrices[t.source] = {v, inverse};
                    }
                    auto [v, inverse] = matrices.at(t.source);
                    t.K = kernel(*v, f, inverse, true);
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
                    if (t.diag != SIZE_MAX)
                        a.error("multiple variance groups in a product are not identifiable");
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
                t.keys.push_back(a.name);
            }
            if (t.vm != SIZE_MAX && term.size() > 1 && scales == 0)
                term.front().error("use vm(f,K):idv(g) for one free scale");
            if (t.ide && term.size() != 1)
                term.front().error("ide must accompany a single vm term");
            if (!init.empty() && init.size() != t.groups)
                term.front().error("wrong init length");
            for (size_t g = 0; g < t.groups; ++g) {
                string name = t.name;
                if (t.diag != SIZE_MAX) {
                    auto& key = t.keys[t.diag];
                    auto& l = fields.at(key).levels[t.selected[g]];
                    if (term[t.diag].function == "at") {
                        size_t pos = 0;
                        for (size_t j = 0; j < t.diag; ++j)
                            pos = name.find(':', pos) + 1;
                        name.replace(pos, key.size(), "at(" + key + ", " + l + ")");
                    } else
                        name += "!" + key + "_" + l;
                }
                if (!scale_name.empty())
                    name += "!" + scale_name;
                variance_names.push_back(name);
                initial.push_back(init.empty() ? "NA" : init[g]);
            }
            random.push_back(std::move(t));
        }
        for (auto& t : random) {
            t.layout(fields, 1000000);
            if (t.vm != SIZE_MAX)
                require(t.K.size()
                            == product(fields.at(t.keys[t.vm]).levels.size(),
                                       fields.at(t.keys[t.vm]).levels.size()),
                        "inconsistent relationship levels");
            if (t.vm != SIZE_MAX && t.keys.size() > 1) {
                size_t n = fields.at(t.keys[t.vm]).levels.size(), stride = 1;
                for (size_t j = t.vm + 1; j < t.keys.size(); ++j)
                    stride *= fields.at(t.keys[j]).levels.size();
                Vector block(product(t.levels, t.levels));
                for (size_t i = 0; i < t.levels; ++i) {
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
    void diagnostics() {
        auto& r = model.report;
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
            variance.push_back(1);
            se.push_back(missing);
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
        require(ef.terms.size() == 1 && ef.terms[0].size() == 1,
                "residual must be ~ units, ~ id(units) or ~ idv(units)");
        auto& e = ef.terms[0][0];
        explicit_scale = e.function == "idv";
        if (e.name != "units" || (!e.function.empty() && e.function != "id" && !explicit_scale))
            e.error(
                "residual recognised, not available yet, use ~ units (methods/write_mixed_model.html#coverage)");
        auto y = raw.Y;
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
        for (auto formula : {&ff, &rf})
            for (auto& term : formula->terms)
                for (auto& a : term) {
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
        prepare_random(rf, in, initial);
        prepare_fixed(ff, batch, in);
        in.finish();
        // The univariate sigma table lists the fitted residual component
        // before the fixed scale (ASReml-R 4.2, section 4.7).
        if (explicit_scale)
            variance_names.push_back("units!units");
        variance_names.push_back("units!R");
        initial.push_back(e.arg("init", "NA"));
        Vector x, yv;
        x.reserve(product(n, blue_names.size()));
        Codes entity(n);
        for (size_t i = 0; i < n; ++i) {
            auto row = row_at(batch, fields, i);
            auto z = design(row);
            x.insert(x.end(), z.begin(), z.end());
            yv.push_back(value(*y, i));
            for (auto& t : random)
                t.codes.push_back(t.code(row, fields));
        }
        m::Data data{n,
                     blue_names.size(),
                     1,
                     {x.data(), static_cast<int64_t>(blue_names.size()), 1},
                     yv.data(),
                     entity.data(),
                     raw.sample_weight,
                     {}};
        for (auto& t : random)
            data.terms.push_back(t.view());
        m::Options options;
        options.reml = p.get_bool("reml");
        options.max_iterations = static_cast<size_t>(p.get_int("max_iter"));
        m::Constraints c{p.get_doubles("lower"),
                         p.get_doubles("upper"),
                         p.get_doubles("equations"),
                         p.get_doubles("rhs"),
                         p.get_doubles("start")};
        auto k = initial.size();
        for (auto& v : {&c.lower, &c.upper, &c.start})
            require(v->empty() || v->size() == k, "wrong variance vector length");
        require(c.equations.size() == k * c.rhs.size(), "one equation row per rhs");
        for (size_t j = 0; j < k; ++j) {
            auto s = initial[j];
            if (s == "NA")
                continue;
            if (c.start.empty())
                c.start.assign(k, 1);
            bool fix = s.rfind("F=", 0) == 0;
            if (fix || s.rfind("P=", 0) == 0)
                s = s.substr(2);
            c.start[j] = m::number(s);
            if (fix) {
                if (c.lower.empty())
                    c.lower.assign(k, 0);
                if (c.upper.empty())
                    c.upper.assign(k, std::numeric_limits<double>::infinity());
                c.lower[j] = c.upper[j] = c.start[j];
            }
        }
        if (!c.lower.empty() || !c.upper.empty() || !c.start.empty() || !c.rhs.empty())
            options.constraints = &c;
        auto st = m::fit(data, options, model);
        if (st != N4M_OK) {
            auto& r = model.report;
            static const char* messages[] = {"failed",
                                             "invalid data, weights, constraints or start",
                                             "no residual degrees of freedom",
                                             "no response variation",
                                             "invalid kernel",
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
        for (auto& t : random)
            Codes().swap(t.codes);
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
                d.gradient.push_back(0);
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
                        "unknown or repeated classify name " + key);
                keys.push_back(key);
            }
            require(!keys.empty() && classify.back() != ':',
                    "expected classify = factor or factor:factor");
            rows = 1;
        }
        for (auto& [key, v] : q) {
            bool classified = std::find(keys.begin(), keys.end(), key) != keys.end();
            bool fixed_key = fixed_keys.count(key);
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
                    require(classified, "levels supplied outside classify for " + key);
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
        data.entities = model.reduced.d.size();
        std::vector<Vector> kernels(random.size());
        std::vector<Codes> groups(random.size());
        std::vector<std::map<Codes, size_t>> extra(random.size());
        std::vector<bool> used(random.size(), true);
        for (size_t j = 0; j < random.size(); ++j) {
            auto& term = random[j];
            auto v = term.view();
            for (auto& key : term.keys)
                if (key == "units" || (!classify.empty() && !grid.count(key)))
                    used[j] = false;
            if (used[j] && term.vm != SIZE_MAX) {
                auto& f = q.at(term.keys[term.vm]);
                auto* supplied = term.source.empty() ? nullptr : in.take(4, term.source);
                if (term.source.empty())
                    require(f.levels.size() == fields.at(term.keys[term.vm]).levels.size(),
                            "unseen level in mbf requires a table entry");
                size_t n = f.levels.size();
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
                            if (t.vm != SIZE_MAX) {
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
                            point.random.push_back({j, l});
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
        bool joint = differences || !classify.empty();
        if (joint)
            require(product(rows, rows) <= 16000000, "joint covariance too large");
        m::Inference joint_result;
        if (joint) {
            auto st = m::contrast(data, model, targets, {}, joint_result);
            if (st != N4M_OK) {
                set_error(ctx, "prediction covariance failed");
                return st;
            }
        }
        for (size_t i = 0; i < rows; ++i) {
            m::Inference single;
            if (!joint)
                require(m::contrast(data, model, {targets[i]}, {}, single) == N4M_OK,
                        "prediction failed");
            auto& e = joint ? joint_result.means : single.means;
            auto j = joint ? i : 0;
            means.push_back(e.value[j]);
            errors.push_back(e.se[j]);
            pev.push_back(e.covariance[j * e.value.size() + j]);
            status.push_back(e.estimable[j] ? "Estimable" : "Aliased");
            auto genetic = targets[i];
            genetic.fixed.assign(data.columns, 0);
            require(m::contrast(data, model, {genetic}, {}, single) == N4M_OK,
                    "reliability calculation failed");
            reliability.push_back(single.means.reliability[0]);
        }
        col(r, "mean", means);
        col(r, "std_error", errors);
        col(r, "pev", pev);
        col(r, "reliability", reliability);
        r.set_string_vector("status", status);
        if (joint) {
            auto& cov = joint_result.means.covariance;
            Vector sed(cov.size()), diff(cov.size());
            for (size_t i = 0; i < rows; ++i)
                sed[i * rows + i] = missing;
            double total = 0;
            size_t count = 0;
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < i; ++j) {
                    double d = means[i] - means[j],
                           s = std::sqrt(std::max(0., pev[i] + pev[j] - 2 * cov[i * rows + j]));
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
    // Save the reduced inference factors and dictionaries. No response,
    // plot rows or optimizer replay are needed at load time.
    struct Writer {
        n4m_state_writer_t w;
        void item(double v) {
            n4m_state_write_f64(&w, v);
        }
        void item(size_t v) {
            n4m_state_write_i64(&w, v == SIZE_MAX ? -1 : static_cast<int64_t>(v));
        }
        void item(bool v) {
            item(static_cast<size_t>(v));
        }
        void item(const string& s) {
            item(s.size());
            w.bytes.insert(w.bytes.end(), s.begin(), s.end());
        }
        template<class T>
        void item(const std::vector<T>& values) {
            item(values.size());
            for (auto& x : values)
                item(x);
        }
        template<class... Ts>
        void operator()(const Ts&... args) {
            (item(args), ...);
        }
    };
    struct Reader {
        n4m_state_reader_t r;
        void item(double& v) {
            require(n4m_state_read_f64(&r, &v), "short real");
        }
        void item(size_t& v) {
            uint64_t n = 0;
            require(r.take(n) && (n <= INT32_MAX || n == UINT64_MAX), "invalid index");
            v = static_cast<size_t>(n);
        }
        void item(bool& v) {
            size_t n;
            item(n);
            require(n <= 1, "invalid flag");
            v = n != 0;
        }
        void item(string& s) {
            size_t n;
            item(n);
            require(n <= r.remaining(), "short label");
            s.assign(reinterpret_cast<const char*>(r.data + r.pos), n);
            r.pos += n;
            require(s.find('\0') == string::npos, "NUL in label");
        }
        template<class T>
        void item(std::vector<T>& values) {
            size_t n;
            item(n);
            require(n <= r.remaining() / 8, "short array");
            values.resize(n);
            for (auto& v : values)
                item(v);
        }
        template<class... Ts>
        void operator()(Ts&... args) {
            (item(args), ...);
        }
    };
    template<class IO, class State>
    static void transfer(IO& io, State& s) {
        auto& m = s.model;
        auto& d = m.reduced;
        auto& c = d.cells;
        auto& qr = d.design;
        auto& r = m.report;
        io(s.intercept, s.explicit_scale, s.variance_names, s.blue_names, s.blup_names);
        size_t count = s.fields.size();
        io(count);
        require(count <= 4096, "field count");
        if constexpr (std::is_same_v<IO, Reader>) {
            for (size_t j = 0; j < count; ++j) {
                string key;
                io(key);
                auto& f = s.fields[key];
                io(f.levels, f.columns, f.table, f.means, f.points, f.width, f.low, f.high);
                f.index();
                if (!f.table.empty())
                    s.retains = true;
            }
        } else
            for (auto& [key, f] : s.fields)
                io(key, f.levels, f.columns, f.table, f.means, f.points, f.width, f.low, f.high);
        count = s.fixed.size();
        io(count);
        require(count <= 2048, "term count");
        if constexpr (std::is_same_v<IO, Reader>)
            s.fixed.resize(count);
        for (auto& t : s.fixed) {
            size_t n = t.bases.size();
            io(t.add, t.scale, n);
            require(n && n <= 64, "basis count");
            if constexpr (std::is_same_v<IO, Reader>)
                t.bases.resize(n);
            for (auto& b : t.bases) {
                io(b.name,
                   b.fn,
                   b.first,
                   b.width,
                   b.power,
                   b.offset,
                   b.weights,
                   b.alpha,
                   b.beta,
                   b.norm,
                   b.keep);
                if constexpr (std::is_same_v<IO, Reader>)
                    s.fixed_keys.insert(b.name);
            }
        }
        count = s.random.size();
        io(count);
        require(count <= 2048, "random term count");
        if constexpr (std::is_same_v<IO, Reader>)
            s.random.resize(count);
        for (auto& t : s.random) {
            io(t.keys, t.name, t.source, t.groups, t.vm, t.diag, t.selected, t.K, t.ide);
            if constexpr (std::is_same_v<IO, Reader>) {
                require(!t.keys.empty() && (t.diag == SIZE_MAX || t.diag < t.keys.size())
                            && (t.vm == SIZE_MAX || t.vm < t.keys.size()),
                        "random structure");
                if (t.vm != SIZE_MAX)
                    s.retains = true;
                t.layout(s.fields, s.blup_names.size());
            }
        }
        io(m.likelihood,
           m.variance,
           m.score,
           m.ai,
           m.free_information,
           m.blue,
           m.blup,
           m.free,
           m.precision,
           m.diagonal,
           m.projection,
           m.upper,
           m.dual,
           m.coefficients,
           m.loading,
           m.directions,
           m.reml,
           m.parameters);
        io(d.n, d.intercept, d.d, d.origin, d.scale, d.constant, d.response_scale);
        io(qr.rank, qr.tolerance, qr.order, qr.scales, qr.rows);
        io(c.levels, c.first, c.base, c.representative, c.diagonal);
        io(r.iterations, r.projected_score, r.condition, r.dropped, r.aliases, r.active, r.history);
        bool spectral = r.route == m::Route::spectral;
        io(spectral);
        if constexpr (std::is_same_v<IO, Reader>) {
            r.status = N4M_OK;
            r.rank = qr.rank;
            r.route = spectral ? m::Route::spectral : m::Route::general;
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
            size_t pos = 0;
            for (size_t j = 0; j < count; ++j) {
                auto& t = s.random[j];
                require(t.levels && c.levels[j].size() == a && c.first[j] == pos && t.groups > 0
                            && t.groups <= k
                            && (t.vm == SIZE_MAX || t.K.size() == product(t.levels, t.levels)),
                        "incidence dimensions");
                for (auto l : c.levels[j])
                    require(l < t.levels, "incidence");
                pos += t.groups;
            }
            require(pos + 1 == k, "component count");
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
            if (c.diagonal == SIZE_MAX && count)
                require(m.precision.size() >= product(a, a), "precision dimensions");
            for (auto& [key, v] : s.fields)
                require(v.width && v.width <= 16384 && (v.factor() || v.means.size() == v.width)
                            && (v.points.empty() || (v.width == 1 && !v.factor())),
                        "field width");
            for (auto& t : s.fixed)
                for (auto& x : t.bases)
                    require(s.fields.count(x.name) && x.width <= w && x.first <= 1,
                            "fixed dimensions");
        }
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        Writer io;
        transfer(io, *this);
        out.push_back({0x3158494d, std::move(io.w.bytes)});
        return N4M_OK;
    }
    n4m_status_t
    load_state(n4m_context_t* ctx, const Params&, const std::vector<StateBlock>& blocks) override {
        if (blocks.size() != 1 || blocks[0].tag != 0x3158494d)
            return N4M_ERR_CORRUPT_BUFFER;
        auto& b = blocks[0].bytes;
        Reader io{{b.data(), b.size()}};
        try {
            transfer(io, *this);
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
