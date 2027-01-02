// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "core/common/spd.hpp"
#include "core/genomic/calls.hpp"
#include "core/mixed/formula.hpp"
#include "core/mixed/spline.hpp"
#include "generated_factories.hpp"
#include "state_io.hpp"

namespace n4m::estimator {
namespace labelled {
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

// The message is built only on failure: some checks run once per marker call.
template<class... Parts>
void require(bool ok, const Parts&... parts) {
    if (!ok) {
        std::ostringstream message;
        (message << ... << parts);
        throw std::invalid_argument(message.str());
    }
}
inline size_t product(size_t n, size_t p) {
    require(!p || n <= std::numeric_limits<int>::max() / p, "design or prediction grid too large");
    return n * p;
}
inline void col(Result& r, const string& name, const Vector& v) {
    if (!v.empty())
        r.set_double_matrix(name, v, static_cast<int64_t>(v.size()), 1);
}
inline void ids(Result& r, const string& name, const Codes& v) {
    r.set_int64_vector(name, {v.begin(), v.end()});
}
inline void square(Result& r, const string& name, const Vector& v, size_t n) {
    r.set_double_matrix(name, v, static_cast<int64_t>(n), static_cast<int64_t>(n));
}
inline Strings labels(const char* const* p, int64_t n) {
    Strings s;
    std::unordered_set<std::string_view> seen;
    for (int64_t i = 0; i < n; ++i) {
        require(p[i] && *p[i], "empty id");
        require(seen.insert(p[i]).second, "duplicate id ", p[i]);
        s.emplace_back(p[i]);
    }
    return s;
}
inline double value(const n4m_matrix_view_t& v, size_t i, size_t j = 0) {
    return static_cast<const double*>(
        v.data)[i * static_cast<size_t>(v.row_stride) + j * static_cast<size_t>(v.col_stride)];
}
struct Inputs {
    std::map<std::pair<int, string>, const Named*> entries;
    explicit Inputs(const FitInputs& in) {
        for (int64_t j = 0; j < in.n_named; ++j) {
            auto& v = in.named[j];
            require(entries.emplace(std::make_pair(v.kind, string(v.name)), &v).second,
                    "duplicate input ",
                    v.name);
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
        require(p->n_row_ids == 1 && p->matrix->rows == 1, "expected one ", key);
        return labels(p->row_ids, 1).front();
    }
    void finish() const {
        for (auto& kv : entries)
            if (kv.first.second.rfind(".data.", 0) != 0)
                throw std::invalid_argument("unused named input '" + kv.first.second + "'");
    }
};
struct Observations {
    Codes codes;
    const n4m_matrix_view_t* x = nullptr;
};
struct Field {
    Strings levels, columns;
    Map codes;
    Vector table, means, points;
    Vector knots;  // given for spl, used during the fit only
    size_t width = 1;
    double low = 0, high = 0;
    void index() {
        codes.clear();
        for (auto& l : levels)
            require(codes.emplace(l, codes.size()).second, "duplicate level ", l);
    }
    bool factor() const {
        return !levels.empty();
    }
    // Keep the distinct values of a covariate, the default points of a prediction.
    void observe(const Observations& obs) {
        if (!points.empty())
            return;
        std::set<double> seen;
        for (size_t i = 0; i < static_cast<size_t>(obs.x->rows); ++i)
            seen.insert(value(*obs.x, i));
        points.assign(seen.begin(), seen.end());
    }
    // The covariate behind the levels of dev(x), empty for other fields.
    string source(const string& key) const {
        return factor() && !points.empty() ? key.substr(4, key.size() - 5) : "";
    }
};
// The shortest usual writing of a number that gives it back.
inline string text(double x) {
    std::ostringstream out;
    out << std::setprecision(15) << x;
    if (std::stod(out.str()) != x) {
        out.str("");
        out << std::setprecision(17) << x;
    }
    return out.str();
}
// Points closer together than this part of the range count as one, as in the
// ASReml-R option spline.step.
constexpr double spline_step = 1e-4;
inline Vector distinct(Vector x) {
    std::sort(x.begin(), x.end());
    const double step = spline_step * (x.back() - x.front());
    Vector out{x.front()};
    for (double z : x)
        if (z - out.back() > step)
            out.push_back(z);
    return out;
}
// Level of x in dev(x), SIZE_MAX for a point that was not fitted.
inline size_t nearest(const Vector& points, double x) {
    const auto above = std::upper_bound(points.begin(), points.end(), x);
    const auto j = static_cast<size_t>(above - points.begin());
    const double step = spline_step * (points.back() - points.front());
    size_t best = j ? j - 1 : 0;
    if (j && j < points.size() && points[j] - x < x - points[j - 1])
        best = j;
    return std::abs(points[best] - x) <= step ? best : SIZE_MAX;
}
using Row = std::map<string, Vector>;
using Fields = std::map<string, Field>;
using Batch = std::map<string, Observations>;

inline void decode(const Named& v, Field& f, Observations& obs, bool training, bool extend) {
    auto& x = *v.matrix;
    if (v.kind == 1) {
        require(x.cols == 1 && v.n_row_ids && !v.n_column_ids,
                "expected one factor column for ",
                v.name);
        auto levels = labels(v.row_ids, v.n_row_ids);
        if (training) {
            f.levels = levels;
            f.index();
        }
        require(f.factor(), "expected numeric input ", v.name);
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
            require(j != SIZE_MAX, "unseen fixed level of ", v.name);
            obs.codes.push_back(j);
        }
    } else {
        require(!f.factor() && !v.n_row_ids && !v.n_column_ids,
                "expected factor or unlabelled numeric column ",
                v.name);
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
                require(std::isfinite(a), "missing covariate ", v.name);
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
// Add the ids of a relationship to the levels of its factor, which must all be
// present. Gives the level of each id.
inline Codes extend(const Named& v, Field& f) {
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
// Entries of an inverse relationship, as row, column and value.
inline m::Precision precision(const Named& v, Field& f) {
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
inline Row row_at(const Batch& b, const Fields& fields, size_t i) {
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
inline Codes selected(const Atom& a, const Field& f) {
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
// recomputes an orthogonal basis on the new batch. A spline keeps its knots in
// alpha.
struct Basis {
    string name, fn;
    size_t first = 0, width = 1;
    double power = 1, offset = 0;
    Vector weights, alpha, beta, scale;
    Codes keep;
    std::shared_ptr<const m::Spline> spline;
    Vector eval(const Row& row, const Field& f) const {
        const auto& v = row.at(name);
        if (!f.factor()) {
            double x = v[0];
            if (fn == "str")
                return {1., (x - offset) / power};
            if (fn == "pow")
                return {std::pow(x + offset, power)};
            if (fn == "spl")
                return spline->at(x);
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
            for (size_t j = 0; j < z.size(); ++j)
                z[j] *= scale.at(j);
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
    void prepare(const Atom& a, Field& f, const Observations& obs, bool full, Inputs& in) {
        name = a.name;
        fn = a.function;
        auto n = f.levels.size();
        if (fn == "and")
            fn = "";
        if (fn == "lin" || fn == "at" || fn == "C" || fn == "con" || fn == "mbf") {
            if (!n)
                a.error("requires a factor");
        } else if (fn == "pol" || fn == "leg" || fn == "pow" || fn == "grp" || fn == "spl") {
            if (n || (fn != "grp" && f.width != 1))
                a.error("requires numeric data with the appropriate width");
        } else if (!fn.empty())
            a.error("variance structure in fixed formula");
        if (fn == "lin")
            return;
        if (fn == "spl") {
            const double k = m::number(a.arg("k", "50"), a.column);
            if (k < 3 || k != std::floor(k))
                a.error("a spline needs 3 knots or more");
            f.observe(obs);
            if (const auto* v = in.take(2, "knot.points." + a.name)) {
                for (size_t i = 0; i < static_cast<size_t>(v->matrix->rows); ++i)
                    f.knots.push_back(value(*v->matrix, i));
                for (double z : f.knots)
                    require(std::isfinite(z), "nonfinite knot of ", a.name);
                f.knots = distinct(f.knots);
            }
            alpha = f.knots.empty() ? distinct(f.points) : f.knots;
            if (f.knots.empty() && static_cast<double>(alpha.size()) > k) {
                alpha.resize(static_cast<size_t>(k));
                for (size_t j = 0; j < alpha.size(); ++j)
                    alpha[j] = f.low + (f.high - f.low) * static_cast<double>(j) / (k - 1);
            }
            if (alpha.size() < 3)
                a.error("a spline needs 3 distinct values or more");
            width = alpha.size() - 2;
            require(width <= 2048, "too many knots");
            spline = std::make_shared<m::Spline>(alpha);
            return;
        }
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
            size_t count = static_cast<size_t>(obs.x->rows);
            f.observe(obs);
            // Both bases have the leading coefficients of the normalized Legendre
            // polynomials, so that a shared variance does not depend on the number of rows.
            double lead = 1;
            for (size_t j = 0; j < width + first; ++j) {
                const auto d = static_cast<double>(j);
                if (j && fn == "pol")
                    lead *= (2 * d - 1) / d;
                scale.push_back(std::sqrt(d + 0.5) * lead);
            }
            if (fn == "leg")
                return;
            Vector norm{std::sqrt(static_cast<double>(count))};
            Vector x(count), prev(count), cur(count, 1);
            for (size_t i = 0; i < count; ++i)
                x[i] = 2 * ((value(*obs.x, i) - f.low) / (f.high - f.low)) - 1;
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
struct FixedDesign {
    bool retains = false;
    Fields fields;
    std::set<string> fixed_keys;
    std::vector<Fixed> fixed;
    Strings blue_names;
    bool intercept = true;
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
                if (a.function == "spl" || !f.source(a.name).empty())
                    a.error("belongs to the random formula, beside the fixed covariate");
                auto rest = vars;
                rest.erase(a.label);
                if (a.diagonal || !a.structure.empty())
                    a.error("variance structure in fixed formula");
                bool full = need_full || !prior.count(rest);
                if (f.factor() && a.function.empty())
                    need_full = false;
                fixed_keys.insert(a.name);
                Basis b;
                b.prepare(a, f, batch.at(a.name), full, in);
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
};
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
void transfer_design(IO& io, State& s) {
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
               b.scale,
               b.keep);
            if constexpr (std::is_same_v<IO, Reader>)
                s.fixed_keys.insert(b.name);
        }
    }
}
template<class IO, class Fit>
void transfer_fit(IO& io, Fit& m) {
    auto& d = m.reduced;
    auto& qr = d.design;
    auto& c = d.cells;
    auto& r = m.report;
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
    }
}
// SIZE_MAX accepts any length.
inline const Named*
field(Inputs& in, int kind, const string& name, size_t n, bool required = true) {
    auto v = in.take(kind, name);
    if (!v)
        v = in.take(kind, ".data." + name);
    require(!required || v, "missing " + name);
    if (v)
        require(n == SIZE_MAX || static_cast<size_t>(v->matrix->rows) == n,
                "wrong length for " + name);
    return v;
}
inline Strings factor(Inputs& in, const string& key, size_t n, bool required = true) {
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
inline core::genomic::Calls calls(const n4m_matrix_view_t& x) {
    return {static_cast<size_t>(x.rows),
            static_cast<size_t>(x.cols),
            nullptr,
            nullptr,
            0,
            {static_cast<const double*>(x.data), x.row_stride, x.col_stride}};
}
}  // namespace labelled
}  // namespace n4m::estimator
