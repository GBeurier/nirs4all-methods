// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "structured.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "core/common/linalg.h"
#include "core/common/rank_qr.hpp"
#include "core/common/spd.hpp"

namespace n4m::core::mixed {
namespace {
using Codes = std::vector<size_t>;
constexpr double eps = std::numeric_limits<double>::epsilon();
double real(size_t n) {
    return static_cast<double>(n);
}
int64_t dim(size_t n) {
    return static_cast<int64_t>(n);
}
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
void check(n4m_status_t s) {
    if (s != N4M_OK)
        throw s;
}
size_t packed(size_t i, size_t j) {
    if (j > i)
        std::swap(i, j);
    return i * (i + 1) / 2 + j;
}
size_t correlations(const Structure& b) {
    if (b.kind == "corv" || b.kind == "corh")
        return 1;
    if (b.kind == "corgv" || b.kind == "corgh")
        return b.width * (b.width - 1) / 2;
    return 0;
}
bool heterogeneous(const Structure& b) {
    return b.kind == "corh" || b.kind == "corgh";
}
size_t specific(const Structure& b) {
    return b.kind == "fa" ? b.width : 0;
}
size_t rho(const Structure& b, size_t i, size_t j) {
    return b.offset + (correlations(b) == 1 ? 0 : packed(i - 1, j));
}

// Jacobian rows are indexed by the lower triangle. No plots-by-plots
// derivative matrices are formed, even for an unstructured block.
Vector matrix(const Structure& b, const Vector& v, Vector* derivatives = nullptr) {
    const size_t n = b.width, k = parameter_count(b), a = b.offset, nc = correlations(b);
    Vector out(n * n);
    if (derivatives)
        derivatives->assign(n * (n + 1) / 2 * k, 0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double x = 0;
            auto add = [&](size_t l, double z) {
                if (derivatives)
                    (*derivatives)[packed(i, j) * k + l - a] += z;
            };
            if (b.kind == "us") {
                // For str, condition the columns and transform the covariance
                // by congruence, including its score and information.
                if (b.center != 0 || b.spread != 1) {
                    const double t[2][2] = {{1, b.center}, {0, b.spread}};
                    for (size_t h = 0; h < 2; ++h)
                        for (size_t l = 0; l < 2; ++l) {
                            auto u = a + packed(h, l);
                            double w = t[i][h] * t[j][l];
                            x += w * v[u];
                            add(u, w);
                        }
                } else {
                    size_t u = a + packed(i, j);
                    x = v[u];
                    add(u, 1);
                }
            } else if (b.rank) {
                if (i == j && specific(b)) {
                    x = v[a + i];
                    add(a + i, 1);
                }
                for (size_t l = 0; l < b.rank; ++l) {
                    size_t h = a + specific(b) + l * n;
                    x += v[h + i] * v[h + j];
                    add(h + i, v[h + j]);
                    add(h + j, v[h + i]);
                }
            } else if (nc) {
                size_t l = a + nc + (heterogeneous(b) ? i : 0);
                size_t h = a + nc + (heterogeneous(b) ? j : 0);
                if (i == j) {
                    x = v[l];
                    add(l, 1);
                } else {
                    size_t r = rho(b, i, j);
                    double sd = std::sqrt(v[l]) * std::sqrt(v[h]);
                    x = v[r] * sd;
                    add(r, sd);
                    if (l == h)
                        add(l, v[r]);
                    else if (sd > 0) {
                        add(l, .5 * x / v[l]);
                        add(h, .5 * x / v[h]);
                    }
                }
            } else if (i == j) {
                size_t l = a + (b.kind == "diag" ? i : 0);
                x = v[l];
                add(l, 1);
            }
            out[i * n + j] = out[j * n + i] = x;
        }
    return out;
}

void rotate(const Vector& u, Vector& x, size_t width, bool transpose) {
    if (u.empty())
        return;
    size_t g = u.size() / static_cast<size_t>(std::sqrt(real(u.size())));
    Vector y(g * width);
    for (size_t i = 0; i < g; ++i)
        for (size_t j = 0; j < g; ++j) {
            double f = u[transpose ? j * g + i : i * g + j];
            for (size_t l = 0; l < width; ++l)
                y[i * width + l] += f * x[j * width + l];
        }
    std::copy(y.begin(), y.end(), x.begin());
}
}  // namespace

size_t parameter_count(const Structure& b) {
    size_t n = b.width;
    if (b.kind == "us")
        return n * (n + 1) / 2;
    if (b.kind == "diag")
        return n;
    if (b.rank)
        return n * b.rank + specific(b);
    return correlations(b) + (heterogeneous(b) ? n : 1);
}

Vector covariance_matrix(const Structure& b, const Vector& v) {
    Structure raw = b;
    raw.center = 0;
    raw.spread = 1;
    return matrix(raw, v);
}

Vector rotated_loadings(const Structure& b, const Vector& v) {
    size_t n = b.width, k = b.rank;
    const auto* l = v.data() + b.offset + specific(b);
    Vector gram(k * k), d(k), out(k * n);
    for (size_t i = 0; i < k; ++i)
        for (size_t j = 0; j < k; ++j)
            gram[i * k + j] = std::inner_product(l + i * n, l + (i + 1) * n, l + j * n, 0.);
    check(spd::eigen(gram.data(), k, d.data()));
    Codes order(k);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return d[i] > d[j];
    });
    for (size_t j = 0; j < k; ++j) {
        size_t lead = 0;
        for (size_t i = 0; i < n; ++i) {
            for (size_t h = 0; h < k; ++h)
                out[i * k + j] += l[h * n + i] * gram[h * k + order[j]];
            if (std::abs(out[i * k + j]) > std::abs(out[lead * k + j]))
                lead = i;
        }
        if (out[lead * k + j] < 0)
            for (size_t i = 0; i < n; ++i)
                out[i * k + j] *= -1;
    }
    return out;
}

double effect_covariance(const Data& data,
                         const Result& fit,
                         size_t term,
                         size_t level,
                         size_t other,
                         size_t other_level) {
    auto& cells = fit.reduced.cells;
    if (cells.first[term] != cells.first[other])
        return 0;
    auto& b = fit.structured.blocks[cells.first[term]];
    auto& t = data.terms[b.first];
    double k =
        t.type == Covariance::vm ? at(t.kernel, level, other_level) : double(level == other_level);
    return k * b.matrix[(term - b.first) * b.width + other - b.first];
}

Vector block_multiply(const Result& fit, const Vector& x) {
    auto& state = fit.structured;
    Vector v = x, y(x.size());
    rotate(state.rotation, v, state.panels.front(), true);
    size_t row = 0, pos = 0;
    for (size_t n : state.panels) {
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j) {
                double a = fit.precision[pos + i * n + j];
                y[row + i] += a * v[row + j];
                if (i != j)
                    y[row + j] += a * v[row + i];
            }
        row += n;
        pos += n * n;
    }
    rotate(state.rotation, y, state.panels.front(), false);
    return y;
}

namespace {
struct Evaluation {
    Vector x, score, ai, z, qr, beta, projection, inv;
    long double likelihood = 0;
};
struct Component {
    Vector cov, jac;
};
class Solver {
    const Data& data;
    const Options& options;
    Result& out;
    StructuredState& state;
    Reduction& red;
    Report& report;
    PanelRows rows;
    size_t m = 0, p = 0, k = 0, df = 0;
    double s2 = 1;
    Vector eigenvalues, units, lower, upper, start;
    std::vector<Structure> blocks;
    std::vector<Codes> nonzero;
    // Spread of the traits that each level of a block covers. Variances are
    // searched in these units.
    std::vector<Vector> sizes;
    bool custom = false, multiple = false;
    void layout();
    void parameters(const Constraints&);
    bool unrestricted_loadings(const Structure& b) const {
        for (size_t j = 0; j < b.rank * b.width; ++j) {
            const size_t i = b.offset + specific(b) + j;
            if (std::isfinite(lower[i]) || std::isfinite(upper[i]))
                return false;
        }
        return true;
    }
    void project(Vector&) const;
    bool evaluate(const Vector&, Evaluation&, bool original = false) const;
    bool optimize(Vector, Evaluation&, Report&) const;
    void search(Evaluation&);
    void finish(Evaluation&);
    void convert(Vector&, bool to_raw) const;
    Vector step(const Evaluation&, const Vector&) const;

public:
    Solver(const Data& d, const Options& opt, Result& r)
        : data(d),
          options(opt),
          out(r),
          state(r.structured),
          red(r.reduced),
          report(r.report),
          blocks(state.blocks) {
    }
    void run(const Constraints&);
};

void Solver::layout() {
    report.reason = Reason::input;
    const size_t traits = data.residual ? 1 : blocks.back().width;
    auto status = reduce_panels(data, traits, red, rows, options.square_bytes);
    if (status == N4M_ERR_OUT_OF_MEMORY) {
        report.required_bytes = rows.workspace;
        report.reason = Reason::memory;
    }
    check(status);
    p = red.design.rank;
    df = red.n - (options.reml ? p : 0);
    m = red.y.size();
    k = blocks.back().offset + parameter_count(blocks.back());
    s2 = red.response_scale * red.response_scale;
    report.rank = p;
    report.dropped = red.dropped;
    report.route = Route::general;
    report.aliases.assign(red.design.order.begin() + dim(p), red.design.order.end());
    nonzero.resize(m);
    for (size_t h = 0; h + 1 < blocks.size(); ++h) {
        auto& b = blocks[h];
        for (size_t j = 0; j < b.width; ++j) {
            red.cells.first.push_back(h);
            for (size_t i = 0; i < rows.between; ++i)
                if (red.cells.weights[b.first + j][i] != 0)
                    nonzero[i].push_back(b.first + j);
        }
    }
    for (size_t h = 0; h < blocks.size(); ++h) {
        auto& b = blocks[h];
        sizes.emplace_back(b.width, 1.);
        if (traits == 1)
            continue;
        for (size_t j = 0; j < b.width; ++j) {
            if (h + 1 == blocks.size()) {
                sizes[h][j] = rows.spread[j];
                continue;
            }
            double sum = 0, count = 0;
            for (size_t i = 0; i < rows.between; ++i)
                if (red.cells.weights[b.first + j][i] != 0) {
                    sum += 1 / (rows.spread[rows.trait[i]] * rows.spread[rows.trait[i]]);
                    ++count;
                }
            if (count)
                sizes[h][j] = std::sqrt(count / sum);
        }
    }
    size_t rotate_groups = 0;
    auto& panels = state.panels;
    auto& cells = red.cells;
    // A single identity product is block diagonal even with lost cells.
    // Equal incidence profiles also commute with a rotation of the shared K.
    if (rows.between) {
        auto& ids = cells.levels.front();
        for (size_t i = 0; i < rows.between;) {
            size_t j = i + 1;
            while (j < rows.between && ids[j] == ids[i])
                ++j;
            panels.push_back(j - i);
            i = j;
        }
        auto& term = data.terms.front();
        bool single = blocks.size() == 2;
        if (!single)
            panels = {rows.between};
        else if (term.type == Covariance::vm) {
            const size_t g = panels.size(), w = panels.front();
            bool balanced = true;
            for (auto n : panels)
                balanced &= n == w;
            for (size_t i = w; i < rows.between && balanced; ++i) {
                balanced = rows.trait[i] == rows.trait[i % w]
                           && i - rows.plot[i] == i % w - rows.plot[i % w];
                for (auto& col : cells.weights)
                    balanced &= col[i] == col[i % w];
            }
            if (!balanced)
                panels = {rows.between};
            else {
                rotate_groups = g;
            }
        }
    }
    for (size_t i = rows.between; i < m;) {
        size_t j = i + 1;
        while (j < m && rows.plot[j] == i)
            ++j;
        panels.push_back(j - i);
        i = j;
    }
    long double squares = 0;
    for (auto n : panels)
        squares += real(n) * real(n);
    long double words =
        4 * squares + real(m) * (8 * real(p) + 4 * real(k) + 10 + 3 * real(data.terms.size()))
        + real(k) * real(k) * 24 + real(rotate_groups) * real(rotate_groups) * 3
        + real(data.plots) * (real(data.columns) + real(data.terms.size()) * 2 + 10);
    for (auto& t : data.terms)
        if (t.type == Covariance::vm)
            words += real(t.levels) * real(t.levels);
    for (auto& b : blocks) {
        const double n = real(b.width);
        words += 2 * n * n + n * (n + 1) * .5 * real(parameter_count(b));
    }
    const auto bytes = words * sizeof(double) + static_cast<long double>(rows.workspace);
    report.required_bytes =
        bytes >= static_cast<long double>(SIZE_MAX) ? SIZE_MAX : static_cast<size_t>(bytes);
    if (report.required_bytes >= SIZE_MAX || report.required_bytes > options.square_bytes) {
        report.reason = Reason::memory;
        throw N4M_ERR_OUT_OF_MEMORY;
    }
    if (rotate_groups) {
        const size_t g = rotate_groups, w = panels.front();
        auto& term = data.terms.front();
        auto& ids = cells.levels.front();
        auto& u = state.rotation;
        u.resize(g * g);
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j < g; ++j)
                u[i * g + j] = at(term.kernel, ids[i * w], ids[j * w]);
        eigenvalues.resize(g);
        check(spd::eigen(u.data(), g, eigenvalues.data()));
        rotate(u, red.x, w * p, true);
        rotate(u, red.y, w, true);
    }
}

bool Solver::evaluate(const Vector& x, Evaluation& point, bool original) const {
    const auto& spec = original ? state.blocks : blocks;
    Vector v = x;
    if (!original)
        for (size_t j = 0; j < k; ++j)
            v[j] *= units[j];
    std::vector<Component> terms(spec.size());
    for (size_t h = 0; h < spec.size(); ++h) {
        auto& b = spec[h];
        auto& t = terms[h];
        t.cov = matrix(b, v, &t.jac);
        if (original)
            t.cov = b.matrix;
        for (double& z : t.cov)
            z /= s2;
        for (size_t j = 0; j < t.jac.size(); ++j)
            t.jac[j] *= (original ? 1. : units[b.offset + j % parameter_count(b)]) / s2;
    }
    point.x = x;
    point.score.assign(k, 0.);
    point.qr = red.x;
    point.z = red.y;
    auto& inv = point.inv;
    auto& qr = point.qr;
    auto& z = point.z;
    auto& proj = point.projection;
    auto& panels = state.panels;
    size_t size = 0;
    for (size_t n : panels)
        size += n * n;
    inv.resize(size);
    const auto& cells = red.cells;
    const auto& residual = spec.back();
    auto residual_size = [&](size_t t) {
        return rows.spread.size() > 1 ? rows.spread[t] : 1.;
    };
    auto entries = [&](size_t i, size_t j, size_t panel, auto action) {
        if (rows.plot[i] == rows.plot[j])
            action(spec.size() - 1,
                   rows.trait[i],
                   rows.trait[j],
                   1. / (residual_size(rows.trait[i]) * residual_size(rows.trait[j])));
        for (auto u : nonzero[i])
            for (auto w : nonzero[j]) {
                size_t h = cells.first[u];
                if (cells.first[w] != h)
                    continue;
                const size_t base = spec[h].first;
                auto& term = data.terms[base];
                auto& ids = cells.levels[base];
                double a = term.type != Covariance::vm ? double(ids[i] == ids[j])
                           : eigenvalues.empty()       ? at(term.kernel, ids[i], ids[j])
                                                       : eigenvalues[panel];
                if (a)
                    action(h, u - base, w - base, a * cells.weights[u][i] * cells.weights[w][j]);
            }
    };
    long double logdet = -red.log_weight;
    size_t base = 0, pos = 0, panel = 0;
    for (auto n : panels) {
        double* l = inv.data() + pos;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j) {
                double value = 0;
                entries(
                    base + i, base + j, panel, [&](size_t h, size_t a, size_t b, double factor) {
                        value += factor * terms[h].cov[a * spec[h].width + b];
                    });
                l[i * n + j] = value;
            }
        if (spd::factor(l, n, n) != n)
            return false;
        logdet += spd::logdet(l, n, n);
        if (p)
            spd::solve(l, n, n, qr.data() + base * p, p, p, false);
        spd::solve(l, n, n, z.data() + base, 1, 1, false);
        pos += n * n;
        base += n;
        ++panel;
    }
    // Discarded orthogonal contrasts have zero design and response.
    // They contribute their determinant and inverse trace, also under ML.
    for (auto& pattern : rows.patterns) {
        const auto& ids = pattern.traits;
        const size_t n = ids.size();
        Vector l(n * n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j)
                l[i * n + j] = terms.back().cov[ids[i] * residual.width + ids[j]]
                               / (residual_size(ids[i]) * residual_size(ids[j]));
        if (spd::factor(l.data(), n, n) != n)
            return false;
        if (!pattern.omitted)
            continue;
        logdet += real(pattern.omitted) * spd::logdet(l.data(), n, n);
        check(spd::inverse(l.data(), n, n));
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j) {
                size_t width = parameter_count(residual);
                auto* d = terms.back().jac.data() + packed(ids[i], ids[j]) * width;
                for (size_t h = 0; h < width; ++h)
                    point.score[residual.offset + h] -=
                        (i == j ? .5 : 1.) * real(pattern.omitted) * l[i * n + j] * d[h]
                        / (residual_size(ids[i]) * residual_size(ids[j]));
            }
    }
    Vector tau(p);
    proj.assign(m * p, 0.);
    if (p) {
        check(n4m_householder_qr(qr.data(), dim(m), dim(p), tau.data()));
        check(n4m_apply_qt(qr.data(), dim(m), dim(p), tau.data(), z.data()));
        point.beta.resize(p);
        check(n4m_back_solve_R(qr.data(), dim(m), dim(p), z.data(), point.beta.data()));
        std::fill_n(z.data(), p, 0.);
        for (size_t j = 0; j < p; ++j) {
            proj[j * p + j] = 1;
            if (options.reml)
                logdet += 2 * std::log(std::abs(qr[j * p + j]));
        }
        check(n4m_apply_q_block(qr.data(), dim(m), dim(p), tau.data(), proj.data(), dim(p)));
        check(n4m_apply_q(qr.data(), dim(m), dim(p), tau.data(), z.data()));
    }
    point.likelihood = -.5L
                       * (real(df) * std::log(2 * std::acos(-1.) * s2) + logdet + dot(z, z)
                          + (options.reml ? 2 * red.log_design : 0));
    if (!std::isfinite(point.likelihood))
        return false;
    pos = base = 0;
    for (auto n : panels) {
        double* l = inv.data() + pos;
        spd::solve(l, n, n, z.data() + base, 1, 1, true);
        if (p)
            spd::solve(l, n, n, proj.data() + base * p, p, p, true);
        pos += n * n;
        base += n;
    }
    Vector f(m * k);
    pos = base = panel = 0;
    for (auto n : panels) {
        auto* l = inv.data() + pos;
        for (size_t i = base; i < base + n; ++i)
            for (size_t j = base; j <= i; ++j)
                entries(i, j, panel, [&](size_t h, size_t a, size_t b, double factor) {
                    size_t offset = spec[h].offset, width = parameter_count(spec[h]);
                    auto* d = terms[h].jac.data() + packed(a, b) * width;
                    for (size_t u = 0; u < width; ++u)
                        if (d[u]) {
                            double w = factor * d[u];
                            f[i * k + offset + u] += w * z[j];
                            if (i != j)
                                f[j * k + offset + u] += w * z[i];
                        }
                });
        spd::solve(l, n, n, f.data() + base * k, k, k, false);
        check(spd::inverse(l, n, n));
        for (size_t i = base; i < base + n; ++i)
            for (size_t j = base; j <= i; ++j) {
                double r = z[i] * z[j] - l[(i - base) * n + j - base];
                if (options.reml)
                    for (size_t u = 0; u < p; ++u)
                        r += proj[i * p + u] * proj[j * p + u];
                entries(i, j, panel, [&](size_t h, size_t a, size_t b, double factor) {
                    size_t offset = spec[h].offset, width = parameter_count(spec[h]);
                    auto* d = terms[h].jac.data() + packed(a, b) * width;
                    double w = (i == j ? .5 : 1.) * factor * r;
                    for (size_t u = 0; u < width; ++u)
                        point.score[offset + u] += w * d[u];
                });
            }
        pos += n * n;
        base += n;
        ++panel;
    }
    if (p) {
        Vector column(m);
        for (size_t h = 0; h < k; ++h) {
            for (size_t i = 0; i < m; ++i)
                column[i] = f[i * k + h];
            check(n4m_apply_qt(qr.data(), dim(m), dim(p), tau.data(), column.data()));
            for (size_t i = p; i < m; ++i)
                f[i * k + h] = column[i];
        }
    }
    point.ai.assign(k * k, 0.);
    for (size_t i = p; i < m; ++i)
        for (size_t j = 0; j < k; ++j)
            for (size_t l = 0; l <= j; ++l)
                point.ai[j * k + l] += .5 * f[i * k + j] * f[i * k + l];
    for (size_t j = 0; j < k; ++j)
        for (size_t l = 0; l < j; ++l)
            point.ai[l * k + j] = point.ai[j * k + l];
    return true;
}

// Map only the optimizer's coordinates. The final pass differentiates the
// actual table (including correlation and raw slope parameters).
void Solver::convert(Vector& v, bool to_raw) const {
    for (size_t h = 0; h < blocks.size(); ++h) {
        auto& b = blocks[h];
        auto& raw = state.blocks[h];
        size_t a = b.offset, n = b.width;
        if (raw.kind == "corgh" && b.kind == "us") {
            auto g = matrix(to_raw ? b : raw, v);
            for (size_t i = 0; i < n; ++i) {
                if (to_raw)
                    v[a + correlations(raw) + i] = g[i * n + i];
                for (size_t j = 0; j <= i; ++j) {
                    if (!to_raw)
                        v[a + packed(i, j)] = g[i * n + j];
                    else if (i != j) {
                        double den = std::sqrt(g[i * n + i] * g[j * n + j]);
                        v[rho(raw, i, j)] = den > 0 ? g[i * n + j] / den : 0;
                    }
                }
            }
        }
        if (raw.center != b.center || raw.spread != b.spread) {
            Structure t = raw;
            if (to_raw) {
                t.center = -raw.center / raw.spread;
                t.spread = 1. / raw.spread;
            }
            auto g = matrix(t, v);
            v[a] = g[0];
            v[a + 1] = g[1];
            v[a + 2] = g[3];
        }
    }
}

void Solver::parameters(const Constraints& c) {
    if (!c.equations.empty())
        throw std::invalid_argument("linear ties unavailable for structured covariance");
    units.assign(k, s2);
    lower.assign(k, -INFINITY);
    upper.assign(k, INFINITY);
    start.assign(k, 0.);
    custom = !c.lower.empty() || !c.upper.empty();
    for (size_t h = 0; h < blocks.size(); ++h) {
        auto& b = blocks[h];
        const size_t a = b.offset, n = b.width;
        if (!custom) {
            if (b.kind == "corgh")
                b.kind = "us";
            b.center = 0;
            b.spread = 1;
        }
        double unit = s2;
        if (h + 1 < blocks.size()) {
            auto& t = data.terms[b.first];
            if (t.type == Covariance::vm) {
                double trace = 0;
                for (size_t i = 0; i < t.levels; ++i)
                    trace += at(t.kernel, i, i);
                unit *= real(t.levels) / trace;
            }
        }
        size_t nc = correlations(b);
        const auto& q = sizes[h];
        for (size_t j = 0; j < parameter_count(b); ++j) {
            size_t l = a + j;
            // Loadings and level variances follow the order of the levels.
            const size_t level = b.rank ? j % n : j >= nc && j - nc < n ? j - nc : 0;
            units[l] = unit * q[level] * q[level];
            if (j < nc) {
                units[l] = 1;
                lower[l] = -1 / real(n - 1);
                upper[l] = 1;
                if (nc > 1)
                    lower[l] = -1;
            } else if (b.rank && j >= specific(b)) {
                units[l] = std::sqrt(units[l]);
            } else if (b.kind != "us") {
                lower[l] = 0;
                start[l] = .5;
            }
        }
        if (b.kind == "us")
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j <= i; ++j)
                    units[a + packed(i, j)] = unit * q[i] * q[j] / (i == j ? 1. : std::sqrt(2.));
                start[a + packed(i, i)] = .5;
            }
        if (b.rank) {
            multiple = true;
            // Leading directions of the residualized trial cross-products
            // supply a deterministic start, including mixed signs.
            Vector sample(n * n), sums(n), diag(n), d(n);
            auto& cells = red.cells;
            for (size_t i = 0; i < rows.between; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    double w = cells.weights[b.first + j][i];
                    sums[j] += w * red.y[i];
                    diag[j] += w * w;
                }
                if (i + 1 == rows.between
                    || cells.levels[b.first][i] != cells.levels[b.first][i + 1]) {
                    for (size_t j = 0; j < n; ++j)
                        sums[j] = diag[j] ? sums[j] / diag[j] / q[j] : 0.;
                    for (size_t j = 0; j < n; ++j)
                        for (size_t l = 0; l < n; ++l)
                            sample[j * n + l] += sums[j] * sums[l];
                    std::fill(sums.begin(), sums.end(), 0.);
                    std::fill(diag.begin(), diag.end(), 0.);
                }
            }
            check(spd::eigen(sample.data(), n, d.data()));
            Codes order(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
                return d[i] > d[j];
            });
            for (size_t l = 0; l < b.rank; ++l)
                for (size_t i = 0; i < n; ++i)
                    start[a + specific(b) + l * n + i] =
                        sample[i * n + order[l]] * std::sqrt(.4 * real(n) / real(b.rank));
        }
    }
    if (!custom && c.start.empty())
        return;
    Vector raw = start;
    for (size_t i = 0; i < k; ++i)
        raw[i] *= units[i];
    convert(raw, true);
    for (size_t i = 0; i < k; ++i) {
        if (!c.lower.empty())
            lower[i] = std::max(lower[i], c.lower[i] / units[i]);
        if (!c.upper.empty())
            upper[i] = std::min(upper[i], c.upper[i] / units[i]);
        if (!(lower[i] <= upper[i]))
            throw std::invalid_argument("inconsistent covariance bounds");
        if (lower[i] == upper[i])
            raw[i] = lower[i] * units[i];
        if (!c.start.empty() && !std::isnan(c.start[i]))
            raw[i] = c.start[i];
    }
    convert(raw, false);
    for (size_t i = 0; i < k; ++i) {
        start[i] = raw[i] / units[i];
        if (!std::isfinite(start[i]))
            throw std::invalid_argument("non-finite covariance start");
        if (c.start.empty())
            start[i] = std::clamp(start[i], lower[i], upper[i]);
    }
    // With fixed entries a projection onto the intersection can stall
    // at an indefinite matrix. Validate the user input independently.
    for (auto& b : blocks) {
        if (b.kind != "us" && !correlations(b))
            continue;
        auto g = matrix(b, raw);
        for (double z : g)
            if (!std::isfinite(z))
                throw std::invalid_argument("invalid covariance start for " + b.name);
        Vector d(b.width);
        check(spd::eigen(g.data(), b.width, d.data()));
        auto range = std::minmax_element(d.begin(), d.end());
        if (*range.first < -128 * eps * real(b.width) * std::abs(*range.second))
            throw std::invalid_argument("indefinite covariance start for " + b.name);
    }
    Vector feasible = start;
    project(feasible);
    for (size_t i = 0; i < k; ++i)
        if (std::abs(feasible[i] - start[i]) > 1e-10 * std::max(1., std::abs(start[i])))
            throw std::invalid_argument("indefinite covariance or infeasible start at parameter "
                                        + std::to_string(i + 1));
}

// Euclidean projection in Frobenius coordinates for a *search step*.
// Dykstra's corrections enforce unit diagonal for correlation matrices.
// Input matrices are checked separately and never repaired.
void Solver::project(Vector& x) const {
    for (auto& b : blocks) {
        size_t a = b.offset, n = b.width, count = parameter_count(b), nc = correlations(b);
        bool us = b.kind == "us";
        for (size_t j = (us ? count : (nc > 1 ? nc : 0)); j < count; ++j)
            x[a + j] = std::clamp(x[a + j], lower[a + j], upper[a + j]);
        if (!us && nc <= 1)
            continue;
        Vector g(n * n), d(n), correction(n * n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j) {
                double z = us       ? x[a + packed(i, j)] / (i == j ? 1. : std::sqrt(2.))
                           : i == j ? 1.
                                    : x[rho(b, i, j)];
                g[i * n + j] = g[j * n + i] = z;
            }
        for (size_t it = 0; it < 300; ++it) {
            auto old = g;
            for (size_t i = 0; i < n * n; ++i)
                g[i] -= correction[i];
            auto u = g;
            check(spd::eigen(u.data(), n, d.data()));
            std::fill(correction.begin(), correction.end(), 0.);
            for (size_t l = 0; l < n; ++l)
                if (d[l] < 0)
                    for (size_t i = 0; i < n; ++i)
                        for (size_t j = 0; j < n; ++j)
                            correction[i * n + j] -= u[i * n + l] * u[j * n + l] * d[l];
            double diff = 0;
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j <= i; ++j) {
                    size_t ij = i * n + j;
                    double z = g[ij] + correction[ij];
                    if (i == j && !us)
                        z = 1;
                    else {
                        size_t l = us ? a + packed(i, j) : rho(b, i, j);
                        double w = us && i != j ? std::sqrt(2.) : 1.;
                        x[l] = std::clamp(z * w, lower[l], upper[l]);
                        z = x[l] / w;
                    }
                    diff = std::max(diff, std::abs(old[ij] - z));
                    g[ij] = g[j * n + i] = z;
                }
            if ((us && !custom) || diff < 2e-14)
                break;
            if (it == 299)
                throw std::invalid_argument("infeasible or ill-conditioned covariance bounds");
        }
    }
}

// Solve the small, cone-constrained AI quadratic. The fast path is an
// unconstrained solve. Otherwise solve by alternating directions.
// A singular information matrix still gives an ascent direction.
Vector Solver::step(const Evaluation& pt, const Vector& metric) const {
    auto h = metric;
    double bound = 0;
    for (size_t i = 0; i < k; ++i) {
        double sum = 0;
        for (size_t j = 0; j < k; ++j)
            sum += std::abs(h[i * k + j]);
        bound = std::max(bound, sum);
    }
    if (!bound)
        bound = real(df);
    Vector v = pt.score;
    if (spd::factor(h.data(), k, k) == k) {
        for (bool tr : {false, true})
            spd::solve(h.data(), k, k, v.data(), 1, 1, tr);
        bool finite = true;
        for (size_t j = 0; j < k; ++j) {
            v[j] += pt.x[j];
            finite &= std::isfinite(v[j]) && std::abs(v[j]) < 1e6;
        }
        if (finite) {
            auto w = v;
            project(w);
            bool inside = true;
            for (size_t j = 0; j < k; ++j)
                inside &= std::abs(v[j] - w[j]) < 1e-12;
            if (inside)
                return w;
        }
    }
    // For a unit diagonal, the feasible step needs two projections.
    // Avoid nesting a second dual loop by using accelerated gradient.
    if (std::any_of(blocks.begin(), blocks.end(), [](auto& b) {
            return correlations(b) > 1;
        })) {
        v = pt.x;
        Vector y = v, tmp(k);
        double accel = 1;
        for (size_t iter = 0; iter < 250; ++iter) {
            for (size_t i = 0; i < k; ++i) {
                double a = pt.score[i];
                for (size_t j = 0; j < k; ++j)
                    a -= metric[i * k + j] * (y[j] - pt.x[j]);
                tmp[i] = y[i] + a / bound;
            }
            project(tmp);
            double move = 0, restart = 0;
            for (size_t i = 0; i < k; ++i) {
                restart += (y[i] - tmp[i]) * (tmp[i] - v[i]);
                move = std::max(move, std::abs(tmp[i] - y[i]));
            }
            if (move < 2e-12)
                return tmp;
            double next = restart > 0 ? 1. : .5 * (1 + std::sqrt(1 + 4 * accel * accel));
            for (size_t j = 0; j < k; ++j)
                y[j] = tmp[j] + (next == 1 ? 0 : (accel - 1) / next) * (tmp[j] - v[j]);
            accel = next;
            v.swap(tmp);
        }
        return v;
    }
    // Split the quadratic solve from the cone constraint. The positive
    // shift belongs only to the ADMM subproblem and cancels at consensus.
    // Balance primal and dual residuals for near-singular information.
    v = pt.x;
    Vector dual(k), z(k), previous(k);
    double penalty = bound * .01;
    bool refactor = true;
    for (size_t iter = 0; iter < 750; ++iter) {
        if (refactor) {
            h = metric;
            for (size_t i = 0; i < k; ++i)
                h[i * k + i] += penalty;
            if (spd::factor(h.data(), k, k) != k)
                break;
            refactor = false;
        }
        for (size_t i = 0; i < k; ++i)
            z[i] = pt.score[i] + penalty * (v[i] - pt.x[i] - dual[i]);
        for (bool tr : {false, true})
            spd::solve(h.data(), k, k, z.data(), 1, 1, tr);
        previous = v;
        for (size_t i = 0; i < k; ++i) {
            z[i] = 1.5 * (z[i] + pt.x[i]) - .5 * previous[i];
            v[i] = z[i] + dual[i];
        }
        project(v);
        double primal = 0, change = 0;
        for (size_t i = 0; i < k; ++i) {
            dual[i] += z[i] - v[i];
            primal = std::max(primal, std::abs(z[i] - v[i]));
            change = std::max(change, std::abs(previous[i] - v[i]));
        }
        if (std::max(primal, change) < 2e-12)
            break;
        if (iter % 10 == 9 && penalty > bound * .0001 && penalty < bound * .5
            && (change > 5 * primal || primal > 5 * change)) {
            double factor = change > primal ? .5 : 2.;
            penalty *= factor;
            for (auto& u : dual)
                u /= factor;
            refactor = true;
        }
    }
    return v;
}

bool Solver::optimize(Vector x, Evaluation& pt, Report& r) const {
    if (!evaluate(x, pt)) {
        r.reason = Reason::factor;
        return false;
    }
    r.history.push_back(static_cast<double>(pt.likelihood));
    Vector metric = pt.ai;
    size_t settled = 0;
    bool full = false;
    for (size_t it = 0;; ++it) {
        r.iterations = it;
        auto y = pt.x;
        for (size_t i = 0; i < k; ++i)
            y[i] += pt.score[i] / real(df);
        project(y);
        r.projected_score = 0;
        for (size_t j = 0; j < k; ++j)
            r.projected_score = std::max(
                r.projected_score, std::abs(y[j] - pt.x[j]) * std::max(1., std::abs(pt.x[j])));
        if (r.projected_score < 1e-8 && r.relative_step < 1e-6)
            return true;
        // Traits in very different units leave rounding above the usual
        // test. Stop once whole second-order steps no longer move.
        settled = r.projected_score < 1e-6 && full && r.relative_step < 1e-8 ? settled + 1 : 0;
        if (settled == 3)
            return true;
        if (it >= options.max_iterations) {
            r.reason = Reason::budget;
            return false;
        }
        bool accepted = false;
        for (int pass = 0; pass < 3 && !accepted; ++pass) {
            auto next = pass == 2 ? y : step(pt, pass == 0 ? metric : pt.ai);
            Vector delta(k);
            for (size_t j = 0; j < k; ++j)
                delta[j] = next[j] - pt.x[j];
            if (dot(delta, pt.score) <= 0)
                continue;
            for (int cut = 0; cut < 40; ++cut) {
                double alpha = std::ldexp(1., -cut);
                for (size_t j = 0; j < k; ++j)
                    x[j] = pt.x[j] + alpha * delta[j];
                Evaluation trial;
                if (!evaluate(x, trial)) {
                    ++r.cuts;
                    continue;
                }
                double gain = static_cast<double>(trial.likelihood - pt.likelihood);
                if (std::abs(gain) < 128 * eps * real(red.n))
                    gain = .5 * alpha * (dot(delta, pt.score) + dot(delta, trial.score));
                if (!(gain > 0)) {
                    ++r.cuts;
                    continue;
                }
                r.relative_step = 0;
                Vector change(k), image(k);
                for (size_t i = 0; i < k; ++i) {
                    r.relative_step =
                        std::max(r.relative_step,
                                 alpha * std::abs(delta[i]) / std::max(1., std::abs(pt.x[i])));
                    change[i] = pt.score[i] - trial.score[i];
                    for (size_t j = 0; j < k; ++j)
                        image[i] += metric[i * k + j] * delta[j];
                }
                // Refresh with AI away from a solution. Secant corrections
                // capture curvature missing from AI for nonlinear loadings.
                double sy = dot(delta, change), shs = dot(delta, image);
                if (it < 2 || (!multiple && it % 16 == 3 && correlations(blocks.front()) <= 1)
                    || pass || sy <= 0 || shs <= 0)
                    metric = trial.ai;
                else
                    for (size_t i = 0; i < k; ++i)
                        for (size_t j = 0; j < k; ++j)
                            metric[i * k + j] +=
                                change[i] * change[j] / (alpha * sy) - image[i] * image[j] / shs;
                pt = std::move(trial);
                r.history.push_back(static_cast<double>(pt.likelihood));
                accepted = true;
                full = cut == 0 && pass < 2;
                break;
            }
        }
        if (!accepted) {
            // No second-order or gradient step gains anything measurable.
            if (r.projected_score < 1e-6) {
                r.relative_step = 0;
                return true;
            }
            r.reason = Reason::line_search;
            return false;
        }
    }
}

// Orthogonal column rotations give a triangular identification for the
// parameter table. The principal axes are reported separately.
void triangularize(const Structure& b, Vector& v) {
    double* l = v.data() + b.offset + specific(b);
    size_t n = b.width;
    for (size_t h = 0; h < b.rank; ++h) {
        for (size_t j = h + 1; j < b.rank; ++j) {
            double x = l[h * n + h], y = l[j * n + h], r = std::hypot(x, y);
            if (!r)
                continue;
            for (size_t i = 0; i < n; ++i) {
                double a = l[h * n + i], z = l[j * n + i];
                l[h * n + i] = (x * a + y * z) / r;
                l[j * n + i] = (x * z - y * a) / r;
            }
            l[j * n + h] = 0;
        }
        if (l[h * n + h] < 0)
            for (size_t i = 0; i < n; ++i)
                l[h * n + i] *= -1;
    }
}

void Solver::finish(Evaluation& pt) {
    auto v = pt.x;
    std::vector<bool> fixed(k);
    for (size_t i = 0; i < k; ++i) {
        v[i] *= units[i];
        fixed[i] = lower[i] == upper[i];
        if (!fixed[i] && (pt.x[i] <= lower[i] + 1e-10 || pt.x[i] >= upper[i] - 1e-10)) {
            report.active.push_back(i);
            state.boundary = true;
        }
    }
    auto conditioned = v;
    convert(v, true);
    for (size_t h = 0; h < state.blocks.size(); ++h) {
        auto& b = state.blocks[h];
        if (b.rank && unrestricted_loadings(b)) {
            triangularize(b, v);
            for (size_t i = 1; i < b.rank; ++i)
                for (size_t j = 0; j < i; ++j)
                    fixed[b.offset + specific(b) + i * b.width + j] = true;
        }
        // Preserve the conditioned covariance exactly. At a remote
        // origin the raw intercept variance can lose all small digits.
        b.matrix = (b.center != 0 || b.spread != 1) ? matrix(blocks[h], conditioned) : matrix(b, v);
        auto u = b.matrix;
        for (size_t i = 0; i < b.width; ++i)
            for (size_t j = 0; j < b.width; ++j)
                u[i * b.width + j] /= sizes[h][i] * sizes[h][j];
        Vector d(b.width);
        check(spd::eigen(u.data(), b.width, d.data()));
        auto range = std::minmax_element(d.begin(), d.end());
        double tolerance = 1e-10 * std::max(s2, *range.second);
        if (*range.first < -tolerance)
            throw std::invalid_argument("indefinite fitted covariance");
        if (!b.rank && *range.first <= tolerance)
            state.boundary = true;
    }
    Vector scaled_info = pt.ai;
    if (!evaluate(v, pt, true))
        throw N4M_ERR_NUMERICAL_FAILURE;
    out.variance = v;
    out.score = pt.score;
    out.ai = pt.ai;
    out.likelihood = static_cast<double>(pt.likelihood);
    out.reml = options.reml;
    for (size_t i = 0; i < k; ++i)
        if (!fixed[i]) {
            ++out.parameters;
            if (std::find(report.active.begin(), report.active.end(), i) != report.active.end())
                continue;
            out.free.push_back(i);
            out.directions.resize(out.free.size() * k);
            out.directions[(out.free.size() - 1) * k + i] = 1;
        }
    for (auto i : out.free)
        for (auto j : out.free)
            out.free_information.push_back(pt.ai[i * k + j]);
    if (!custom && blocks.size() == 2
        && (state.blocks.front().center != 0 || state.blocks.front().spread != 1)) {
        // Differentiate the inverse congruence in the well-conditioned
        // basis instead of inverting the raw, nearly singular AI.
        out.directions.clear();
        out.free_information.clear();
        for (auto i : out.free) {
            Vector dir(k);
            dir[i] = units[i];
            convert(dir, true);
            out.directions.insert(out.directions.end(), dir.begin(), dir.end());
            for (auto j : out.free)
                out.free_information.push_back(scaled_info[i * k + j]);
        }
    }
    // Conditioning of the free AI in parameter-standardized units.
    const size_t f = out.free.size();
    if (f) {
        Vector info = out.free_information, d(f), scale(f);
        for (size_t i = 0; i < f; ++i)
            scale[i] = info[i * f + i] > 0 ? 1 / std::sqrt(info[i * f + i]) : 0.;
        for (size_t i = 0; i < f; ++i)
            for (size_t j = 0; j < f; ++j)
                info[i * f + j] *= scale[i] * scale[j];
        check(spd::eigen(info.data(), f, d.data()));
        auto range = std::minmax_element(d.begin(), d.end());
        report.condition = *range.first > eps * real(f) * *range.second
                               ? *range.second / *range.first
                               : std::numeric_limits<double>::infinity();
    }
    out.upper.assign(p * p, 0.);
    out.coefficients.resize(p);
    out.blue.resize(data.columns);
    long double shift = red.origin.back();
    for (size_t j = 0; j < p; ++j) {
        std::copy_n(pt.qr.data() + j * p + j, p - j, out.upper.data() + j * p + j);
        size_t h = red.design.order[j];
        out.coefficients[j] = red.offset[j] + red.response_scale * pt.beta[j];
        out.blue[h] = out.coefficients[j] / red.scale[h];
        shift -= static_cast<long double>(out.blue[h]) * red.origin[h];
    }
    if (red.intercept < data.columns)
        out.blue[red.intercept] += static_cast<double>(shift) / red.constant;
    rotate(state.rotation, pt.z, state.panels.front(), false);
    rotate(state.rotation, pt.projection, state.panels.front() * p, false);
    out.projection = std::move(pt.projection);
    out.precision = std::move(pt.inv);
    out.dual = std::move(pt.z);
    for (double& z : out.dual)
        z /= red.response_scale;
    auto& cells = red.cells;
    for (size_t h = 0; h + 1 < state.blocks.size(); ++h) {
        auto& b = state.blocks[h];
        auto& term = data.terms[b.first];
        size_t n = term.levels;
        Vector sums(n * b.width);
        for (size_t j = 0; j < b.width; ++j)
            for (size_t i = 0; i < rows.between; ++i)
                sums[j * n + cells.levels[b.first][i]] +=
                    out.dual[i] * cells.weights[b.first + j][i];
        size_t first = out.blup.size();
        for (size_t j = 0; j < b.width; ++j)
            for (size_t l = 0; l < n; ++l) {
                double value = 0;
                for (size_t a = 0; a < b.width; ++a) {
                    double z = sums[a * n + l];
                    if (term.type == Covariance::vm) {
                        z = 0;
                        for (size_t i = 0; i < n; ++i)
                            z += at(term.kernel, l, i) * sums[a * n + i];
                    }
                    value += b.matrix[j * b.width + a] * z;
                }
                out.blup.push_back(value);
            }
        if (b.center != 0 || b.spread != 1)
            for (size_t i = 0; i < n; ++i) {
                out.blup[first + n + i] /= b.spread;
                out.blup[first + i] -= b.center * out.blup[first + n + i];
            }
    }
    report.reason = Reason::none;
    report.status = N4M_OK;
}

// The same fixed space with one trait per column, if it has such a basis.
// Traits in unequal units are then only a matter of column scaling. Empty
// when effects are shared by the traits.
Vector separate_traits(const Data& data, size_t traits) {
    const size_t p = data.columns;
    Codes rows;
    for (size_t i = 0; i < data.plots; ++i)
        if (!std::isnan(data.y[i]))
            rows.push_back(i);
    auto rank = [&](size_t trait, RankQR& out) {
        Vector x;
        for (auto i : rows)
            if (trait == traits || i % traits == trait)
                for (size_t j = 0; j < p; ++j)
                    x.push_back(at(data.x, i, j));
        if (!x.empty())
            check(rank_qr(x.data(), x.size() / p, p, rows.size(), nullptr, out));
        return out.rank;
    };
    RankQR full;
    std::vector<RankQR> parts(traits);
    size_t width = 0;
    for (size_t t = 0; t < traits; ++t)
        width += rank(t, parts[t]);
    if (!width || width != rank(traits, full))
        return {};
    Vector out(data.plots * width);
    for (size_t i = 0; i < data.plots; ++i)
        for (size_t t = 0, first = 0; t < traits; first += parts[t++].rank)
            if (i % traits == t)
                for (size_t j = 0; j < parts[t].rank; ++j)
                    out[i * width + first + j] = at(data.x, i, parts[t].order[j]);
    return out;
}

void Solver::run(const Constraints& c) {
    const auto specification = state;
    layout();
    parameters(c);
    // Without replication, a full cell variance and a free independent
    // residual share a direction. Refuse before searching a flat ridge.
    if (!custom && blocks.size() == 2 && data.terms[0].type != Covariance::vm
        && rows.between == red.n
        && (blocks.front().kind == "us" || blocks.front().kind == "diag")) {
        bool indicators = true;
        // A diagonal shift can absorb a uniform plot variance only if
        // each coefficient has one observation per level and a common
        // squared incidence (unequal precisions can identify the scales).
        Vector square(blocks.front().width);
        Codes last(blocks.front().width, SIZE_MAX);
        for (size_t i = 0; i < m && indicators; ++i) {
            if (nonzero[i].size() != 1) {
                indicators = false;
                break;
            }
            size_t j = nonzero[i].front(), level = red.cells.levels[j][i];
            double w = red.cells.weights[j][i];
            indicators = last[j] != level && (!square[j] || square[j] == w * w);
            square[j] = w * w;
            last[j] = level;
        }
        if (indicators) {
            report.reason = Reason::confounded;
            throw N4M_ERR_INVALID_ARGUMENT;
        }
    }
    Evaluation best;
    const size_t traits = rows.spread.size();
    const Vector x = traits > 1 && p ? separate_traits(data, traits) : Vector();
    if (x.empty()) {
        search(best);
    } else {
        Data separate = data;
        separate.columns = x.size() / data.plots;
        separate.x = {x.data(), dim(separate.columns), 1};
        Result local;
        local.structured = specification;
        Solver inner(separate, options, local);
        try {
            inner.layout();
            inner.parameters(c);
            inner.search(best);
        } catch (...) {
            report.reason = local.report.reason;
            report.iterations = local.report.iterations;
            report.projected_score = local.report.projected_score;
            throw;
        }
        units = inner.units;
        lower = inner.lower;
        upper = inner.upper;
        const double found = static_cast<double>(best.likelihood);
        if (!evaluate(Vector(best.x), best))
            throw N4M_ERR_NUMERICAL_FAILURE;
        // REML likelihoods of two bases differ by a constant.
        const double shift = static_cast<double>(best.likelihood) - found;
        auto& r = local.report;
        report.iterations = r.iterations;
        report.cuts = r.cuts;
        report.projected_score = r.projected_score;
        report.relative_step = r.relative_step;
        report.history = std::move(r.history);
        state.start_likelihoods = std::move(local.structured.start_likelihoods);
        for (auto* values : {&report.history, &state.start_likelihoods})
            for (double& value : *values)
                value += shift;
    }
    finish(best);
}

void Solver::search(Evaluation& best) {
    bool converged = false;
    bool free_loadings = false;
    for (auto& b : blocks)
        for (size_t j = 0; j < b.rank * b.width; ++j) {
            size_t i = b.offset + specific(b) + j;
            free_loadings |= lower[i] < upper[i];
        }
    const size_t attempts = free_loadings ? 4 : 1;
    for (size_t seed = 0; seed < attempts; ++seed) {
        Vector x = start;
        if (seed)
            for (auto& b : blocks)
                if (b.rank) {
                    for (size_t j = 0; j < b.width * b.rank; ++j) {
                        size_t l = b.offset + specific(b) + j;
                        double value = (seed == 1 ? .7 : 0.) * start[l]
                                       + .5 * std::sin(real((seed + 1) * (j + 1)) * 1.738);
                        x[l] = std::clamp(value, lower[l], upper[l]);
                    }
                }
        Evaluation pt;
        Report r;
        bool ok = optimize(x, pt, r);
        state.start_likelihoods.push_back(ok ? static_cast<double>(pt.likelihood)
                                             : std::numeric_limits<double>::quiet_NaN());
        if (!converged || (ok && pt.likelihood > best.likelihood)) {
            report.iterations = r.iterations;
            report.cuts = r.cuts;
            report.projected_score = r.projected_score;
            report.relative_step = r.relative_step;
            report.history = std::move(r.history);
            report.reason = r.reason;
            if (ok) {
                best = std::move(pt);
                converged = true;
            }
        }
    }
    if (!converged)
        throw N4M_ERR_CONVERGENCE_FAILED;
}
}  // namespace

void fit_structured(const Data& d, const Options& opt, const Constraints& c, Result& r) {
    Solver(d, opt, r).run(c);
}
}  // namespace n4m::core::mixed
