// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "system.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>

#include "core/common/linalg.hpp"
#include "core/common/spd.hpp"
#include "search.hpp"

namespace n4m::core::mixed {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
// A pivot of a relationship below this share of its diagonal lost its digits.
constexpr double singular = 1e-12;
double count(size_t i) {
    return static_cast<double>(i);
}
int64_t dim(size_t i) {
    return static_cast<int64_t>(i);
}
void check(n4m_status_t status) {
    if (status != N4M_OK)
        throw status;
}
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
void numerical(bool ok) {
    if (!ok)
        throw N4M_ERR_NUMERICAL_FAILURE;
}
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

// The inverse of a positive definite kernel as a precision.
Precision invert(const Term& term) {
    const size_t n = term.levels;
    Vector K(n * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j)
            K[i * n + j] = at(term.kernel, i, j);
    numerical(spd::factor(K.data(), n, n) == n);
    for (size_t i = 0; i < n; ++i)
        numerical(K[i * n + i] * K[i * n + i] > count(n) * eps * at(term.kernel, i, i));
    check(spd::inverse(K.data(), n, n));
    Precision result{n, {}, {}, {}};
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            result.rows.push_back(i);
            result.columns.push_back(j);
            result.values.push_back(K[i * n + j]);
        }
    return result;
}
}  // namespace

System::System(const Data& in,
               Result& result,
               Residual own,
               std::vector<Latent> parts,
               size_t roots,
               Vector triangle)
    : residual(std::move(own)),
      blocks(std::move(parts)),
      cells(result.reduced.d.size()),
      rows(result.reduced.y.size()),
      r(result.reduced.design.rank),
      terms(in.terms.size()),
      last(roots),
      data(in),
      red(result.reduced),
      report(result.report),
      state(result.equations),
      basis(std::move(triangle)) {
}

void System::priors() {
    state.offset = {0};
    block_.assign(terms, none);
    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& block = blocks[b];
        require(block.first + block.width <= terms
                && block.place.size() == block.width * block.components);
        for (size_t h = block.first; h < block.first + block.width; ++h) {
            require(data.terms[h].levels == data.terms[block.first].levels);
            block_[h] = b;
        }
        state.offset.push_back(state.offset.back()
                               + data.terms[block.first].levels * block.components);
    }
    random = state.offset.back();
    for (size_t i = 0; data.grids && i < cells; ++i)
        random += red.d[i] == 0;
    state.fixed = random;
    size = random + r;
    state.priors.resize(blocks.size());
    report.reason = Reason::kernel;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& term = data.terms[blocks[b].first];
        report.component = red.cells.first[blocks[b].first];
        const bool related = term.type == Covariance::vm;
        const Precision own = related && !term.precision ? invert(term) : Precision{};
        const Precision& P = term.precision ? *term.precision : own;
        if (related) {
            require(P.rows.size() == P.columns.size() && P.rows.size() == P.values.size());
            for (double v : P.values)
                require(std::isfinite(v));
            state.priors[b].analyse(P.levels, P.rows, P.columns);
        }
        for (size_t c = 0; c < blocks[b].components; ++c) {
            const size_t first = state.offset[b] + c * term.levels;
            for (size_t e = 0; e < (related ? P.values.size() : term.levels); ++e) {
                lower_.push_back(first + (related ? P.rows[e] : e));
                across_.push_back(first + (related ? P.columns[e] : e));
                prior.push_back(related ? P.values[e] : 1);
            }
        }
    }
}

void System::relationships() {
    report.reason = Reason::kernel;
    size_t e = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const size_t first = e, one = state.offset[b] + data.terms[blocks[b].first].levels;
        while (e < prior.size() && lower_[e] < one)
            ++e;
        const size_t entries = e - first;
        e = first + entries * blocks[b].components;
        auto& factor = state.priors[b];
        if (!factor.size())
            continue;
        report.component = red.cells.first[blocks[b].first];
        require(factor.factor({prior.begin() + dim(first), prior.begin() + dim(first + entries)})
                && factor.remains() >= singular);
        for (double d : factor.pivots())
            constant -= 2 * count(blocks[b].components) * std::log(d);
    }
}

Vector System::diagonal(size_t b) const {
    const size_t levels = data.terms[blocks[b].first].levels;
    Vector out(levels, 1.);
    if (!state.priors[b].size())
        return out;
    std::fill(out.begin(), out.end(), 0.);
    size_t e = 0;
    while (lower_[e] < state.offset[b])
        ++e;
    for (double v : state.priors[b].inverse()) {
        if (lower_[e] == across_[e])
            out[lower_[e] - state.offset[b]] = v;
        ++e;
    }
    return out;
}

bool System::alone(size_t b) const {
    if (state.priors[b].size())
        return false;
    std::vector<bool> used(random);
    for (const auto& item : items) {
        if (item.unknown < state.offset[b] || item.unknown >= state.offset[b + 1])
            continue;
        if (used[item.unknown])
            return false;
        used[item.unknown] = true;
    }
    return true;
}

void System::incidence() {
    level_.assign(cells * terms, none);
    weight_.assign(cells * terms, 0);
    size_t hole = state.offset.back();
    start = {0};
    for (size_t i = 0; i < cells; ++i) {
        for (size_t h = 0; h < terms; ++h) {
            const auto& term = data.terms[h];
            const size_t l = red.cells.levels[h][i], g = term.group ? term.group[l] : 0;
            const double w = red.d[i] * (red.cells.weights.empty() ? 1. : red.cells.weights[h][i]);
            if (g == none || w == 0)
                continue;
            level_[i * terms + h] = l;
            weight_[i * terms + h] = w;
            const auto& block = blocks[block_[h]];
            for (size_t c = 0; c < block.components; ++c) {
                const size_t place = block.place[(h - block.first) * block.components + c];
                if (place != none)
                    items.push_back({state.offset[block_[h]] + c * term.levels + l, place + g, w});
            }
        }
        if (data.grids && red.d[i] == 0)
            items.push_back({hole++, last, 1});
        start.push_back(items.size());
    }
}

namespace {
struct Product {
    size_t row, column, basis, left, right;
    double value;
};
}  // namespace

void System::assemble() {
    std::vector<Product> products;
    for (const auto& link : residual.structure()) {
        if (link.i >= cells || link.j >= cells)
            continue;
        for (const Item* x = begin(link.i); x != end(link.i); ++x)
            for (const Item* y = begin(link.j); y != (link.i == link.j ? x + 1 : end(link.j));
                 ++y) {
                // Both halves of a symmetric product on the diagonal.
                const double both = x != y && x->unknown == y->unknown ? 2 : 1;
                const double value = both * link.value * x->weight * y->weight;
                products.push_back({std::max(x->unknown, y->unknown),
                                    std::min(x->unknown, y->unknown),
                                    link.basis,
                                    std::min(x->root, y->root),
                                    std::max(x->root, y->root),
                                    value});
            }
    }
    std::sort(products.begin(), products.end(), [](const Product& x, const Product& y) {
        return std::tie(x.row, x.column, x.basis, x.left, x.right)
               < std::tie(y.row, y.column, y.basis, y.left, y.right);
    });
    for (size_t e = 0; e < products.size(); ++e) {
        const auto& x = products[e];
        const bool same = e && products[e - 1].row == x.row && products[e - 1].column == x.column;
        if (!same) {
            lower_.push_back(x.row);
            across_.push_back(x.column);
        }
        if (same && products[e - 1].basis == x.basis && products[e - 1].left == x.left
            && products[e - 1].right == x.right)
            pieces.back().value += x.value;
        else
            pieces.push_back({lower_.size() - 1, x.basis, x.left, x.right, x.value});
    }
    if (!r)
        return;
    // Random by fixed, then fixed by fixed, one basis matrix at a time.
    std::vector<size_t> first(random, none);
    for (const auto& item : items)
        if (first[item.unknown] == none) {
            first[item.unknown] = lower_.size();
            for (size_t j = 0; j < r; ++j) {
                lower_.push_back(random + j);
                across_.push_back(item.unknown);
            }
        }
    const size_t corner = lower_.size();
    for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j <= i; ++j) {
            lower_.push_back(random + i);
            across_.push_back(random + j);
        }
    std::vector<std::vector<Residual::Link>> members(residual.bases());
    for (const auto& link : residual.structure())
        members[link.basis].push_back(link);
    // B X of the rows that a basis matrix B touches, then W'B X and X'B X.
    Vector product(rows * r), sums, own, other, square(r * r);
    // Places of the sums of an unknown, one for each root that leads to it.
    std::vector<std::vector<std::pair<size_t, size_t>>> places(random);
    std::vector<size_t> touched, used;
    std::vector<bool> seen(rows);
    for (size_t g = 0; g < members.size(); ++g) {
        used.clear();
        for (const auto& link : members[g])
            for (int half = 0; half < (link.i == link.j ? 1 : 2); ++half) {
                const size_t to = half ? link.j : link.i, from = half ? link.i : link.j;
                if (!seen[to]) {
                    seen[to] = true;
                    used.push_back(to);
                }
                for (size_t j = 0; j < r; ++j)
                    product[to * r + j] += link.value * red.x[from * r + j];
            }
        touched.clear();
        sums.clear();
        own.clear();
        other.clear();
        for (size_t i : used) {
            double* y = product.data() + i * r;
            own.insert(own.end(), red.x.data() + i * r, red.x.data() + (i + 1) * r);
            other.insert(other.end(), y, y + r);
            for (const Item* x = i < cells ? begin(i) : nullptr; x && x != end(i); ++x) {
                auto& list = places[x->unknown];
                if (list.empty())
                    touched.push_back(x->unknown);
                auto found = std::find_if(list.begin(), list.end(), [&](const auto& p) {
                    return p.first == x->root;
                });
                if (found == list.end()) {
                    list.emplace_back(x->root, sums.size());
                    found = list.end() - 1;
                    sums.resize(sums.size() + r);
                }
                double* sum = sums.data() + found->second;
                for (size_t j = 0; j < r; ++j)
                    sum[j] += x->weight * y[j];
            }
            std::fill_n(y, r, 0.);
            seen[i] = false;
        }
        for (size_t u : touched) {
            for (const auto& [root, place] : places[u])
                for (size_t j = 0; j < r; ++j)
                    pieces.push_back({first[u] + j, g, root, last, sums[place + j]});
            places[u].clear();
        }
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     r,
                     r,
                     used.size(),
                     1,
                     own.data(),
                     r,
                     other.data(),
                     r,
                     0,
                     square.data(),
                     r);
        for (size_t i = 0, e = corner; i < r; ++i)
            for (size_t j = 0; j <= i; ++j, ++e)
                pieces.push_back({e, g, last, last, square[i * r + j]});
    }
}

void System::budget(double words, size_t limit) {
    const double bytes = words * sizeof(double);
    report.required_bytes =
        std::max(report.required_bytes,
                 bytes < static_cast<double>(SIZE_MAX) ? static_cast<size_t>(bytes) : SIZE_MAX);
    if (report.required_bytes > limit) {
        report.reason = Reason::memory;
        throw N4M_ERR_OUT_OF_MEMORY;
    }
}

void System::prepare(size_t limit, size_t others) {
    priors();
    incidence();
    // The products of the rows exist before the factor does.
    double products = 0;
    for (const auto& link : residual.structure())
        if (link.i < cells && link.j < cells) {
            const auto x = count(static_cast<size_t>(end(link.i) - begin(link.i))),
                       y = count(static_cast<size_t>(end(link.j) - begin(link.j)));
            products += link.i == link.j ? x * (x + 1) / 2 : x * y;
        }
    budget(products * count(sizeof(Product) / sizeof(double)) + count(3 * items.size())
               + count(2 * cells * terms + others),
           limit);
    assemble();
    state.factor.analyse(size, lower_, across_, r);
    // The factors, then the working vectors and derivatives of the rows and
    // of the unknowns.
    size_t words = state.factor.workspace() + state.factor.stored() + lower_.size()
                   + 5 * pieces.size() + 3 * items.size()
                   + (rows + size) * (4 * (last + residual.parameters()) + r + 6);
    for (const auto& factor : state.priors) {
        words += factor.stored();
        if (factor.size())
            words = std::max(words, factor.stored() + factor.workspace());
    }
    budget(count(words) + count(others), limit);
    relationships();
}

// W x, x by unknowns and q columns, random unknowns times their roots.
Vector System::fitted(const Vector& x, const Vector& roots, size_t q) const {
    Vector y(rows * q);
    if (r)
        linalg::gemm(linalg::Trans_No,
                     linalg::Trans_No,
                     rows,
                     q,
                     r,
                     1,
                     red.x.data(),
                     r,
                     x.data() + random * q,
                     q,
                     0,
                     y.data(),
                     q);
    for (size_t i = 0; i < cells; ++i)
        for (const Item* item = begin(i); item != end(i); ++item) {
            const double w = item->weight * roots[item->root];
            for (size_t j = 0; j < q; ++j)
                y[i * q + j] += w * x[item->unknown * q + j];
        }
    return y;
}

Vector System::collected(const Vector& z, const Vector& roots, size_t q) const {
    Vector x(size * q);
    for (size_t i = 0; i < cells; ++i)
        for (const Item* item = begin(i); item != end(i); ++item) {
            const double w = item->weight * roots[item->root];
            for (size_t j = 0; j < q; ++j)
                x[item->unknown * q + j] += w * z[i * q + j];
        }
    if (r)
        linalg::gemm(linalg::Trans_Yes,
                     linalg::Trans_No,
                     r,
                     q,
                     rows,
                     1,
                     red.x.data(),
                     r,
                     z.data(),
                     q,
                     0,
                     x.data() + random * q,
                     q);
    return x;
}

Vector System::penalty(const Vector& x, size_t q) const {
    Vector y(size * q);
    for (size_t e = 0; e < prior.size(); ++e) {
        const size_t i = lower_[e], j = across_[e];
        for (size_t c = 0; c < q; ++c) {
            y[i * q + c] += prior[e] * x[j * q + c];
            if (i != j)
                y[j * q + c] += prior[e] * x[i * q + c];
        }
    }
    return y;
}

// Solve the equations for each column of y, leaving y - W x. One step of
// refinement with residuals of the rows removes the error of forming products.
void System::project(Vector& y, Vector& x, const Vector& roots, size_t q) const {
    x.assign(size * q, 0);
    for (int step = 0; step < 2; ++step) {
        Vector change = collected(residual.solve(y, q), roots, q);
        if (step) {
            const auto shrink = penalty(x, q);
            for (size_t i = 0; i < change.size(); ++i)
                change[i] -= shrink[i];
        }
        state.factor.solve(change.data(), q);
        const auto moved = fitted(change, roots, q);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] -= moved[i];
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += change[i];
    }
}

System::Solution System::solve(const Vector& roots) {
    Solution out;
    long double logdet = constant - red.log_weight + 2 * red.log_design + residual.logdet;
    Vector values(lower_.size());
    std::copy(prior.begin(), prior.end(), values.begin());
    for (const auto& x : pieces)
        values[x.entry] += x.value * residual.weight[x.basis] * roots[x.left] * roots[x.right];
    numerical(state.factor.factor(values));
    out.pivots = state.factor.pivots();
    for (double d : out.pivots)
        logdet += 2 * std::log(d);
    out.e = red.y;
    project(out.e, out.effects, roots, 1);
    out.beta.assign(out.effects.begin() + dim(random), out.effects.end());
    out.z = residual.solve(out.e, 1);
    const double quad = dot(out.e, out.z) + dot(out.effects, penalty(out.effects, 1));
    const double df = count(red.n - r);
    out.quad = quad;
    out.likelihood =
        -.5
        * static_cast<double>(df * (std::log(2 * std::acos(-1.)) + 2 * std::log(red.response_scale))
                              + logdet + quad);
    numerical(std::isfinite(out.likelihood));
    return out;
}

void System::traces(const Vector& roots, Vector& moved, Vector& own) const {
    const size_t p = residual.parameters();
    moved.assign(last + 1, 0);
    own = residual.trace;
    const auto inverse = state.factor.inverse();
    for (const auto& x : pieces) {
        const double part =
            (lower_[x.entry] == across_[x.entry] ? 1 : 2) * inverse[x.entry] * x.value;
        const double both = part * roots[x.left] * roots[x.right];
        for (size_t j = 0; j < p; ++j)
            own[j] += both * residual.slope[x.basis * p + j];
        const double w = part * residual.weight[x.basis];
        moved[x.left] += w * roots[x.right];
        moved[x.right] += w * roots[x.left];
    }
}

Vector System::information(Vector f, size_t k, const Vector& roots) const {
    Vector solution, out(k * k);
    project(f, solution, roots, k);
    const auto weighted = residual.solve(f, k);
    const auto shrink = penalty(solution, k);
    for (size_t i = 0; i < rows; ++i)
        for (size_t h = 0; h < k; ++h)
            for (size_t j = 0; j <= h; ++j)
                out[h * k + j] += f[i * k + h] * weighted[i * k + j];
    for (size_t i = 0; i < size; ++i)
        for (size_t h = 0; h < k; ++h)
            for (size_t j = 0; j <= h; ++j)
                out[h * k + j] += solution[i * k + h] * shrink[i * k + j];
    for (size_t h = 0; h < k; ++h)
        for (size_t j = 0; j <= h; ++j)
            out[j * k + h] = out[h * k + j] *= .5;
    return out;
}

Vector System::gathered(size_t term, const Vector& z) const {
    Vector out(data.terms[term].levels);
    for (size_t i = 0; i < cells; ++i)
        if (level(i, term) != none)
            out[level(i, term)] += weight(i, term) * z[i];
    return out;
}

void System::relate(size_t term, Vector& x) const {
    const auto& factor = state.priors[block_[term]];
    if (factor.size())
        factor.solve(x.data(), 1);
}

void System::finish(const Solution& at, const Vector& roots, Result& result) const {
    // Variances so unequal that the factor kept no digit.
    numerical(state.factor.remains() > 1e-14);
    const auto tail = state.factor.tail(r);
    Vector upper(r * r);
    for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j <= i; ++j)
            upper[j * r + i] = tail[i * r + j];
    Vector beta = at.beta;
    if (!basis.empty()) {
        for (size_t i = r; i-- > 0;) {
            for (size_t j = i + 1; j < r; ++j)
                beta[i] -= basis[i * r + j] * beta[j];
            beta[i] /= basis[i * r + i];
        }
        Vector product(r * r);
        for (size_t i = 0; i < r; ++i)
            for (size_t j = i; j < r; ++j)
                for (size_t h = j; h < r; ++h)
                    product[i * r + h] += upper[i * r + j] * basis[j * r + h];
        upper.swap(product);
    }
    report_fixed(beta, std::move(upper), data.columns, result);
    state.block = block_;
    state.components.clear();
    for (const auto& block : blocks)
        state.components.push_back(block.components);
    state.loadings.clear();
    for (size_t h = 0; h < terms; ++h) {
        const auto& block = blocks[block_[h]];
        auto& own = state.loadings.emplace_back();
        for (size_t g = 0; g < data.terms[h].groups; ++g)
            for (size_t c = 0; c < block.components; ++c) {
                const size_t place = block.place[(h - block.first) * block.components + c];
                own.push_back(place == none ? 0 : red.response_scale * roots[place + g]);
            }
    }
    if (data.grids) {
        state.residuals = residual.multiply(at.z);
        for (size_t i = 0; i < cells; ++i)
            state.residuals[i] = red.d[i] != 0 ? red.response_scale * state.residuals[i]
                                               : std::numeric_limits<double>::quiet_NaN();
    }
}
}  // namespace n4m::core::mixed
