// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "pedigree.hpp"

#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <tuple>

#include "core/common/linalg.hpp"
#include "core/common/sparse.hpp"
#include "core/common/spd.hpp"
#include "core/mixed/reml.hpp"
#include "internal.hpp"
namespace n4m::core::genomic {
n4m_status_t lineage(const std::vector<Individual>& rows,
                     const Founding& base,
                     Lineage& result,
                     size_t& row) noexcept {
    return guarded([&] {
        const size_t total = rows.size(), groups = base.groups;
        row = total;
        require(total > groups && base.inbreeding >= 0 && base.inbreeding <= 1 && base.selfing >= 0
                && base.selfing <= 1 && (!base.grandsire || (!base.selfing && !groups)));
        const size_t n = total - groups;
        Lineage out;
        out.individuals = n;
        out.links.resize(n);
        out.shares.resize(n);
        std::vector<Indices> children(n);
        Indices pending(n);
        for (row = 0; row < total; ++row) {
            auto parents = rows[row];
            require(parents.selfed >= 0);
            if (row < groups) {
                require(parents.mother == unknown && parents.father == unknown && !parents.selfed);
                continue;
            }
            const size_t i = row - groups;
            auto known = [&](size_t p) {
                require(p == unknown || (p < total && p != row));
                return p != unknown && p >= groups;
            };
            // A selfed fraction moves the share of an unknown mate to the parent.
            const bool first = known(parents.mother), second = known(parents.father);
            auto& share = out.shares[i];
            share = base.grandsire ? std::make_pair(.25, .5) : std::make_pair(.5, .5);
            if (first != second && !base.grandsire)
                share = first ? std::make_pair((1 + base.selfing) / 2, 0.)
                              : std::make_pair(0., (1 + base.selfing) / 2);
            if (!first)
                share.first = 0;
            if (!second)
                share.second = 0;
            auto link = [&](size_t p, bool used) {
                if (!used)
                    return unknown;
                children[p - groups].push_back(i);
                ++pending[i];
                return p - groups;
            };
            out.links[i] = {
                link(parents.mother, first), link(parents.father, second), parents.selfed};
        }
        // First in, first out keeps the order of the rows where it can.
        for (size_t i = 0; i < n; ++i)
            if (!pending[i])
                out.order.push_back(i);
        for (size_t k = 0; k < out.order.size(); ++k)
            for (auto child : children[out.order[k]])
                if (!--pending[child])
                    out.order.push_back(child);
        if (out.order.size() < n) {
            row = groups;
            while (!pending[row - groups])
                ++row;
            throw N4M_ERR_INVALID_ARGUMENT;
        }
        if (groups) {
            out.contributions.resize(area(n, groups));
            for (auto i : out.order) {
                row = i + groups;
                auto* q = out.contributions.data() + i * groups;
                const double rest = 1 - out.shares[i].first - out.shares[i].second;
                const auto& link = out.links[i];
                const std::array<std::pair<size_t, double>, 2> links{
                    {{link.mother, out.shares[i].first}, {link.father, out.shares[i].second}}};
                double missing = 0;
                for (auto [p, w] : links) {
                    if (p == unknown)
                        ++missing;
                    else
                        for (size_t g = 0; g < groups; ++g)
                            q[g] += w * out.contributions[p * groups + g];
                }
                for (auto p : {rows[row].mother, rows[row].father})
                    if (p == unknown || p < groups) {
                        require(p != unknown);
                        q[p] += rest / missing;
                    }
            }
        }
        row = total;
        result = std::move(out);
    });
}

namespace {
// Heterozygosity of an individual, and its variance given the parents. Both
// are sums of positive parts, so that lines after many generations keep their
// small differences. `between` is the relationship of two known parents.
struct Origin {
    double heterozygosity, mendelian;
};
Origin descend(const Founding& base, const Individual& link, double between, double ha, double hb) {
    const bool a = link.mother != unknown, b = link.father != unknown;
    // Heterozygosity of the cross itself, half of it is lost at each selfed
    // generation. `rest` is the variance left by the parents without selfing.
    double cross = 1, rest = 0;
    if (!a && !b) {
        cross = 1 - base.inbreeding;
        rest = 1 + base.inbreeding;
    } else if (base.grandsire) {
        cross = a && b ? 1 - between / 4 : 1;
        rest = 1 - (a ? .125 - ha / 16 : 0) - (b ? .5 - hb / 4 : 0);
    } else if (a && b) {
        // A heterozygous parent differs from any allele half of the time.
        cross = link.mother == link.father ? ha / 2 : std::max({1 - between / 2, ha / 2, hb / 2});
        rest = (ha + hb) / 4;
    } else {
        const double s = base.selfing, h = ha + hb;
        cross = 1 - s + s * h / 2;
        rest = (1 - s * s) / 2 + (1 + s * s) * h / 4;
    }
    const double left = std::exp2(-link.selfed);
    return {cross * left, cross * (1 - left) + rest};
}
void check_tree(const Lineage& tree) {
    const size_t n = tree.individuals;
    require(n && tree.order.size() == n && tree.links.size() == n && tree.shares.size() == n);
}
}  // namespace

n4m_status_t kinship(const Lineage& tree, const Founding& base, Kinship& result) noexcept {
    return guarded([&] {
        check_tree(tree);
        const size_t n = tree.individuals;
        Kinship out;
        out.relationship.resize(area(n, n));
        out.inbreeding.resize(n);
        out.mendelian.resize(n);
        Vector heterozygosity(n);
        auto& A = out.relationship;
        for (size_t k = 0; k < n; ++k) {
            const size_t i = tree.order[k];
            const auto& link = tree.links[i];
            const auto [u, v] = tree.shares[i];
            const double* a = link.mother == unknown ? nullptr : &A[link.mother * n];
            const double* b = link.father == unknown ? nullptr : &A[link.father * n];
            // Complete one row at a time: older individuals from the rows of
            // the parents, younger ones from their own parents in this row.
            double* row = &A[i * n];
            for (size_t h = 0; h < k; ++h) {
                const size_t j = tree.order[h];
                row[j] = (a ? u * a[j] : 0) + (b ? v * b[j] : 0);
            }
            const auto origin = descend(base,
                                        link,
                                        a && b ? a[link.father] : 0,
                                        a ? heterozygosity[link.mother] : 0,
                                        b ? heterozygosity[link.father] : 0);
            heterozygosity[i] = origin.heterozygosity;
            row[i] = 2 - heterozygosity[i];
            for (size_t h = k + 1; h < n; ++h) {
                const size_t j = tree.order[h];
                const auto [mother, father, selfed] = tree.links[j];
                const auto [x, y] = tree.shares[j];
                row[j] = (mother == unknown ? 0 : x * row[mother])
                         + (father == unknown ? 0 : y * row[father]);
            }
            out.inbreeding[i] = 1 - heterozygosity[i];
            out.mendelian[i] = origin.mendelian;
        }
        result = std::move(out);
    });
}

n4m_status_t inbreeding(const Lineage& tree, const Founding& base, Kinship& result) noexcept {
    return guarded([&] {
        check_tree(tree);
        const size_t n = tree.individuals;
        // With A = T D T', T the expected contributions of the ancestors and D
        // the Mendelian variances, a column of A needs T' of one parent going up
        // and T going down to its mates. One column serves all mates of a parent
        // in the same generation.
        Indices rank(n), depth(n);
        std::vector<char> known(n);
        size_t deepest = 0;
        for (size_t k = 0; k < n; ++k) {
            const size_t i = tree.order[k];
            const auto& link = tree.links[i];
            rank[i] = k;
            for (size_t p : {link.mother, link.father})
                if (p != unknown)
                    depth[i] = std::max(depth[i], depth[p] + 1);
            deepest = std::max(deepest, depth[i]);
        }
        size_t mothers = 0, fathers = 0;
        for (const bool first : {true, false}) {
            std::fill(known.begin(), known.end(), 0);
            for (const auto& link : tree.links) {
                const size_t p = first ? link.mother : link.father;
                if (p != unknown && !known[p]) {
                    known[p] = 1;
                    ++(first ? mothers : fathers);
                }
            }
        }
        auto parent = [&](size_t i) {
            const auto& link = tree.links[i];
            return mothers < fathers ? std::make_pair(link.mother, link.father)
                                     : std::make_pair(link.father, link.mother);
        };
        std::vector<Indices> generations(deepest + 1);
        for (size_t i : tree.order)
            generations[depth[i]].push_back(i);
        Kinship out;
        out.inbreeding.resize(n);
        out.mendelian.resize(n);
        Vector heterozygosity(n), up(n), down(n);
        Indices touched, ready(n, unknown), stack;
        size_t column = 0;
        for (auto& generation : generations) {
            std::stable_sort(generation.begin(), generation.end(), [&](size_t i, size_t j) {
                return parent(i).first < parent(j).first;
            });
            size_t current = unknown;
            for (size_t i : generation) {
                const auto& link = tree.links[i];
                const auto [p, mate] = parent(i);
                // One parent twice is a self, or a sire that is also the grandsire.
                double between = p != unknown && p == mate ? 2 - heterozygosity[p] : 0;
                if (p != unknown && mate != unknown && p != mate) {
                    if (p != current) {
                        current = p;
                        ++column;
                        for (size_t k : touched)
                            up[k] = 0;
                        touched.clear();
                        // Youngest ancestors first, as positions in the order.
                        std::priority_queue<size_t> queue;
                        up[p] = 1;
                        queue.push(rank[p]);
                        touched.push_back(p);
                        while (!queue.empty()) {
                            const size_t k = tree.order[queue.top()];
                            queue.pop();
                            const std::array<std::pair<size_t, double>, 2> links{
                                {{tree.links[k].mother, tree.shares[k].first},
                                 {tree.links[k].father, tree.shares[k].second}}};
                            for (auto [q, w] : links)
                                if (q != unknown) {
                                    if (up[q] == 0) {
                                        queue.push(rank[q]);
                                        touched.push_back(q);
                                    }
                                    up[q] += w * up[k];
                                }
                        }
                    }
                    stack.assign(1, mate);
                    while (!stack.empty()) {
                        const size_t k = stack.back();
                        if (ready[k] == column) {
                            stack.pop_back();
                            continue;
                        }
                        const auto& own = tree.links[k];
                        bool wait = false;
                        for (size_t q : {own.mother, own.father})
                            if (q != unknown && ready[q] != column) {
                                stack.push_back(q);
                                wait = true;
                            }
                        if (wait)
                            continue;
                        const auto [x, y] = tree.shares[k];
                        down[k] = up[k] * out.mendelian[k]
                                  + (own.mother == unknown ? 0 : x * down[own.mother])
                                  + (own.father == unknown ? 0 : y * down[own.father]);
                        ready[k] = column;
                        stack.pop_back();
                    }
                    between = down[mate];
                }
                const auto origin =
                    descend(base,
                            link,
                            between,
                            link.mother == unknown ? 0 : heterozygosity[link.mother],
                            link.father == unknown ? 0 : heterozygosity[link.father]);
                heterozygosity[i] = origin.heterozygosity;
                out.inbreeding[i] = 1 - origin.heterozygosity;
                out.mendelian[i] = origin.mendelian;
            }
        }
        result = std::move(out);
    });
}

n4m_status_t
inverse_kinship(const Lineage& tree, const Vector& mendelian, Triplets& result) noexcept {
    return guarded([&] {
        const size_t n = tree.individuals;
        require(n && mendelian.size() == n);
        struct Entry {
            size_t row, column;
            double value, size;
        };
        std::vector<Entry> entries;
        entries.reserve(6 * n);
        for (size_t i = 0; i < n; ++i) {
            require(mendelian[i] > 0 && std::isfinite(1 / mendelian[i]));
            const auto& link = tree.links[i];
            const std::array<std::pair<size_t, double>, 3> terms{
                {{i, 1.},
                 {link.mother, -tree.shares[i].first},
                 {link.father, -tree.shares[i].second}}};
            for (size_t a = 0; a < 3; ++a)
                for (size_t b = 0; b < 3; ++b) {
                    const auto [r, x] = terms[a];
                    const auto [c, y] = terms[b];
                    // Both orders of a pair with equal rows belong to the diagonal.
                    if (r != unknown && c != unknown && r >= c)
                        entries.push_back(
                            {r, c, x * y / mendelian[i], std::abs(x * y / mendelian[i])});
                }
        }
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return std::tie(a.row, a.column) < std::tie(b.row, b.column);
        });
        Triplets out;
        for (size_t k = 0; k < entries.size();) {
            auto sum = entries[k++];
            for (;
                 k < entries.size() && entries[k].row == sum.row && entries[k].column == sum.column;
                 ++k) {
                sum.value += entries[k].value;
                sum.size += entries[k].size;
            }
            // The parts of an unselfed cross between a parent and its child can cancel.
            if (std::abs(sum.value) <= 8 * std::numeric_limits<double>::epsilon() * sum.size)
                continue;
            out.rows.push_back(sum.row);
            out.columns.push_back(sum.column);
            out.values.push_back(sum.value);
        }
        result = std::move(out);
    });
}

namespace {
// Cholesky factor of a matrix that is positive definite beyond rounding.
void factor(Vector& K, size_t n) {
    Vector diagonal(n);
    for (size_t i = 0; i < n; ++i)
        diagonal[i] = K[i * (n + 1)];
    require(spd::factor(K.data(), n, n) == n);
    const double tolerance = 16 * number(n) * std::numeric_limits<double>::epsilon();
    for (size_t i = 0; i < n; ++i)
        require(K[i * (n + 1)] * K[i * (n + 1)] > tolerance * diagonal[i]);
}
}  // namespace

namespace {
// The genomic relationship on the base of the pedigree, blended with its block.
Vector
blended(const Vector& A22, const Vector& G, size_t g, const Blend& blend, Mismatch& failure) {
    double shift = 0, slope = 1;
    if (blend.align) {
        auto means = [&](const Vector& K) {
            double all = 0, diagonal = 0;
            for (size_t i = 0; i < g; ++i) {
                all += std::accumulate(&K[i * g], &K[i * g] + g, 0.);
                diagonal += K[i * (g + 1)];
            }
            return std::make_pair(all / number(g) / number(g), diagonal / number(g));
        };
        auto [ma, da] = means(A22);
        auto [mg, dg] = means(G);
        // Both spreads are mean Mendelian differences between individuals.
        failure = Mismatch::scale;
        require(dg - mg > 0 && da - ma > 0);
        slope = (da - ma) / (dg - mg);
        shift = ma - slope * mg;
    }
    Vector joint(G.size());
    for (size_t i = 0; i < joint.size(); ++i)
        joint[i] = (1 - blend.weight) * (shift + slope * G[i]) + blend.weight * A22[i];
    failure = Mismatch::genomic;
    size_t pivot = 0;
    double minimum = 0;
    mixed::validate_kernel(square(joint, g), g, true, pivot, minimum);
    return joint;
}
}  // namespace

n4m_status_t single_step(Vector& A,
                         const Vector& G,
                         const Indices& genotyped,
                         const Blend& blend,
                         Mismatch& failure) noexcept {
    failure = Mismatch::none;
    return guarded([&] {
        const size_t g = genotyped.size();
        const auto n = static_cast<size_t>(std::llround(std::sqrt(number(A.size()))));
        require(g && g <= n && area(n, n) == A.size() && area(g, g) == G.size() && blend.weight >= 0
                && blend.weight <= 1 && std::isfinite(blend.tau) && blend.tau >= 0
                && std::isfinite(blend.omega));
        Vector A22(G.size());
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j < g; ++j)
                A22[i * g + j] = A[genotyped[i] * n + genotyped[j]];
        Vector root = A22;
        failure = Mismatch::pedigree;
        factor(root, g);
        Vector joint = blended(A22, G, g, blend, failure);
        if (blend.tau != 1 || blend.omega != 1) {
            auto inverse = [&](Vector K, Mismatch reason) {
                failure = reason;
                factor(K, g);
                check(spd::inverse(K.data(), g, g));
                return K;
            };
            auto P = inverse(joint, Mismatch::genomic);
            const auto Q = inverse(A22, Mismatch::pedigree);
            for (size_t i = 0; i < P.size(); ++i)
                P[i] = blend.tau * P[i] + (1 - blend.omega) * Q[i];
            joint = inverse(std::move(P), Mismatch::genomic);
            for (size_t i = 0; i < g; ++i)
                for (size_t j = 0; j < i; ++j)
                    joint[j * g + i] = joint[i * g + j];
        }
        // Genotyped individuals take the joint relationship G*. With
        // B = A22^-1 A21 the others get H21 = G* B and H11 = A11 + B'(G* - A22) B.
        std::vector<char> typed(n);
        for (size_t i = 0; i < g; ++i) {
            require(genotyped[i] < n && !typed[genotyped[i]]);
            typed[genotyped[i]] = 1;
        }
        Indices others;
        for (size_t i = 0; i < n; ++i)
            if (!typed[i])
                others.push_back(i);
        const size_t m = others.size();
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j < g; ++j)
                A[genotyped[i] * n + genotyped[j]] = (joint[i * g + j] + joint[j * g + i]) / 2;
        if (m) {
            Vector B(area(g, m)), change(B.size());
            for (size_t i = 0; i < g; ++i)
                for (size_t j = 0; j < m; ++j)
                    B[i * m + j] = A[genotyped[i] * n + others[j]];
            for (bool transpose : {false, true})
                spd::solve(root.data(), g, g, B.data(), m, m, transpose);
            for (size_t i = 0; i < joint.size(); ++i)
                joint[i] -= A22[i];
            using namespace linalg;
            gemm(Trans_No, Trans_No, g, m, g, 1, joint.data(), g, B.data(), m, 0, change.data(), m);
            for (size_t i = 0; i < g; ++i)
                for (size_t j = 0; j < m; ++j) {
                    const size_t r = genotyped[i], c = others[j];
                    A[r * n + c] = A[c * n + r] = A[r * n + c] + change[i * m + j];
                }
            // The lower triangle only, in bands of rows.
            constexpr size_t band = 128;
            Vector part(area(std::min(band, m), m));
            for (size_t first = 0; first < m; first += band) {
                const size_t rows = std::min(band, m - first), columns = first + rows;
                gemm(Trans_Yes,
                     Trans_No,
                     rows,
                     columns,
                     g,
                     1,
                     &B[first],
                     m,
                     change.data(),
                     m,
                     0,
                     part.data(),
                     m);
                for (size_t i = 0; i < rows; ++i)
                    for (size_t j = 0; j <= first + i; ++j) {
                        const size_t r = others[first + i], c = others[j];
                        A[r * n + c] = A[c * n + r] = A[r * n + c] + part[i * m + j];
                    }
            }
        }
        failure = Mismatch::none;
    });
}

n4m_status_t single_step(const Triplets& inverse,
                         size_t n,
                         const Vector& G,
                         const Indices& genotyped,
                         const Blend& blend,
                         Triplets& result,
                         Mismatch& failure) noexcept {
    failure = Mismatch::none;
    return guarded([&] {
        const size_t g = genotyped.size(), m = n - g;
        require(g && g <= n && area(g, g) == G.size()
                && inverse.rows.size() == inverse.values.size()
                && inverse.columns.size() == inverse.values.size());
        // The genotyped individuals last, in the order of G.
        Indices place(n, unknown);
        for (size_t i = 0; i < g; ++i) {
            require(genotyped[i] < n && place[genotyped[i]] == unknown);
            place[genotyped[i]] = m + i;
        }
        for (size_t i = 0, next = 0; i < n; ++i)
            if (place[i] == unknown)
                place[i] = next++;
        Triplets moved{{}, {}, inverse.values};
        for (size_t e = 0; e < inverse.values.size(); ++e) {
            require(inverse.rows[e] < n && inverse.columns[e] < n);
            const size_t i = place[inverse.rows[e]], j = place[inverse.columns[e]];
            moved.rows.push_back(std::max(i, j));
            moved.columns.push_back(std::min(i, j));
        }
        failure = Mismatch::pedigree;
        Vector Q(area(g, g)), A22;
        {
            sparse::Factor whole;
            whole.analyse(n, moved.rows, moved.columns, g);
            require(whole.factor(moved.values) && whole.remains() >= 1e-12);
            A22 = whole.tail(g);
        }
        spd::syrk(g, g, 1, A22.data(), g, 0, Q.data(), g);
        check(spd::inverse(A22.data(), g, g));
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j < i; ++j)
                A22[j * g + i] = A22[i * g + j];
        Vector P = blended(A22, G, g, blend, failure);
        factor(P, g);
        check(spd::inverse(P.data(), g, g));
        if (blend.tau != 1 || blend.omega != 1) {
            Vector both(P.size());
            for (size_t i = 0; i < P.size(); ++i)
                both[i] = blend.tau * P[i] + (1 - blend.omega) * Q[i];
            factor(both, g);
        }
        for (size_t i = 0; i < P.size(); ++i)
            P[i] = blend.tau * P[i] - blend.omega * Q[i];
        Triplets out;
        for (size_t e = 0; e < moved.values.size(); ++e)
            if (moved.columns[e] >= m)
                P[(moved.rows[e] - m) * g + moved.columns[e] - m] += moved.values[e];
            else {
                out.rows.push_back(std::max(inverse.rows[e], inverse.columns[e]));
                out.columns.push_back(std::min(inverse.rows[e], inverse.columns[e]));
                out.values.push_back(moved.values[e]);
            }
        for (size_t i = 0; i < g; ++i)
            for (size_t j = 0; j <= i; ++j) {
                out.rows.push_back(std::max(genotyped[i], genotyped[j]));
                out.columns.push_back(std::min(genotyped[i], genotyped[j]));
                out.values.push_back(P[i * g + j]);
            }
        // By row, then column.
        Indices by(out.values.size());
        std::iota(by.begin(), by.end(), size_t{0});
        std::sort(by.begin(), by.end(), [&](size_t a, size_t b) {
            return std::tie(out.rows[a], out.columns[a]) < std::tie(out.rows[b], out.columns[b]);
        });
        result = {};
        for (size_t e : by) {
            result.rows.push_back(out.rows[e]);
            result.columns.push_back(out.columns[e]);
            result.values.push_back(out.values[e]);
        }
        failure = Mismatch::none;
    });
}
}  // namespace n4m::core::genomic
