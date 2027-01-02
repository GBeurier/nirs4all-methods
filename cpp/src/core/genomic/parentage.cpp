// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "parentage.hpp"

#include <array>
#include <limits>
#include <map>
#include <set>

#include "internal.hpp"
namespace n4m::core::genomic {
namespace {
constexpr size_t states = 3;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
using Three = std::array<double, states>;
using Nine = std::array<double, states * states>;
using Pair = std::pair<size_t, size_t>;

constexpr double impossible = -std::numeric_limits<double>::infinity();

// The calculation adds logarithms. Hundreds of offspring would underflow any
// product, and a later factor can favour what an earlier one made tiny.
// Replaces logs by probabilities. Returns the log of their sum.
double normalize(double* v, size_t n) {
    const double top = *std::max_element(v, v + n);
    if (top == impossible) {
        std::fill(v, v + n, 0);
        return top;
    }
    double sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += v[i] = v[i] == top ? 1 : std::exp(v[i] - top);
    for (size_t i = 0; i < n; ++i)
        v[i] /= sum;
    return top + std::log(sum);
}

struct Calling {
    double error;
    // Probability of the true dose x of an offspring.
    static double transmit(size_t x, size_t mother, size_t father) {
        const double a = number(mother) / 2, b = number(father) / 2;
        return x == 2 ? a * b : x == 0 ? (1 - a) * (1 - b) : a * (1 - b) + (1 - a) * b;
    }
    double observe(size_t x, size_t mother, size_t father) const {
        const double t = transmit(x, mother, father);
        return (1 - error) * t + error / 2 * (1 - t);
    }
    double wrong(size_t x, size_t mother, size_t father) const {
        const double p = observe(x, mother, father);
        return p > 0 ? error / 2 * (1 - transmit(x, mother, father)) / p : 0;
    }
};

// One marker: a prior per parent and one table per pair of crossed parents,
// all as logarithms.
struct Model {
    size_t n = 0;
    std::vector<Three> prior;
    std::vector<Pair> pairs;   // first < second, sorted
    std::vector<Nine> factor;  // first + 3*second
};
struct Beliefs {
    std::vector<Three> parent;
    std::vector<Nine> pair;
    std::vector<char> inconsistent;  // per parent
    double log_likelihood = 0;
    bool converged = true;
};

// Variable elimination. Clique k holds the k-th eliminated parent, then its
// remaining neighbours in the order of their own elimination.
struct Elimination {
    struct Clique {
        Indices members;
        size_t size = 1;                               // entries of the table
        size_t up = SIZE_MAX;                          // clique that receives the message
        Indices strides;                               // of the message in the table of `up`
        std::vector<std::pair<size_t, size_t>> pairs;  // pair, position of its other parent
    };
    std::vector<Clique> cliques;
    size_t largest = 0;

    Elimination(size_t n, const std::vector<Pair>& pairs) : cliques(n) {
        std::vector<std::set<size_t>> near(n);
        for (auto [a, b] : pairs) {
            near[a].insert(b);
            near[b].insert(a);
        }
        // Fewest neighbours first, then the lowest row.
        std::set<Pair> queue;
        for (size_t i = 0; i < n; ++i)
            queue.emplace(near[i].size(), i);
        Indices position(n);
        for (size_t k = 0; k < n; ++k) {
            const size_t v = queue.begin()->second;
            queue.erase(queue.begin());
            position[v] = k;
            auto& clique = cliques[k];
            clique.members.assign(1, v);
            clique.members.insert(clique.members.end(), near[v].begin(), near[v].end());
            largest = std::max(largest, clique.members.size());
            for (size_t a : near[v]) {
                queue.erase({near[a].size(), a});
                near[a].erase(v);
                for (size_t b : near[v])
                    if (a != b)
                        near[a].insert(b);
                queue.emplace(near[a].size(), a);
            }
            if (largest > largest_clique)
                return;
        }
        for (auto& clique : cliques) {
            auto& m = clique.members;
            std::sort(m.begin() + 1, m.end(), [&](size_t a, size_t b) {
                return position[a] < position[b];
            });
            for (size_t i = 0; i < m.size(); ++i)
                clique.size *= states;
        }
        for (auto& clique : cliques)
            if (clique.members.size() > 1) {
                clique.up = position[clique.members[1]];
                clique.strides = strides(cliques[clique.up].members,
                                         {clique.members.begin() + 1, clique.members.end()});
            }
        for (size_t e = 0; e < pairs.size(); ++e) {
            auto [a, b] = pairs[e];
            if (position[a] > position[b])
                std::swap(a, b);
            auto& clique = cliques[position[a]];
            const auto place = std::find(clique.members.begin(), clique.members.end(), b);
            clique.pairs.emplace_back(e, static_cast<size_t>(place - clique.members.begin()));
        }
    }
    // Step of each member of `full` in a table over `part`, zero if absent.
    static Indices strides(const Indices& full, const Indices& part) {
        Indices out(full.size());
        size_t step = 1;
        for (size_t v : part) {
            out[static_cast<size_t>(std::find(full.begin(), full.end(), v) - full.begin())] = step;
            step *= states;
        }
        return out;
    }
    // Visit a table with the matching entry of a smaller one.
    template<class F>
    static void walk(const Indices& strides, F visit) {
        size_t size = 1;
        bool same = true;
        for (size_t step : strides) {
            same &= step == size;
            size *= states;
        }
        if (same) {
            for (size_t i = 0; i < size; ++i)
                visit(i, i);
            return;
        }
        std::array<size_t, largest_clique> digit{};
        size_t entry = 0, other = 0, k = 0;
        do {
            visit(entry++, other);
            for (k = 0; k < strides.size(); ++k) {
                other += strides[k];
                if (++digit[k] < states)
                    break;
                digit[k] = 0;
                other -= states * strides[k];
            }
        } while (k < strides.size());
    }

    // Table of one parent and its neighbours, one neighbour after the other.
    static Vector joint(const Clique& clique, const Model& model) {
        const size_t v = clique.members[0];
        Vector t(model.prior[v].begin(), model.prior[v].end());
        t.reserve(clique.size);
        for (size_t place = 1; place < clique.members.size(); ++place) {
            const size_t block = t.size();
            t.resize(block * states);
            const Nine* f = nullptr;
            for (auto [e, at] : clique.pairs)
                if (at == place)
                    f = &model.factor[e];
            // The factor is symmetric in the two parents.
            for (size_t s = states; s-- > 0;)
                for (size_t i = 0; i < block; ++i)
                    t[s * block + i] = t[i] + (f ? (*f)[i % states + states * s] : 0);
        }
        return t;
    }
    // Marginals of the pairs and of the parent itself, in the reverse order.
    static Three marginals(const Clique& clique, Vector t, std::vector<Nine>& pairs) {
        for (size_t place = clique.members.size(); place-- > 1;) {
            const size_t block = t.size() / states;
            Nine f{};
            for (size_t s = 0; s < states; ++s)
                for (size_t i = 0; i < block; ++i)
                    f[i % states + states * s] += t[s * block + i];
            for (auto [e, at] : clique.pairs)
                if (at == place)
                    pairs[e] = f;
            for (size_t s = 1; s < states; ++s)
                for (size_t i = 0; i < block; ++i)
                    t[i] += t[s * block + i];
            t.resize(block);
        }
        return {t[0], t[1], t[2]};
    }

    void run(const Model& model, Beliefs& out) const {
        const size_t n = cliques.size();
        std::vector<Vector> table(n), received(n);
        // Upwards, a table becomes the probability of its parent given the
        // neighbours, and the message the log sum for each of their states.
        for (size_t k = 0; k < n; ++k) {
            const auto& clique = cliques[k];
            auto& t = table[k] = joint(clique, model);
            for (size_t i = 0; i < received[k].size(); ++i)
                t[i] += received[k][i];
            received[k] = {};
            Vector message(t.size() / states);
            for (size_t j = 0; j < message.size(); ++j)
                message[j] = normalize(&t[states * j], states);
            if (clique.up == SIZE_MAX) {
                out.log_likelihood += message[0];
                continue;
            }
            auto& up = received[clique.up];
            up.resize(cliques[clique.up].size);
            walk(clique.strides, [&](size_t i, size_t j) {
                up[i] += message[j];
            });
        }
        // Downwards, multiply by the probability of the neighbours.
        for (size_t k = n; k-- > 0;) {
            const auto& clique = cliques[k];
            auto& t = table[k];
            const size_t v = clique.members[0];
            if (clique.up != SIZE_MAX) {
                Vector whole(t.size() / states);
                const auto& up = table[clique.up];
                walk(clique.strides, [&](size_t i, size_t j) {
                    whole[j] += up[i];
                });
                for (size_t i = 0; i < t.size(); ++i)
                    t[i] *= whole[i / states];
                out.inconsistent[v] = out.inconsistent[clique.members[1]];
            } else
                out.inconsistent[v] = t[0] + t[1] + t[2] == 0;
            out.parent[v] = marginals(clique, t, out.pair);
        }
    }
};

// Loopy belief propagation (Pearl 1988), one parent after the other.
void propagate(const Model& model, Beliefs& out) {
    struct Link {
        size_t pair, other;
        bool first;
    };
    std::vector<std::vector<Link>> links(model.n);
    for (size_t e = 0; e < model.pairs.size(); ++e) {
        auto [a, b] = model.pairs[e];
        links[a].push_back({e, b, true});
        links[b].push_back({e, a, false});
    }
    // Log message to the first and to the second parent of each pair, and what
    // each parent believes without this pair. The largest value is zero.
    std::vector<std::array<Three, 2>> message(model.pairs.size()), cavity = message;
    auto centre = [](Three& v) {
        const double top = *std::max_element(v.begin(), v.end());
        for (double& x : v)
            x -= top;
    };
    auto visit = [&](size_t i) {
        const auto& near = links[i];
        std::vector<Three> before(1, model.prior[i]);
        for (const auto& link : near) {
            before.push_back(before.back());
            for (size_t s = 0; s < states; ++s)
                before.back()[s] += message[link.pair][!link.first][s];
        }
        out.parent[i] = before.back();
        normalize(out.parent[i].data(), states);
        Three after{};
        for (size_t k = near.size(); k-- > 0;) {
            auto& c = cavity[near[k].pair][!near[k].first];
            for (size_t s = 0; s < states; ++s) {
                c[s] = before[k][s] + after[s];
                after[s] += message[near[k].pair][!near[k].first][s];
            }
            centre(c);
        }
    };
    double change = 1;
    constexpr int sweeps = 2000, undamped = 100;
    constexpr double tolerance = 1e-11;
    for (int sweep = 0; sweep < sweeps && change > tolerance; ++sweep) {
        change = 0;
        // Averaging two sweeps breaks oscillations and keeps the solution.
        const double keep = sweep < undamped ? 0 : .5;
        for (size_t i = 0; i < model.n; ++i) {
            visit(i);
            for (const auto& link : links[i]) {
                const auto& f = model.factor[link.pair];
                const auto& c = cavity[link.pair][!link.first];
                Three next;
                for (size_t b = 0; b < states; ++b) {
                    Three sum;
                    for (size_t a = 0; a < states; ++a)
                        sum[a] = c[a] + (link.first ? f[a + states * b] : f[b + states * a]);
                    next[b] = normalize(sum.data(), states);
                }
                centre(next);
                auto& old = message[link.pair][link.first];
                for (size_t s = 0; s < states; ++s) {
                    next[s] = keep * old[s] + (1 - keep) * next[s];
                    change = std::max(change,
                                      std::abs(next[s] - old[s]) / std::max(1., std::abs(next[s])));
                }
                old = next;
            }
        }
    }
    out.converged = change <= tolerance;
    for (size_t i = 0; i < model.n; ++i)
        visit(i);
    for (size_t e = 0; e < model.pairs.size(); ++e) {
        auto& f = out.pair[e];
        for (size_t i = 0; i < f.size(); ++i)
            f[i] = model.factor[e][i] + cavity[e][0][i % states] + cavity[e][1][i / states];
        normalize(f.data(), f.size());
    }
}
}  // namespace

n4m_status_t parentage(const Calls& calls,
                       const std::vector<Offspring>& offspring,
                       size_t n,
                       const Transmission& options,
                       Parentage& result) noexcept {
    result.clique = 0;
    return guarded([&] {
        const size_t rows = calls.samples, markers = calls.markers;
        require(calls.valid() && n && offspring.size() == rows && options.error >= 0
                && options.error <= .5 && (options.error > 0 || !options.approximate)
                && options.inbreeding >= 0 && options.inbreeding <= 1);
        const Calling calling{options.error};
        Parentage out;
        for (auto& p : out.probability)
            p.assign(area(n, markers), nan);
        out.inconsistent.resize(area(n, markers));
        out.call_error.assign(area(rows, markers), nan);
        out.frequency.assign(markers, nan);
        if (!options.approximate)
            out.log_likelihood.assign(markers, 0);
        out.converged.assign(markers, 1);

        // Rows of the same two parents share one table.
        std::map<Pair, size_t> numbers;
        for (auto o : offspring) {
            require(o.mother < n && o.father < n);
            if (o.mother != o.father)
                numbers.emplace(std::minmax(o.mother, o.father), 0);
        }
        std::vector<Pair> all;
        for (auto& item : numbers) {
            item.second = all.size();
            all.push_back(item.first);
        }
        Indices number_of;
        for (auto o : offspring)
            number_of.push_back(o.mother == o.father ? SIZE_MAX
                                                     : numbers.at(std::minmax(o.mother, o.father)));
        auto plan = [&](const std::vector<Pair>& pairs) {
            Elimination e(n, pairs);
            out.clique = std::max(out.clique, e.largest);
            if (e.largest > largest_clique) {
                result.clique = e.largest;
                throw N4M_ERR_UNSUPPORTED;
            }
            return e;
        };
        Model model;
        model.n = n;
        Elimination elimination(0, {});

        Nine log_table[states];
        for (size_t x = 0; x < states; ++x)
            for (size_t a = 0; a < states; ++a)
                for (size_t b = 0; b < states; ++b)
                    log_table[x][a + states * b] = std::log(calling.observe(x, a, b));
        for (size_t j = 0; j < markers; ++j) {
            double sum = 0, count = 0;
            std::vector<std::array<size_t, states>> seen(all.size()), selfed(n);
            std::vector<char> active(all.size());
            for (size_t i = 0; i < rows; ++i) {
                const double x = calls(i, j);
                if (std::isnan(x))
                    continue;
                require(x == 0 || x == 1 || x == 2);
                const auto dose = static_cast<size_t>(x);
                sum += x;
                ++count;
                if (number_of[i] == SIZE_MAX)
                    ++selfed[offspring[i].mother][dose];
                else {
                    ++seen[number_of[i]][dose];
                    active[number_of[i]] = 1;
                }
            }
            if (count == 0)
                continue;
            const double p = sum / (2 * count), q = 1 - p, f = options.inbreeding;
            out.frequency[j] = p;
            std::vector<Pair> pairs;
            Indices place(all.size());
            for (size_t e = 0; e < all.size(); ++e)
                if (active[e]) {
                    place[e] = pairs.size();
                    pairs.push_back(all[e]);
                }
            if (!options.approximate && (pairs != model.pairs || elimination.cliques.empty()))
                elimination = plan(pairs);
            model.pairs = pairs;
            auto add = [&](auto& table, const std::array<size_t, states>& counts, auto entry) {
                for (size_t x = 0; x < states; ++x)
                    if (counts[x])
                        for (size_t s = 0; s < table.size(); ++s)
                            table[s] += number(counts[x]) * log_table[x][entry(s)];
            };
            const Three founder{q * q + f * p * q, 2 * p * q * (1 - f), p * p + f * p * q};
            model.prior.assign(n, founder);
            for (size_t i = 0; i < n; ++i) {
                auto& prior = model.prior[i];
                for (double& v : prior)
                    v = std::log(v);
                add(prior, selfed[i], [](size_t s) {
                    return s + states * s;
                });
            }
            model.factor.assign(pairs.size(), Nine{});
            for (size_t e = 0; e < all.size(); ++e)
                if (active[e]) {
                    add(model.factor[place[e]], seen[e], [](size_t s) {
                        return s;
                    });
                }
            Beliefs beliefs;
            beliefs.parent.resize(n);
            beliefs.pair.resize(pairs.size());
            beliefs.inconsistent.resize(n);
            if (options.approximate)
                propagate(model, beliefs);
            else {
                elimination.run(model, beliefs);
                out.log_likelihood[j] = beliefs.log_likelihood;
            }
            out.converged[j] = beliefs.converged;
            auto usable = [&](size_t i) {
                return beliefs.converged && !beliefs.inconsistent[i];
            };
            for (size_t i = 0; i < n; ++i) {
                out.inconsistent[i * markers + j] = static_cast<uint8_t>(beliefs.inconsistent[i]);
                if (usable(i))
                    for (size_t s = 0; s < states; ++s)
                        out.probability[s][i * markers + j] = beliefs.parent[i][s];
            }
            for (size_t i = 0; i < rows; ++i) {
                const double x = calls(i, j);
                const auto o = offspring[i];
                if (std::isnan(x) || !usable(o.mother))
                    continue;
                const auto dose = static_cast<size_t>(x);
                double wrong = 0;
                for (size_t a = 0; a < states; ++a)
                    if (number_of[i] == SIZE_MAX)
                        wrong += beliefs.parent[o.mother][a] * calling.wrong(dose, a, a);
                    else
                        for (size_t b = 0; b < states; ++b)
                            wrong += beliefs.pair[place[number_of[i]]][a + states * b]
                                     * calling.wrong(dose, a, b);
                out.call_error[i * markers + j] = wrong;
            }
        }
        result = std::move(out);
    });
}
}  // namespace n4m::core::genomic
