// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>

#include "linalg.hpp"
#include "spd.hpp"

namespace n4m::core::sparse {
namespace {
constexpr size_t none = SIZE_MAX;
void require(bool ok) {
    if (!ok)
        throw N4M_ERR_INVALID_ARGUMENT;
}
double number(size_t i) {
    return static_cast<double>(i);
}

// Variables grouped by degree, with a moving lower bound.
class Queue {
    Indices head, next, previous, at;
    size_t low = 0;

public:
    explicit Queue(size_t n) : head(n + 1, none), next(n, none), previous(n, none), at(n, none) {
    }
    void insert(size_t i, size_t degree) {
        at[i] = degree;
        previous[i] = none;
        next[i] = head[degree];
        if (next[i] != none)
            previous[next[i]] = i;
        head[degree] = i;
        low = std::min(low, degree);
    }
    void remove(size_t i) {
        if (next[i] != none)
            previous[next[i]] = previous[i];
        (previous[i] == none ? head[at[i]] : next[previous[i]]) = next[i];
    }
    size_t pop() {
        while (head[low] == none)
            ++low;
        const size_t i = head[low];
        remove(i);
        return i;
    }
};
}  // namespace

Indices minimum_degree(std::vector<Indices> near) {
    const size_t n = near.size();
    // An eliminated variable becomes an element, the clique of its remaining
    // neighbours. `weight` counts the variables merged into one, zero once
    // eliminated or merged.
    std::vector<Indices> within(n), element(n), members(n);
    Indices weight(n, 1), degree(n), size(n), outside(n), seen(n, none), mark(n, none), order;
    std::vector<char> absorbed(n);
    Queue queue(n);
    // Variables linked to many others go last by degree, out of the graph.
    const auto many = 16 + static_cast<size_t>(std::sqrt(number(n)));
    Indices last;
    for (size_t i = n; i-- > 0;) {
        if (near[i].size() > many) {
            last.push_back(i);
            weight[i] = 0;
            continue;
        }
        members[i] = {i};
    }
    std::stable_sort(last.begin(), last.end(), [&](size_t i, size_t j) {
        return near[i].size() < near[j].size();
    });
    for (size_t i = n; i-- > 0;)
        if (weight[i]) {
            auto& list = near[i];
            list.erase(std::remove_if(list.begin(),
                                      list.end(),
                                      [&](size_t v) {
                                          return !weight[v];
                                      }),
                       list.end());
            degree[i] = list.size();
            queue.insert(i, degree[i]);
        }
    const size_t live = n - last.size();
    order.reserve(n);
    auto eliminate = [&](size_t i) {
        order.insert(order.end(), members[i].begin(), members[i].end());
        weight[i] = 0;
        Indices().swap(near[i]);
        Indices().swap(within[i]);
        Indices().swap(members[i]);
    };
    std::vector<std::pair<size_t, size_t>> hashes;
    while (order.size() < live) {
        const size_t p = queue.pop();
        mark[p] = p;
        Indices clique;
        size_t total = 0;
        auto gather = [&](const Indices& list) {
            for (auto v : list)
                if (weight[v] && mark[v] != p) {
                    mark[v] = p;
                    clique.push_back(v);
                    total += weight[v];
                    queue.remove(v);
                }
        };
        gather(near[p]);
        for (auto e : within[p])
            if (!absorbed[e]) {
                gather(element[e]);
                absorbed[e] = 1;
                Indices().swap(element[e]);
            }
        eliminate(p);
        for (auto i : clique)
            for (auto e : within[i])
                if (!absorbed[e]) {
                    if (seen[e] != p) {
                        seen[e] = p;
                        outside[e] = size[e];
                    }
                    outside[e] -= weight[i];
                }
        hashes.clear();
        for (auto i : clique) {
            size_t rest = 0, hash = 0;
            auto& es = within[i];
            es.erase(std::remove_if(es.begin(),
                                    es.end(),
                                    [&](size_t e) {
                                        if (absorbed[e] || !outside[e])
                                            return true;
                                        rest += outside[e];
                                        hash += e;
                                        return false;
                                    }),
                     es.end());
            auto& vs = near[i];
            vs.erase(std::remove_if(vs.begin(),
                                    vs.end(),
                                    [&](size_t v) {
                                        if (!weight[v] || mark[v] == p)
                                            return true;
                                        rest += weight[v];
                                        hash += v;
                                        return false;
                                    }),
                     vs.end());
            if (!rest) {
                // No neighbour outside the clique, eliminated at no extra fill.
                total -= weight[i];
                eliminate(i);
                continue;
            }
            es.push_back(p);
            degree[i] += total;
            outside[i] = rest;
            hashes.emplace_back(hash, i);
        }
        // Variables with the same neighbours stay together.
        std::sort(hashes.begin(), hashes.end());
        for (size_t a = 0; a + 1 < hashes.size(); ++a)
            if (hashes[a].first == hashes[a + 1].first)
                for (size_t i : {hashes[a].second, hashes[a + 1].second})
                    std::sort(within[i].begin(), within[i].end());
        for (size_t a = 0; a < hashes.size(); ++a) {
            const size_t i = hashes[a].second;
            if (!weight[i])
                continue;
            for (size_t b = a + 1; b < hashes.size() && hashes[b].first == hashes[a].first; ++b) {
                const size_t j = hashes[b].second;
                if (!weight[j] || near[i] != near[j] || within[i] != within[j])
                    continue;
                weight[i] += weight[j];
                weight[j] = 0;
                members[i].insert(members[i].end(), members[j].begin(), members[j].end());
                Indices().swap(members[j]);
                Indices().swap(near[j]);
                Indices().swap(within[j]);
            }
        }
        for (auto i : clique)
            if (weight[i]) {
                element[p].push_back(i);
                const size_t others = total - weight[i];
                degree[i] = std::min({degree[i] - std::min(degree[i], weight[i]),
                                      outside[i] + others,
                                      live - order.size() - weight[i]});
                queue.insert(i, degree[i]);
            }
        size[p] = total;
        absorbed[p] = !total;
    }
    order.insert(order.end(), last.begin(), last.end());
    return order;
}

Factor::Node Factor::node(size_t s) const {
    return {first[s],
            first[s + 1] - first[s],
            row_start[s + 1] - row_start[s],
            rows.data() + row_start[s],
            values.data() + offset[s]};
}

// Parents and sizes from the rows of the supernodes.
void Factor::link() {
    const size_t count = first.size() - 1;
    position.resize(n);
    owner.resize(n);
    for (size_t i = 0; i < n; ++i)
        position[order[i]] = i;
    for (size_t s = 0; s < count; ++s)
        std::fill(owner.begin() + static_cast<std::ptrdiff_t>(first[s]),
                  owner.begin() + static_cast<std::ptrdiff_t>(first[s + 1]),
                  s);
    parent.assign(count, none);
    relative.assign(rows.size(), none);
    Indices held(count);
    size_t live = 0;
    workspace_ = 0;
    for (size_t s = 0; s < count; ++s) {
        const size_t width = first[s + 1] - first[s], height = row_start[s + 1] - row_start[s];
        live += height * height;
        workspace_ = std::max(workspace_, live);
        live -= held[s];
        if (height == width) {
            live -= height * height;
            continue;
        }
        const size_t* r = rows.data() + row_start[s] + width;
        const size_t p = parent[s] = owner[*r];
        held[p] += height * height;
        const size_t *from = rows.data() + row_start[p], *to = rows.data() + row_start[p + 1],
                     *q = from;
        for (size_t i = width; i < height; ++i, ++r) {
            q = std::lower_bound(q, to, *r);
            require(q != to && *q == *r);
            relative[row_start[s] + i] = static_cast<size_t>(q - from);
        }
    }
    stored_ = offset.back();
    workspace_ += stored_;
}

void Factor::analyse(size_t size, const Indices& below, const Indices& columns, size_t last) {
    *this = {};
    n = size;
    require(n && last <= n && below.size() == columns.size());
    const size_t inner = n - last;
    {
        std::vector<Indices> near(inner);
        for (size_t e = 0; e < below.size(); ++e) {
            const size_t i = below[e], j = columns[e];
            require(i < n && j <= i);
            if (i < inner && i != j) {
                near[i].push_back(j);
                near[j].push_back(i);
            }
        }
        for (auto& list : near) {
            std::sort(list.begin(), list.end());
            list.erase(std::unique(list.begin(), list.end()), list.end());
        }
        order = minimum_degree(std::move(near));
    }
    for (size_t i = inner; i < n; ++i)
        order.push_back(i);
    position.resize(n);
    // Entries of each row left of the diagonal, in elimination order.
    std::vector<Indices> left(n);
    auto spread = [&]() {
        for (size_t i = 0; i < n; ++i) {
            position[order[i]] = i;
            left[i].clear();
        }
        for (size_t e = 0; e < below.size(); ++e) {
            const size_t a = position[below[e]], b = position[columns[e]];
            if (a != b)
                left[std::max(a, b)].push_back(std::min(a, b));
        }
        for (size_t i = inner; i < n; ++i)
            for (size_t j = inner; j < i; ++j)
                left[i].push_back(j);
    };
    spread();
    // Elimination tree (Liu 1990) and, by walking each row up the tree, the
    // number of entries of each column of the factor.
    Indices up(n, none), ancestor(n, none), heights(n, 1), visited(n, none);
    for (size_t i = 0; i < n; ++i)
        for (size_t j : left[i])
            while (j != none && j < i) {
                const size_t next = ancestor[j];
                ancestor[j] = i;
                if (next == none)
                    up[j] = i;
                j = next;
            }
    auto measure = [&]() {
        std::fill(heights.begin(), heights.end(), 1);
        std::fill(visited.begin(), visited.end(), none);
        for (size_t i = 0; i < n; ++i) {
            visited[i] = i;
            for (size_t j : left[i])
                for (; visited[j] != i; j = up[j]) {
                    visited[j] = i;
                    ++heights[j];
                }
        }
    };
    measure();
    // Children before parents, the one with the largest front last, so that it
    // can share the front of its parent. The trailing rows stay last.
    {
        std::vector<Indices> children(n);
        Indices roots, widest = heights, next;
        for (size_t i = 0; i < n; ++i)
            if (up[i] == none)
                roots.push_back(i);
            else {
                widest[up[i]] = std::max(widest[up[i]], widest[i]);
                children[up[i]].push_back(i);
            }
        auto sort = [&](Indices& list) {
            std::stable_sort(list.begin(), list.end(), [&](size_t a, size_t b) {
                const bool x = a >= inner, y = b >= inner;
                return x == y ? widest[a] < widest[b] : y;
            });
        };
        sort(roots);
        next.reserve(n);
        std::vector<std::pair<size_t, size_t>> path;
        for (size_t root : roots) {
            path.emplace_back(root, 0);
            while (!path.empty()) {
                auto& [i, child] = path.back();
                if (!child)
                    sort(children[i]);
                if (child < children[i].size()) {
                    const size_t c = children[i][child++];
                    path.emplace_back(c, 0);
                } else {
                    next.push_back(i);
                    path.pop_back();
                }
            }
        }
        Indices rank(n), old_up = up, old_order = order;
        for (size_t k = 0; k < n; ++k)
            rank[next[k]] = k;
        for (size_t k = 0; k < n; ++k) {
            order[k] = old_order[next[k]];
            const size_t u = old_up[next[k]];
            up[k] = u == none ? none : rank[u];
        }
        spread();
        measure();
    }
    // Supernodes, then merge a child with its parent when the larger front costs
    // less than two. The cost counts products, a copy of the front as two products
    // per element and the calls as a thousand products.
    struct Group {
        size_t first, last;
    };
    auto cost = [&](size_t width, size_t height) {
        const double w = number(width), h = number(height);
        return (w + 2) * h * h + 1000;
    };
    std::vector<Group> groups;
    for (size_t start = 0, end; start < n; start = end) {
        for (end = start + 1; end < n && up[end - 1] == end && heights[end - 1] == heights[end] + 1;
             ++end) {
        }
        Group next{start, end};
        while (!groups.empty()) {
            const auto child = groups.back();
            const size_t u = up[child.last - 1];
            if (u == none || u >= next.last)
                break;
            const size_t a = child.last - child.first, b = next.last - next.first;
            const size_t below_child = heights[child.last - 1] - 1,
                         below_parent = heights[next.last - 1] - 1;
            if (cost(a + b, a + b + below_parent)
                > cost(a, a + below_child) + cost(b, b + below_parent))
                break;
            next.first = child.first;
            groups.pop_back();
        }
        groups.push_back(next);
    }
    for (auto& g : groups)
        first.push_back(g.first);
    first.push_back(n);
    std::vector<Indices> beneath(n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j : left[i])
            beneath[j].push_back(i);
    std::vector<Indices> children(groups.size());
    Indices group(n);
    for (size_t s = 0; s < groups.size(); ++s)
        for (size_t j = first[s]; j < first[s + 1]; ++j)
            group[j] = s;
    row_start = {0};
    offset = {0};
    std::fill(visited.begin(), visited.end(), none);
    for (size_t s = 0; s < groups.size(); ++s) {
        const size_t start = rows.size(), stop = first[s + 1];
        for (size_t j = first[s]; j < stop; ++j)
            rows.push_back(j);
        auto add = [&](size_t i) {
            if (i >= stop && visited[i] != s) {
                visited[i] = s;
                rows.push_back(i);
            }
        };
        for (size_t j = first[s]; j < stop; ++j)
            for (size_t i : beneath[j])
                add(i);
        for (size_t c : children[s])
            for (size_t k = row_start[c]; k < row_start[c + 1]; ++k)
                add(rows[k]);
        const size_t width = stop - first[s], height = rows.size() - start;
        std::sort(rows.begin() + static_cast<std::ptrdiff_t>(start + width), rows.end());
        if (height > width)
            children[group[rows[start + width]]].push_back(s);
        row_start.push_back(rows.size());
        offset.push_back(offset.back() + width * height);
    }
    link();
    place.resize(below.size());
    for (size_t e = 0; e < place.size(); ++e) {
        size_t i = position[below[e]], j = position[columns[e]];
        if (i < j)
            std::swap(i, j);
        const size_t s = owner[j];
        const auto from = rows.begin() + static_cast<std::ptrdiff_t>(row_start[s]),
                   to = rows.begin() + static_cast<std::ptrdiff_t>(row_start[s + 1]);
        const auto row = static_cast<size_t>(std::lower_bound(from, to, i) - from);
        place[e] = offset[s] + row * (first[s + 1] - first[s]) + j - first[s];
    }
}

bool Factor::factor(const Vector& entries) {
    require(entries.size() == place.size());
    values.assign(stored_, 0);
    for (size_t e = 0; e < entries.size(); ++e)
        values[place[e]] += entries[e];
    const size_t count = first.size() - 1;
    Vector diagonal;
    diagonal.reserve(n);
    remains_ = 1;
    for (size_t s = 0; s < count; ++s)
        for (size_t i = 0; i < first[s + 1] - first[s]; ++i)
            diagonal.push_back(values[offset[s] + i * (first[s + 1] - first[s] + 1)]);
    // Fronts whose Schur complement waits for the parent, a stack by postorder.
    std::vector<std::pair<size_t, Vector>> waiting;
    for (size_t s = 0; s < count; ++s) {
        const auto [start, width, height, list, block] = node(s);
        double* own = values.data() + offset[s];
        Vector front(height * height);
        for (size_t i = 0; i < height; ++i)
            std::copy_n(own + i * width, std::min(width, i + 1), front.data() + i * height);
        while (!waiting.empty() && parent[waiting.back().first] == s) {
            const auto& [c, child] = waiting.back();
            const auto inner = node(c);
            const size_t* to = relative.data() + row_start[c];
            for (size_t i = inner.width; i < inner.height; ++i) {
                const double* from = child.data() + i * inner.height;
                double* target = front.data() + to[i] * height;
                for (size_t j = inner.width; j <= i; ++j)
                    target[to[j]] += from[j];
            }
            waiting.pop_back();
        }
        if (spd::partial(front.data(), height, width, height) != width)
            return false;
        for (size_t i = 0; i < width; ++i)
            remains_ = std::min(
                remains_, front[i * height + i] * front[i * height + i] / diagonal[start + i]);
        for (size_t i = 0; i < height; ++i)
            std::copy_n(front.data() + i * height, std::min(width, i + 1), own + i * width);
        if (height > width)
            waiting.emplace_back(s, std::move(front));
    }
    return true;
}

Vector Factor::selected() const {
    const size_t count = first.size() - 1;
    Vector result(stored_);
    // The square of the rows below each supernode, all rows of its parent.
    std::vector<Vector> squares(count);
    std::vector<Indices> children(count);
    for (size_t s = 0; s < count; ++s)
        if (parent[s] != none)
            children[parent[s]].push_back(s);
    Vector scaled, triangle;
    for (size_t s = count; s-- > 0;) {
        const auto [start, width, height, list, block] = node(s);
        const size_t rest = height - width;
        Vector front(height * height);
        triangle.assign(block, block + width * width);
        scaled.resize(width * rest);
        if (rest) {
            for (size_t i = 0; i < rest; ++i)
                std::copy_n(squares[s].data() + i * rest,
                            rest,
                            front.data() + (width + i) * height + width);
            Vector().swap(squares[s]);
            for (size_t i = 0; i < width; ++i)
                for (size_t j = 0; j < rest; ++j)
                    scaled[i * rest + j] = block[(width + j) * width + i];
            spd::solve(block, width, width, scaled.data(), rest, rest, true);
            linalg::gemm(linalg::Trans_No,
                         linalg::Trans_No,
                         width,
                         rest,
                         rest,
                         -1,
                         scaled.data(),
                         rest,
                         front.data() + width * height + width,
                         height,
                         0,
                         front.data() + width,
                         height);
        }
        if (spd::inverse(triangle.data(), width, width) != N4M_OK)
            throw N4M_ERR_NUMERICAL_FAILURE;
        for (size_t i = 0; i < width; ++i)
            for (size_t j = 0; j <= i; ++j)
                front[i * height + j] = triangle[i * width + j];
        if (rest)
            linalg::gemm(linalg::Trans_No,
                         linalg::Trans_Yes,
                         width,
                         width,
                         rest,
                         -1,
                         front.data() + width,
                         height,
                         scaled.data(),
                         rest,
                         1,
                         front.data(),
                         height);
        double* own = result.data() + offset[s];
        for (size_t i = 0; i < width; ++i)
            for (size_t j = 0; j < i; ++j)
                front[j * height + i] = front[i * height + j];
        for (size_t i = width; i < height; ++i)
            for (size_t j = 0; j < width; ++j)
                front[i * height + j] = front[j * height + i];
        for (size_t i = 0; i < height; ++i)
            std::copy_n(front.data() + i * height, width, own + i * width);
        for (size_t c : children[s]) {
            const auto inner = node(c);
            const size_t size = inner.height - inner.width;
            const size_t* to = relative.data() + row_start[c] + inner.width;
            squares[c].resize(size * size);
            for (size_t i = 0; i < size; ++i)
                for (size_t j = 0; j < size; ++j)
                    squares[c][i * size + j] = front[to[i] * height + to[j]];
        }
    }
    return result;
}

Vector Factor::inverse() const {
    const auto all = selected();
    Vector entries(place.size());
    for (size_t e = 0; e < entries.size(); ++e)
        entries[e] = all[place[e]];
    return entries;
}

const double* Factor::find(const Vector& entries, size_t i, size_t j) const {
    require(entries.size() == stored_ && i < n && j < n);
    const size_t column = std::min(position[i], position[j]);
    const size_t row = std::max(position[i], position[j]);
    const auto own = node(owner[column]);
    const size_t* end = own.rows + own.height;
    const size_t* at = std::lower_bound(own.rows, end, row);
    if (at == end || *at != row)
        return nullptr;
    return entries.data() + offset[owner[column]] + static_cast<size_t>(at - own.rows) * own.width
           + column - own.first;
}

void Factor::solve(double* b, size_t q) const {
    if (!q)
        return;
    const size_t count = first.size() - 1;
    Vector x(n * q), below, top;
    for (size_t i = 0; i < n; ++i)
        std::copy_n(b + order[i] * q, q, x.data() + i * q);
    for (size_t s = 0; s < count; ++s) {
        const auto [start, width, height, list, block] = node(s);
        double* own = x.data() + start * q;
        spd::solve(block, width, width, own, q, q, false);
        for (size_t i = width; i < height; ++i) {
            double* target = x.data() + list[i] * q;
            for (size_t j = 0; j < width; ++j) {
                const double f = block[i * width + j];
                for (size_t k = 0; k < q; ++k)
                    target[k] -= f * own[j * q + k];
            }
        }
    }
    for (size_t s = count; s-- > 0;) {
        const auto [start, width, height, list, block] = node(s);
        double* own = x.data() + start * q;
        for (size_t i = width; i < height; ++i) {
            const double* from = x.data() + list[i] * q;
            for (size_t j = 0; j < width; ++j) {
                const double f = block[i * width + j];
                for (size_t k = 0; k < q; ++k)
                    own[j * q + k] -= f * from[k];
            }
        }
        spd::solve(block, width, width, own, q, q, true);
    }
    for (size_t i = 0; i < n; ++i)
        std::copy_n(x.data() + i * q, q, b + order[i] * q);
}

std::vector<Factor::Entry> Factor::half(const std::vector<Entry>& b, Vector& work) const {
    require(work.size() == n);
    // Supernodes still to do, the smallest first. Each one only reaches its
    // ancestors, so few are visited.
    Indices pending;
    auto add = [&](size_t s) {
        const auto at = std::lower_bound(pending.begin(), pending.end(), s, std::greater<size_t>());
        if (at == pending.end() || *at != s)
            pending.insert(at, s);
    };
    for (const auto& [index, value] : b) {
        require(index < n);
        work[position[index]] += value;
        add(owner[position[index]]);
    }
    std::vector<Entry> result;
    while (!pending.empty()) {
        const size_t s = pending.back();
        pending.pop_back();
        const auto [start, width, height, list, block] = node(s);
        double* own = work.data() + start;
        spd::solve(block, width, width, own, 1, 1, false);
        for (size_t i = width; i < height; ++i) {
            double sum = 0;
            for (size_t j = 0; j < width; ++j)
                sum += block[i * width + j] * own[j];
            work[list[i]] -= sum;
        }
        for (size_t j = 0; j < width; ++j) {
            result.push_back({start + j, own[j]});
            own[j] = 0;
        }
        if (parent[s] != none)
            add(parent[s]);
    }
    return result;
}

Vector Factor::pivots() const {
    Vector result;
    result.reserve(n);
    for (size_t s = 0; s + 1 < first.size(); ++s) {
        const auto own = node(s);
        for (size_t j = 0; j < own.width; ++j)
            result.push_back(own.block[j * own.width + j]);
    }
    return result;
}

Vector Factor::tail(size_t q) const {
    require(q <= n);
    Vector result(q * q);
    for (size_t s = q ? owner[n - q] : 0; q && s + 1 < first.size(); ++s) {
        const auto own = node(s);
        for (size_t i = 0; i < own.height; ++i)
            for (size_t j = 0; j < own.width && own.first + j <= own.rows[i]; ++j)
                if (own.first + j >= n - q)
                    result[(own.rows[i] + q - n) * q + own.first + j + q - n] =
                        own.block[i * own.width + j];
    }
    return result;
}

bool Factor::restore() {
    const size_t count = first.size();
    if (!n || count < 2 || offset.size() != count || row_start.size() != count || order.size() != n
        || first.front() || offset.front() || row_start.front() || first.back() != n
        || row_start.back() != rows.size() || offset.back() != values.size())
        return false;
    std::vector<char> used(n);
    for (size_t i : order) {
        if (i >= n || used[i])
            return false;
        used[i] = 1;
    }
    for (size_t s = 0; s + 1 < count; ++s) {
        if (first[s + 1] <= first[s] || first[s + 1] > n || row_start[s + 1] <= row_start[s]
            || row_start[s + 1] > rows.size())
            return false;
        const size_t width = first[s + 1] - first[s], height = row_start[s + 1] - row_start[s];
        if (height < width || offset[s + 1] - offset[s] != width * height)
            return false;
        for (size_t i = 0; i < height; ++i) {
            const size_t row = rows[row_start[s] + i];
            if (row >= n || (i < width && row != first[s] + i)
                || (i && row <= rows[row_start[s] + i - 1]))
                return false;
        }
        for (size_t j = 0; j < width; ++j)
            if (!(values[offset[s] + j * width + j] > 0))
                return false;
    }
    try {
        link();
    } catch (n4m_status_t) {
        return false;
    }
    return true;
}
}  // namespace n4m::core::sparse
