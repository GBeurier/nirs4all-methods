// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
// McInnes, Healy and Melville (2018), exact neighbours, serial SGD.
#include <array>
#include <cstring>
#include <random>
#include <tuple>

#include "exploration.hpp"

namespace n4m::estimator {
namespace {
using namespace exploration;

// A single libm rounding difference can change a whole SGD trajectory.
// Reduce to |r| <= log(2)/2 and |z| <= (sqrt(2)-1)/(sqrt(2)+1).
constexpr double ln2 = 0.69314718055994530942;
double logarithm(double x) {
    int e = 0;
    double m = std::frexp(x, &e);
    if (m < 0.7071067811865475244) {
        m *= 2;
        --e;
    }
    double z = (m - 1) / (m + 1), t = z * z;
    double s = 1. / 21;
    for (int j = 19; j > 0; j -= 2)
        s = 1. / j + t * s;
    return e * ln2 + 2 * z * s;
}
double exponential(double x) {
    if (x < -745.)
        return 0;
    if (!(x <= 710.))
        return std::numeric_limits<double>::infinity();
    int e = static_cast<int>(std::floor(x / ln2 + .5));
    const double r = (x - e * 0.6931471803691238) - e * 1.9082149292705877e-10;
    double s = 1;
    for (int j = 14; j >= 1; --j)
        s = 1 + r * s / j;
    return std::ldexp(s, e);
}

// Every SGD step raises a squared distance to the same exponent. Split
// x = 2^e c (1+h) at the midpoint c of a mantissa bin. |h| <= 1/257,
// so for 0 < b <= 3 the binomial tail past degree 6 is below 2e-17.
// Use the same binary64 operations in native and WebAssembly builds.
struct Power {
    struct Bin {
        double center, inverse, value;
    };
    std::array<Bin, 128> bins{};
    std::array<double, 129> scales{};
    std::array<double, 7> coefficient{};
    void init(double b) {
        for (size_t j = 0; j < bins.size(); ++j) {
            double c = 1 + (static_cast<double>(j) + .5) / 128;
            bins[j] = {c, 1 / c, exponential(b * logarithm(c))};
        }
        for (int j = -64; j <= 64; ++j)
            scales[static_cast<size_t>(64 + j)] = exponential(j * b * ln2);
        coefficient[0] = 1;
        for (size_t j = 1; j < coefficient.size(); ++j)
            coefficient[j] =
                coefficient[j - 1] * (b - (static_cast<double>(j) - 1)) / static_cast<double>(j);
    }
    double operator()(double x) const {
        uint64_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        const auto e = static_cast<size_t>(bits >> 52);
        if (e < 959 || e > 1087 || coefficient[1] > 3)
            return exponential(coefficient[1] * logarithm(x));
        const auto& bin = bins[(bits >> 45) & 127];
        bits = (bits & ((UINT64_C(1) << 52) - 1)) | (UINT64_C(1023) << 52);
        double m = 0;
        std::memcpy(&m, &bits, sizeof(m));
        const double h = (m - bin.center) * bin.inverse;
        const double h2 = h * h;
        const auto& a = coefficient;
        const double odd = a[1] + h2 * (a[3] + h2 * a[5]);
        const double even = a[2] + h2 * (a[4] + h2 * a[6]);
        return (scales[e - 959] * bin.value) * (1 + h * (odd + h * even));
    }
};

struct Curve {
    Power power;
    double a = 1, b = 1;
    void fit(double minimum, double spread) {
        require(spread > 0 && minimum <= spread,
                "require 0 <= min_dist <= spread with positive spread");
        // Gauss-Newton on the dimensionless radius. Fitting log(a) keeps
        // the kernel positive. The point at radius zero is exact.
        double intercept = 0;
        for (int iter = 0; iter < 100; ++iter) {
            double xx = 0, xy = 0, yy = 0, xr = 0, yr = 0;
            for (int j = 1; j < 300; ++j) {
                double t = 3. * j / 299, x = 2 * logarithm(t);
                double y = 1 / (1 + exponential(intercept + b * x));
                double r = y - exponential(std::min(0., minimum / spread - t));
                double u = y * (1 - y), v = u * x;
                xx += u * u;
                xy += u * v;
                yy += v * v;
                xr += u * r;
                yr += v * r;
            }
            double det = xx * yy - xy * xy;
            double da = (yy * xr - xy * yr) / det, db = (xx * yr - xy * xr) / det;
            intercept += da;
            b += db;
            if (std::max(std::abs(da), std::abs(db)) < 1e-13) {
                a = exponential(intercept - 2 * b * logarithm(spread));
                require(a > 0 && std::isfinite(a) && b > 0, "UMAP curve outside numeric range");
                power.init(b);
                return;
            }
        }
        require(false, "UMAP curve fit did not converge");
    }
};

struct Edge {
    size_t i, j;
    double weight;
};
using Graph = std::vector<Edge>;
using Neighbor = std::pair<double, size_t>;
using Neighbors = std::vector<Neighbor>;
void keep(Neighbors& row, Neighbor candidate, size_t k) {
    if (row.size() == k) {
        if (candidate >= row.front())
            return;
        std::pop_heap(row.begin(), row.end());
        row.pop_back();
    }
    row.push_back(candidate);
    std::push_heap(row.begin(), row.end());
}

double distance(const double* x, const double* y, size_t p, int64_t metric) {
    double s = 0;
    if (!metric)
        s = norm(p, [&](size_t j) {
            return x[j] - y[j];
        });
    else if (metric == 1) {
        for (size_t j = 0; j < p; ++j)
            s += std::abs(x[j] - y[j]);
    } else {
        for (size_t j = 0; j < p; ++j) {
            double d = x[j] - y[j];
            s += d * d;
        }
        s = std::min(2., s * .5);
    }
    require(std::isfinite(s), "neighbour distance outside numeric range");
    return s;
}

// Self occupies column zero even on a tie. A query has no self edge.
double smooth(const Neighbors& row, double rho, double target) {
    double scale = row.back().first;
    if (scale == 0)
        return 0;
    double lo = 0, hi = scale;
    auto mass = [&](double sigma) {
        double sum = 0;
        for (size_t j = 1; j < row.size(); ++j)
            sum += exponential(std::min(0., (rho - row[j].first) / sigma));
        return sum;
    };
    while (mass(hi) < target) {
        hi *= 2;
        require(std::isfinite(hi), "UMAP bandwidth exceeds numeric range");
    }
    double mean = 0;
    for (auto& nb : row)
        mean += nb.first / scale;
    for (int step = 0; step < 64; ++step) {
        double mid = lo + (hi - lo) * .5;
        if (mid == lo || mid == hi)
            break;
        if (mass(mid) > target)
            hi = mid;
        else
            lo = mid;
    }
    return std::max(hi, scale * (.001 * mean / static_cast<double>(row.size())));
}

double strength(double d, double rho, double sigma) {
    return d <= rho ? 1 : exponential((rho - d) / sigma);
}

Graph fuzzy_union(Graph edges) {
    std::sort(edges.begin(), edges.end(), [](auto& x, auto& y) {
        return std::tie(x.i, x.j) < std::tie(y.i, y.j);
    });
    size_t count = 0;
    for (auto e : edges) {
        if (count && edges[count - 1].i == e.i && edges[count - 1].j == e.j) {
            auto& w = edges[count - 1].weight;
            w = w + e.weight - w * e.weight;
        } else
            edges[count++] = e;
    }
    edges.resize(count);
    return edges;
}

double uniform(std::mt19937& rng) {
    return static_cast<double>(rng()) * 0x1p-31 - 1;
}

// Rayleigh-Ritz on the normalized adjacency of a connected graph. A reorthogonalized
// Krylov basis keeps storage linear in the graph for large training sets.
Vector spectral(const Graph& edges, size_t n, size_t d, std::mt19937& rng) {
    Vector degree(n);
    for (auto& e : edges)
        degree[e.i] += e.weight;
    for (double& v : degree) {
        require(v > 0, "isolated vertex in spectral initialization");
        v = 1 / std::sqrt(v);
    }
    const size_t k = std::min(n, std::max<size_t>(128, 4 * d + 8));
    Vector basis(product(k, n)), small(product(k, k)), w(n);
    for (double& a : w)
        a = uniform(rng);
    for (size_t c = 0; c < k; ++c) {
        double* q = basis.data() + c * n;
        double norm = std::sqrt(std::inner_product(w.begin(), w.end(), w.begin(), 0.));
        if (norm < 64 * std::numeric_limits<double>::epsilon()) {
            for (double& a : w)
                a = uniform(rng);
            for (int pass = 0; pass < 2; ++pass)
                for (size_t j = 0; j < c; ++j) {
                    auto v = basis.data() + j * n;
                    double a = std::inner_product(w.begin(), w.end(), v, 0.);
                    for (size_t i = 0; i < n; ++i)
                        w[i] -= a * v[i];
                }
            norm = std::sqrt(std::inner_product(w.begin(), w.end(), w.begin(), 0.));
        }
        require(norm > 0, "spectral basis breakdown");
        for (size_t i = 0; i < n; ++i)
            q[i] = w[i] / norm;
        std::fill(w.begin(), w.end(), 0);
        for (auto& e : edges)
            w[e.i] += degree[e.i] * degree[e.j] * e.weight * q[e.j];
        for (int pass = 0; pass < 2; ++pass)
            for (size_t j = 0; j <= c; ++j) {
                auto v = basis.data() + j * n;
                double a = std::inner_product(w.begin(), w.end(), v, 0.);
                small[c * k + j] += a;
                small[j * k + c] = small[c * k + j];
                for (size_t i = 0; i < n; ++i)
                    w[i] -= a * v[i];
            }
    }
    Vector eval(k), vec(k * k), out(product(n, d));
    require(n4m_symmetric_eigh(small.data(), static_cast<int64_t>(k), eval.data(), vec.data())
                == N4M_OK,
            "UMAP eigensolver failed");
    Codes order(k);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return eval[i] > eval[j];
    });
    for (size_t j = 0; j < d; ++j)
        for (size_t c = 0; c < k; ++c)
            for (size_t i = 0; i < n; ++i)
                out[i * d + j] += vec[c * k + order[j + 1]] * basis[c * n + i];
    return out;
}

// Connected component of each vertex, numbered by first appearance.
Codes components(const Graph& edges, size_t n) {
    Codes parents(n), labels(n);
    std::iota(parents.begin(), parents.end(), 0);
    auto root = [&](size_t i) {
        while (i != parents[i]) {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        return i;
    };
    // The smallest vertex of a component is its root, so it comes first.
    for (auto& e : edges) {
        size_t i = root(e.i), j = root(e.j);
        parents[std::max(i, j)] = std::min(i, j);
    }
    size_t count = 0;
    for (size_t i = 0; i < n; ++i)
        labels[i] = root(i) == i ? count++ : labels[root(i)];
    return labels;
}

// Places of c components: both ends of each axis, or a spectral embedding of the
// centroids when the axes are too few. The median distance sets the scale of the
// affinity, so the places do not depend on the units of the data.
Vector
places(const Vector& x, size_t p, const Codes& labels, size_t c, size_t d, std::mt19937& rng) {
    Vector out(product(c, d));
    if (c <= 2 * d) {
        const size_t half = (c + 1) / 2;
        for (size_t i = 0; i < c; ++i)
            out[i * d + i % half] = i < half ? 1 : -1;
        return out;
    }
    Vector centers(product(c, p)), counts(c), distances;
    for (size_t i = 0; i < labels.size(); ++i) {
        const double count = ++counts[labels[i]];
        for (size_t j = 0; j < p; ++j) {
            double& a = centers[labels[i] * p + j];
            a += (x[i * p + j] - a) / count;
        }
    }
    Graph edges;
    for (size_t i = 0; i < c; ++i)
        for (size_t j = 0; j < i; ++j) {
            distances.push_back(norm(p, [&](size_t h) {
                return centers[i * p + h] - centers[j * p + h];
            }));
            edges.push_back({i, j, distances.back()});
        }
    auto middle = distances.begin() + static_cast<std::ptrdiff_t>(distances.size() / 2);
    std::nth_element(distances.begin(), middle, distances.end());
    require(*middle > 0, "coincident components in spectral initialization");
    for (size_t i = 0, m = edges.size(); i < m; ++i) {
        const double z = edges[i].weight / *middle;
        edges[i].weight = exponential(-z * z);
        edges.push_back({edges[i].j, edges[i].i, edges[i].weight});
    }
    out = spectral(edges, c, d, rng);
    double largest = 0;
    for (double a : out)
        largest = std::max(largest, std::abs(a));
    for (double& a : out)
        a /= largest;
    return out;
}

// Each connected component has its own spectral start. Without a common edge the
// eigenvectors only tell the components apart, so each one is scaled to its place.
Vector spectral_start(const Graph& edges, const Vector& x, size_t n, size_t d, std::mt19937& rng) {
    const Codes labels = components(edges, n);
    const size_t c = *std::max_element(labels.begin(), labels.end()) + 1;
    if (c == 1)
        return spectral(edges, n, d, rng);
    const Vector origin = places(x, x.size() / n, labels, c, d, rng);
    std::vector<Codes> members(c);
    Codes local(n);
    for (size_t i = 0; i < n; ++i) {
        local[i] = members[labels[i]].size();
        members[labels[i]].push_back(i);
    }
    std::vector<Graph> parts(c);
    for (auto& e : edges)
        parts[labels[e.i]].push_back({local[e.i], local[e.j], e.weight});
    Vector out(product(n, d));
    for (size_t l = 0; l < c; ++l) {
        double radius = std::numeric_limits<double>::infinity();
        for (size_t o = 0; o < c; ++o) {
            const double gap = norm(d, [&](size_t j) {
                return origin[l * d + j] - origin[o * d + j];
            });
            if (gap > 0)
                radius = std::min(radius, gap / 2);
        }
        const size_t m = members[l].size();
        Vector part(m * d);
        double largest = 1;
        if (m < 2 * d || m <= d + 1) {
            for (double& a : part)
                a = uniform(rng);
        } else {
            part = spectral(parts[l], m, d, rng);
            largest = 0;
            for (double a : part)
                largest = std::max(largest, std::abs(a));
        }
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < d; ++j)
                out[members[l][i] * d + j] = origin[l * d + j] + part[i * d + j] * radius / largest;
    }
    return out;
}

// Combined Tausworthe stream per vertex. The initial coordinate bits
// offset the three words, as in the reference compatibility schedule.
struct Stream {
    std::array<uint64_t, 3> state{};
    void init(const Codes& words, double start) {
        uint64_t bits = 0;
        std::memcpy(&bits, &start, sizeof(bits));
        for (size_t i = 0; i < 3; ++i)
            state[i] = bits + words[i];
    }
    size_t draw(size_t n) {
        auto step = [](uint64_t x, int mask, int l, int s, int r) {
            constexpr uint64_t low = UINT32_MAX;
            return (((x & (low << mask)) << l) & low) ^ ((((x << s) & low) ^ x) >> r);
        };
        state[0] = step(state[0], 1, 12, 13, 19);
        state[1] = step(state[1], 3, 4, 2, 25);
        state[2] = step(state[2], 4, 17, 3, 11);
        int64_t v = static_cast<int64_t>((state[0] ^ state[1] ^ state[2]) & UINT32_MAX);
        if (v > INT32_MAX)
            v -= INT64_C(4294967296);
        v %= static_cast<int64_t>(n);
        return static_cast<size_t>(v < 0 ? v + static_cast<int64_t>(n) : v);
    }
};

void update(double* x,
            const double* y,
            size_t d,
            const Curve& curve,
            double alpha,
            bool attract,
            double* moving) {
    double ss = 0;
    for (size_t j = 0; j < d; ++j) {
        double a = x[j] - y[j];
        ss += a * a;
    }
    if (ss == 0)
        return;
    const double w = curve.a * curve.power(ss);
    double factor = 2 * curve.b / (1 + w);
    if (attract)
        factor = std::isfinite(w) ? -factor * w / ss : -2 * curve.b / ss;
    else
        factor /= ss + .001;
    for (size_t j = 0; j < d; ++j) {
        double delta = alpha * std::clamp(factor * (x[j] - y[j]), -4., 4.);
        x[j] += delta;
        if (moving)
            moving[j] -= delta;
    }
}

void optimize(const Graph& edges,
              Vector& layout,
              const Vector& tail,
              size_t d,
              size_t epochs,
              const Codes& words,
              const Curve& curve,
              bool move) {
    struct Schedule {
        double period, next, negative;
    };
    std::vector<Schedule> steps;
    std::vector<Stream> streams(layout.size() / d);
    for (size_t i = 0; i < streams.size(); ++i)
        streams[i].init(words, layout[i * d]);
    for (auto& e : edges) {
        double period = 1 / e.weight;
        steps.push_back({period, period, period / 5});
    }
    for (size_t epoch = 1; epoch < epochs; ++epoch) {
        const double t = static_cast<double>(epoch);
        const double alpha = (move ? 1 : .25) * (1 - (t - 1) / static_cast<double>(epochs));
        for (size_t l = 0; l < edges.size(); ++l) {
            auto& s = steps[l];
            if (t < s.next)
                continue;
            auto& e = edges[l];
            double* head = layout.data() + e.i * d;
            update(head,
                   tail.data() + e.j * d,
                   d,
                   curve,
                   alpha,
                   true,
                   move ? layout.data() + e.j * d : nullptr);
            s.next += s.period;
            const double dt = s.period / 5;
            const size_t count = static_cast<size_t>((t - s.negative) / dt);
            for (size_t j = 0; j < count; ++j) {
                size_t other = streams[e.i].draw(tail.size() / d);
                update(head, tail.data() + other * d, d, curve, alpha, false, nullptr);
            }
            s.negative += static_cast<double>(count) * dt;
        }
    }
    finite(layout);
}

class Umap final : public Adapter {
    static constexpr uint32_t tag = 0x31504d55;  // UMP1
    size_t n = 0, p = 0, k = 0, d = 0, epochs = 0, projection_epochs = 0;
    int64_t metric = 0;
    Curve curve;
    Vector training, layout, initial, knn, dist;
    Codes words;
    Result report;
    void configure(const Params& params) {
        k = size(params.get_int("n_neighbors"));
        require(k < n, "n_neighbors must be smaller than the training row count");
        require(d < n, "n_components must be smaller than the training row count");
        product(n, k);
        product(n, d);
        metric = params.get_int("metric");
        auto budget = static_cast<size_t>(params.get_int("n_epochs"));
        epochs = budget ? budget : (n <= 10000 ? 500 : 200);
        projection_epochs = budget ? budget / 3 : 100;
        curve = Curve{};
        curve.fit(params.get_double("min_dist"), params.get_double("spread"));
        std::mt19937 rng(static_cast<uint32_t>(params.get_int("seed")));
        words.resize(3);
        for (auto& word : words)
            word = rng();
    }
    void prepare(double* row) const {
        for (size_t j = 0; j < p; ++j)
            require(std::isfinite(row[j]), "UMAP requires finite channels");
        if (metric >= 2)
            require(normalize(row, p, metric == 3), "undefined cosine or correlation direction");
    }
    void neighbors() {
        std::vector<Neighbors> rows(n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                double a = distance(training.data() + i * p, training.data() + j * p, p, metric);
                keep(rows[i], {a, j}, k - 1);
                keep(rows[j], {a, i}, k - 1);
            }
            std::sort_heap(rows[i].begin(), rows[i].end());
            knn.push_back(static_cast<double>(i));
            dist.push_back(0);
            for (auto& nb : rows[i]) {
                knn.push_back(static_cast<double>(nb.second));
                dist.push_back(nb.first);
            }
        }
    }
    Graph graph() {
        Vector rho(n), sigma(n);
        Neighbors row(k);
        Graph edges;
        const double target = logarithm(static_cast<double>(k)) / ln2;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < k; ++j) {
                auto a = knn[i * k + j];
                require(a >= 0 && a < static_cast<double>(n) && a == std::floor(a)
                            && dist[i * k + j] >= 0,
                        "invalid saved neighbour");
                row[j] = {dist[i * k + j], static_cast<size_t>(a)};
                if (rho[i] == 0)
                    rho[i] = row[j].first;
            }
            sigma[i] = smooth(row, rho[i], target);
            for (size_t j = 1; j < k; ++j) {
                double w = strength(row[j].first, rho[i], sigma[i]);
                if (w > 0) {
                    edges.push_back({i, row[j].second, w});
                    edges.push_back({row[j].second, i, w});
                }
            }
        }
        col(report, "rho", rho);
        col(report, "sigma", sigma);
        return fuzzy_union(std::move(edges));
    }
    void diagnostics(const Graph& edges) {
        Vector head, tail, weights;
        for (auto& e : edges) {
            head.push_back(static_cast<double>(e.i));
            tail.push_back(static_cast<double>(e.j));
            weights.push_back(e.weight);
        }
        col(report, "head", head);
        col(report, "tail", tail);
        col(report, "weights", weights);
        labelled::ids(report, "rng_state", words);
        report.set_scalar("a", curve.a);
        report.set_scalar("b", curve.b);
        auto rows = static_cast<int64_t>(n);
        report.set_double_matrix("neighbors", knn, rows, static_cast<int64_t>(k));
        report.set_double_matrix("neighbor_distances", dist, rows, static_cast<int64_t>(k));
        report.set_double_matrix("initial", initial, rows, static_cast<int64_t>(d));
        report.set_double_matrix("embedding", layout, rows, static_cast<int64_t>(d));
    }
    void initialize(const Graph& edges, const Params& params, const View& x) {
        std::mt19937 rng(static_cast<uint32_t>(params.get_int("seed")));
        auto init = params.get_int("init");
        initial.resize(n * d);
        if (init == 0)
            initial = spectral_start(edges, training, n, d, rng);
        else if (init == 1)
            for (double& v : initial)
                v = uniform(rng);
        else {
            Vector data(n * p);
            for (size_t j = 0; j < p; ++j) {
                double mean = 0;
                for (size_t i = 0; i < n; ++i)
                    mean += value(x, i, j) - value(x, 0, j);
                mean /= static_cast<double>(n);
                for (size_t i = 0; i < n; ++i)
                    data[i * p + j] = (value(x, i, j) - value(x, 0, j)) - mean;
            }
            Vector axes = pca(data, n, p, d);
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < d; ++j)
                    for (size_t h = 0; h < p; ++h)
                        initial[i * d + j] += data[i * p + h] * axes[j * p + h];
        }
        for (size_t j = 0; j < d; ++j) {
            double lo = initial[j], hi = lo;
            for (size_t i = j; i < initial.size(); i += d) {
                lo = std::min(lo, initial[i]);
                hi = std::max(hi, initial[i]);
            }
            require(hi > lo, "degenerate UMAP initialization");
            // Match the reference starting grid and its per-vertex stream keys.
            for (size_t i = j; i < initial.size(); i += d)
                initial[i] =
                    static_cast<double>(static_cast<float>(10 * ((initial[i] - lo) / (hi - lo))));
        }
        finite(initial);
    }

public:
    uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE | N4M_CAP_RETAINS_TRAINING_ROWS;
    }
    int64_t n_features_in() const noexcept override {
        return static_cast<int64_t>(p);
    }
    int64_t transform_cols() const noexcept override {
        return static_cast<int64_t>(d);
    }
    int64_t n_outputs() const noexcept override {
        return 0;
    }
    const Result* fit_result() const noexcept override {
        return &report;
    }
    n4m_status_t
    columns(n4m_context_t*, const Params& params, int64_t, Columns& out) const override {
        out = exactly(params.get_int("n_components"));
        return N4M_OK;
    }
    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        return checked(ctx, [&] {
            const View& x = *in.X;
            n = size(x.rows);
            p = size(x.cols);
            d = size(params.get_int("n_components"));
            configure(params);
            training.resize(product(n, p));
            knn.clear();
            dist.clear();
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < p; ++j)
                    training[i * p + j] = value(x, i, j);
                prepare(training.data() + i * p);
            }
            neighbors();
            auto edges = graph();
            initialize(edges, params, x);
            layout = initial;
            optimize(edges, layout, layout, d, epochs, words, curve, true);
            diagnostics(edges);
        });
    }
    n4m_status_t transform(n4m_context_t* ctx, const View& x, View& out) const override {
        return checked(ctx, [&] {
            Vector query(p), point(d);
            Neighbors row;
            Graph edges;
            const auto rows = size(x.rows);
            auto prepare_query = [&](size_t i) {
                for (size_t j = 0; j < p; ++j)
                    query[j] = value(x, i, j);
                prepare(query.data());
            };
            // Only a complete training replay carries the original vertex
            // identities. In every other batch ties use training order.
            bool replay = rows == n;
            for (size_t i = 0; replay && i < n; ++i) {
                prepare_query(i);
                replay = std::equal(query.begin(), query.end(), training.data() + i * p);
            }
            for (size_t i = 0; i < rows; ++i) {
                size_t match = replay ? i : n;
                if (!replay) {
                    prepare_query(i);
                    row.clear();
                    for (size_t j = 0; j < n; ++j) {
                        double a = distance(query.data(), training.data() + j * p, p, metric);
                        if (a == 0) {
                            match = j;
                            break;
                        }
                        keep(row, {a, j}, k);
                    }
                }
                if (match < n) {
                    for (size_t j = 0; j < d; ++j)
                        put(out, i, j, layout[match * d + j]);
                    continue;
                }
                std::sort_heap(row.begin(), row.end());
                double sigma = smooth(row, 0, logarithm(static_cast<double>(k)) / ln2);
                std::fill(point.begin(), point.end(), 0);
                double sum = 0;
                edges.clear();
                for (auto& nb : row) {
                    double w = strength(nb.first - row.front().first, 0, sigma);
                    if (w == 0)
                        continue;
                    sum += w;
                    for (size_t j = 0; j < d; ++j)
                        point[j] += w * layout[nb.second * d + j];
                    edges.push_back({0, nb.second, w});
                }
                for (double& v : point)
                    v /= sum;
                optimize(edges, point, layout, d, projection_epochs, words, curve, false);
                for (size_t j = 0; j < d; ++j)
                    put(out, i, j, point[j]);
            }
        });
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        Writer io;
        io(n, p, d, training, layout, initial, knn, dist);
        out.push_back({tag, std::move(io.w.bytes)});
        return N4M_OK;
    }
    n4m_status_t load_state(n4m_context_t* ctx,
                            const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        return checked(
            ctx,
            [&] {
                require(blocks.size() == 1 && blocks[0].tag == tag, "expected one UMP1 block");
                auto& bytes = blocks[0].bytes;
                Reader io{{bytes.data(), bytes.size()}};
                io(n, p, d, training, layout, initial, knn, dist);
                require(!io.r.remaining() && n && p && d && product(n, p) == training.size()
                            && product(n, d) == layout.size() && initial.size() == layout.size(),
                        "invalid UMAP dimensions");
                configure(params);
                require(knn.size() == n * k && dist.size() == n * k, "invalid neighbour count");
                finite(training);
                finite(layout);
                finite(initial);
                finite(dist);
                diagnostics(graph());
            },
            N4M_ERR_CORRUPT_BUFFER);
    }
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        return check_int(ctx, params, "n_components", static_cast<int64_t>(d));
    }
};
}  // namespace
std::unique_ptr<Adapter> make_umap(const MethodSpec&) {
    return std::make_unique<Umap>();
}
}  // namespace n4m::estimator
