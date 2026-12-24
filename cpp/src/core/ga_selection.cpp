// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Leardi's gapls.m (PLS-Genetic Algorithm toolbox). With p variables, n rows:
//   [maxcomp, start] = plsgacv(X, y, aut, ng, max_components) fixes the
//   training-group scalings and the component maximum of the GA.
//   For each run:
//     starting population: chromosomes a = (rand(1, p) < probsel), redrawn
//     while empty or larger than maxvar; a twin of a tested chromosome is
//     discarded; the new chromosome survives only if its response beats
//     every population member that is a subset of it, and it kills (response
//     0) the members it is a subset of whose response it reaches. The
//     population is sorted by decreasing response (stable ascending sort,
//     then flipud).
//     until cc >= evaluat: two parents by roulette over the cumulated
//     responses (rand * cumsum(resp)(cr)); while fewer than two responses
//     are positive, randperm(cr) picks them. Uniform crossover over the
//     differing genes (rand(1, #diff) < probcross), bit-flip mutation
//     (rand(2, p) < probmut), each new valid offspring is evaluated and
//     enters the population through update() when it beats the last one.
//     update() keeps the population size: after sorting, for every size
//     k = 1..max(numvar) the best chromosome with at most k (> 0) variables
//     is protected and the last unprotected one is removed.
//     every freqb evaluations (and at the end of the run when evaluat is not
//     a multiple of freqb), backw() takes the first chromosome not yet
//     submitted to it and removes variables one at a time while the response
//     does not decrease; the result enters through update().
//   sel(j) counts the runs whose best chromosome holds j. The variables
//   sorted by decreasing sel (stable) are added one at a time; each prefix
//   ending at a frequency change is evaluated (at most 200 variables) and
//   the selection is the prefix with the maximum response.
// plsgacv: venetian-blind groups (rows g, g + ng, ...), every training group
// scaled with its own means / standard deviations (aut), NIPALS PLS1 of
// Leardi's reg_ga / pr_ga, the response is the % of y variance explained
// in CV by the first maximum over 1..A components (clipped at 0).
//
// Reproduced Octave/MATLAB behaviour:
//   - [s1, s2] of the subset check are only assigned when cc > 0; the first
//     chromosome of runs 2.. reuses the values left by the previous run.
//   - backw() falls back to the last population row when every row has
//     already been submitted; when the chromosome holds one variable its
//     update() is a no-op (empty response).
//   - update() never removes a row when every row is protected: the
//     population then has cr + 1 rows and the next subset check of
//     update() fails in the reference (nonconformant arguments); this is
//     reported as an error here.
//   - the final stepwise fails in the reference when every variable has the
//     same frequency (empty fin); this is reported as an error here.
//   - norm() follows Octave's scaled 2-norm accumulator; max() skips NaN.

#include "core/ga_selection.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <numeric>
#include <set>
#include <vector>

#include "core/selection_pls.hpp"

namespace n4m::core {

namespace {

using selpls::Matrix;
using Index = std::int64_t;
using Chrom = std::vector<std::uint8_t>;

constexpr const char* kSiteInitial = "starting population chromosome (rand(1, p))";
constexpr const char* kSitePerm = "parent fallback (randperm(cr))";
constexpr const char* kSiteRoulette = "roulette selection (rand)";
constexpr const char* kSiteCross = "crossover (rand(1, #differing genes))";
constexpr const char* kSiteMutation = "mutation (rand(2, p), column-major)";

// Octave's 2-norm of a vector (scaled accumulator of liboctave oct-norm.cc).
double octave_norm(const std::vector<double>& x) {
    double scl = 0.0, sum = 1.0;
    for (double v : x) {
        const double t = std::abs(v);
        if (scl == t) {
            sum += 1.0;
        } else if (scl < t) {
            sum *= (scl / t) * (scl / t);
            sum += 1.0;
            scl = t;
        } else if (t != 0.0) {
            sum += (t / scl) * (t / scl);
        }
    }
    return scl * std::sqrt(sum);
}

// [val, idx] = max(v): first maximum, NaN skipped (index 0 when all NaN).
std::size_t first_max(const std::vector<double>& v) {
    std::size_t best = 0;
    bool found = false;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i])) continue;
        if (!found || v[i] > v[best]) {
            best = i;
            found = true;
        }
    }
    return best;
}

// [vv, pp] = sort(v); pp = flipud(pp): stable ascending (NaN last), reversed.
std::vector<std::size_t> sort_desc_flip(const std::vector<double>& v) {
    std::vector<std::size_t> idx(v.size());
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t l, std::size_t r) {
        if (std::isnan(v[l])) return false;
        if (std::isnan(v[r])) return true;
        return v[l] < v[r];
    });
    std::reverse(idx.begin(), idx.end());
    return idx;
}

std::vector<Index> find_genes(const Chrom& c) {
    std::vector<Index> out;
    for (std::size_t j = 0; j < c.size(); ++j) {
        if (c[j] != 0) out.push_back(static_cast<Index>(j));
    }
    return out;
}

struct CvFit {
    Index components{0};  // best: 1-based number of components
    double response{0.0};  // exp_var_cv
};

// plsgacv with the training-group scalings of the all-variable call.
class HybridGaCv {
  public:
    HybridGaCv(const Matrix& X, const std::vector<double>& y, int aut, Index ng)
        : X_(X), y_(y), ng_(ng) {
        const Index n = X.rows, p = X.cols;
        mx_ = Matrix(ng, p);
        sx_ = Matrix(ng, p);
        my_.assign(static_cast<std::size_t>(ng + 1), 0.0);
        sy_.assign(static_cast<std::size_t>(ng + 1), 1.0);
        for (Index g = 0; g < ng; ++g) {
            std::vector<Index> train, test;
            for (Index i = 0; i < n; ++i) (i % ng == g ? test : train).push_back(i);
            const auto nt = static_cast<double>(train.size());
            for (Index j = 0; j < p; ++j) {
                if (aut == 0) {
                    sx_.at(g, j) = 1.0;
                    continue;
                }
                double s = 0.0;
                for (Index i : train) s += X.at(i, j);
                const double m = s / nt;
                mx_.at(g, j) = m;
                sx_.at(g, j) = aut == 2 ? std_dev(train, m, [&](Index i) { return X.at(i, j); })
                                        : 1.0;
            }
            if (aut > 0) {
                double s = 0.0;
                for (Index i : train) s += y[static_cast<std::size_t>(i)];
                my_[static_cast<std::size_t>(g)] = s / nt;
                if (aut == 2) {
                    sy_[static_cast<std::size_t>(g)] = std_dev(
                        train, my_[static_cast<std::size_t>(g)],
                        [&](Index i) { return y[static_cast<std::size_t>(i)]; });
                }
            }
            train_.push_back(std::move(train));
            test_.push_back(std::move(test));
        }
        std::vector<Index> all(static_cast<std::size_t>(n));
        std::iota(all.begin(), all.end(), Index{0});
        if (aut > 0) {
            double s = 0.0;
            for (double v : y) s += v;
            my_.back() = s / static_cast<double>(n);
            if (aut == 2) sy_.back() = std_dev(all, my_.back(), [&](Index i) {
                return y[static_cast<std::size_t>(i)];
            });
        }
        variny_ = 0.0;
        for (double v : y) {
            const double t = (v - my_.back()) / sy_.back();
            variny_ += t * t;
        }
    }

    // A scaling of zero (constant training column or response) or a
    // response without variance makes the reference divide by zero.
    [[nodiscard]] bool degenerate() const {
        for (double s : sx_.v) {
            if (!(s > 0.0)) return true;
        }
        for (double s : sy_) {
            if (!(s > 0.0)) return true;
        }
        return !(variny_ > 0.0);
    }

    [[nodiscard]] double sy_all() const { return sy_.back(); }

    CvFit evaluate(const std::vector<Index>& cols, Index A) const {
        const Index n = X_.rows;
        const auto cx = static_cast<Index>(cols.size());
        if (cx < A) A = cx;
        Matrix ypred(n, A);
        for (Index g = 0; g < ng_; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            const std::vector<Index>& tr = train_[gi];
            const std::vector<Index>& te = test_[gi];
            Matrix xr(static_cast<Index>(tr.size()), cx);
            std::vector<double> yr(tr.size());
            for (std::size_t i = 0; i < tr.size(); ++i) {
                for (Index j = 0; j < cx; ++j) {
                    const Index c = cols[static_cast<std::size_t>(j)];
                    xr.at(static_cast<Index>(i), j) =
                        (X_.at(tr[i], c) - mx_.at(g, c)) / sx_.at(g, c);
                }
                yr[i] = (y_[static_cast<std::size_t>(tr[i])] - my_[gi]) / sy_[gi];
            }
            const Nipals fit = reg_ga(xr, yr, A);
            Matrix xt(static_cast<Index>(te.size()), cx);
            for (std::size_t i = 0; i < te.size(); ++i) {
                for (Index j = 0; j < cx; ++j) {
                    const Index c = cols[static_cast<std::size_t>(j)];
                    xt.at(static_cast<Index>(i), j) =
                        (X_.at(te[i], c) - mx_.at(g, c)) / sx_.at(g, c);
                }
            }
            pr_ga(xt, fit, A, sy_[gi], my_[gi], te, ypred);
        }
        // err_ga
        const double sy = sy_.back();
        std::vector<double> varsp(static_cast<std::size_t>(A));
        for (Index a = 0; a < A; ++a) {
            double ww = 0.0;
            for (Index i = 0; i < n; ++i) {
                const double e = ypred.at(i, a) - y_[static_cast<std::size_t>(i)];
                ww += e * e;
            }
            varsp[static_cast<std::size_t>(a)] = 100.0 - (((100.0 * ww) / (sy * sy)) / variny_);
        }
        const std::size_t sww1t = first_max(varsp);
        const double ress = varsp[sww1t] == 100.0 ? 1e37 : 100.0 / (100.0 - varsp[sww1t]);
        const double sw3t = static_cast<double>(sww1t + 1) * ress;
        const auto best = static_cast<Index>(std::trunc(sw3t / ress + 0.5));
        CvFit out;
        out.components = best;
        out.response = varsp[static_cast<std::size_t>(best - 1)];
        if (out.response < 0.0) out.response = 0.0;
        return out;
    }

  private:
    struct Nipals {
        Matrix w, pnor;  // cx x A
        std::vector<double> cnor, d, pnorm;
    };

    template <class F>
    static double std_dev(const std::vector<Index>& rows, double m, F value) {
        double s = 0.0;
        for (Index i : rows) {
            const double e = value(i) - m;
            s += e * e;
        }
        return std::sqrt(s / (static_cast<double>(rows.size()) - 1.0));
    }

    // reg_ga: NIPALS with one response.
    static Nipals reg_ga(Matrix x, std::vector<double> y, Index A) {
        const Index rx = x.rows, cx = x.cols;
        Nipals out;
        out.w = Matrix(cx, A);
        out.pnor = Matrix(cx, A);
        out.cnor.assign(static_cast<std::size_t>(A), 0.0);
        out.d.assign(static_cast<std::size_t>(A), 0.0);
        out.pnorm.assign(static_cast<std::size_t>(A), 0.0);
        std::vector<double> w(static_cast<std::size_t>(cx)), w1, t(static_cast<std::size_t>(rx));
        std::vector<double> u1, p(static_cast<std::size_t>(cx));
        for (Index a = 0; a < A; ++a) {
            u1 = y;
            w1.assign(static_cast<std::size_t>(cx), 1.0);
            int it = 0;
            double wesold = 1e40, cnor = 0.0;
            while (true) {
                ++it;
                double uu = 0.0;
                for (double v : u1) uu += v * v;
                for (Index j = 0; j < cx; ++j) {
                    double s = 0.0;
                    for (Index i = 0; i < rx; ++i) {
                        s += x.at(i, j) * u1[static_cast<std::size_t>(i)];
                    }
                    w[static_cast<std::size_t>(j)] = s / uu;
                }
                const double nw = octave_norm(w);
                for (double& v : w) v /= nw;
                double wes = 0.0;
                for (Index j = 0; j < cx; ++j) {
                    const auto js = static_cast<std::size_t>(j);
                    wes += std::abs(w[js] - w1[js]);
                }
                if (std::isnan(wes)) throw selpls::NoValidScore();  // would never converge
                w1 = w;
                for (Index i = 0; i < rx; ++i) {
                    double s = 0.0;
                    for (Index j = 0; j < cx; ++j) s += x.at(i, j) * w[static_cast<std::size_t>(j)];
                    t[static_cast<std::size_t>(i)] = s;
                }
                double ty = 0.0, tt = 0.0;
                for (Index i = 0; i < rx; ++i) {
                    ty += t[static_cast<std::size_t>(i)] * y[static_cast<std::size_t>(i)];
                    tt += t[static_cast<std::size_t>(i)] * t[static_cast<std::size_t>(i)];
                }
                const double c = ty / tt;
                cnor = c / std::abs(c);
                for (std::size_t i = 0; i < u1.size(); ++i) u1[i] = y[i] * cnor;
                if (wes < static_cast<double>(cx) * 0.00000001 ||
                    (it > 20 && std::abs(wes - wesold) < 0.000001)) {
                    break;
                }
                wesold = wes;
            }
            double tt = 0.0;
            for (double v : t) tt += v * v;
            for (Index j = 0; j < cx; ++j) {
                double s = 0.0;
                for (Index i = 0; i < rx; ++i) s += t[static_cast<std::size_t>(i)] * x.at(i, j);
                p[static_cast<std::size_t>(j)] = s / tt;
            }
            const double np = octave_norm(p);
            std::vector<double> tnew(t.size());
            for (std::size_t i = 0; i < t.size(); ++i) tnew[i] = t[i] * np;
            double tu = 0.0, tn = 0.0;
            for (std::size_t i = 0; i < t.size(); ++i) {
                tu += tnew[i] * u1[i];
                tn += tnew[i] * tnew[i];
            }
            const double d = tu / tn;
            for (Index i = 0; i < rx; ++i) {
                for (Index j = 0; j < cx; ++j) {
                    x.at(i, j) -= t[static_cast<std::size_t>(i)] * p[static_cast<std::size_t>(j)];
                }
                y[static_cast<std::size_t>(i)] -= tnew[static_cast<std::size_t>(i)] * d * cnor;
            }
            for (Index j = 0; j < cx; ++j) {
                out.w.at(j, a) = w[static_cast<std::size_t>(j)];
                out.pnor.at(j, a) = p[static_cast<std::size_t>(j)] / np;
            }
            out.cnor[static_cast<std::size_t>(a)] = cnor;
            out.d[static_cast<std::size_t>(a)] = d;
            out.pnorm[static_cast<std::size_t>(a)] = np;
        }
        return out;
    }

    // pr_ga: predictions with 1..A components into the rows `te` of ypred.
    static void pr_ga(Matrix x, const Nipals& f, Index A, double sy, double my,
                      const std::vector<Index>& te, Matrix& ypred) {
        const Index rx = x.rows, cx = x.cols;
        std::vector<double> t(static_cast<std::size_t>(rx));
        Matrix ypr1(rx, A);
        for (Index a = 0; a < A; ++a) {
            const auto as = static_cast<std::size_t>(a);
            for (Index i = 0; i < rx; ++i) {
                double s = 0.0;
                for (Index j = 0; j < cx; ++j) s += x.at(i, j) * f.w.at(j, a);
                t[static_cast<std::size_t>(i)] = s * f.pnorm[as];
            }
            for (Index i = 0; i < rx; ++i) {
                for (Index j = 0; j < cx; ++j) {
                    x.at(i, j) -= t[static_cast<std::size_t>(i)] * f.pnor.at(j, a);
                }
                ypr1.at(i, a) = (t[static_cast<std::size_t>(i)] * f.d[as]) * f.cnor[as];
            }
        }
        for (Index i = 0; i < rx; ++i) {
            for (Index a = 1; a < A; ++a) ypr1.at(i, a) += ypr1.at(i, a - 1);
            for (Index a = 0; a < A; ++a) {
                ypred.at(te[static_cast<std::size_t>(i)], a) = ypr1.at(i, a) * sy + my;
            }
        }
    }

    const Matrix& X_;
    const std::vector<double>& y_;
    Index ng_;
    Matrix mx_, sx_;
    std::vector<double> my_, sy_;
    double variny_{0.0};
    std::vector<std::vector<Index>> train_, test_;
};

struct Population {
    std::vector<Chrom> crom;
    std::vector<double> resp;
    std::vector<double> comp;
    std::vector<Index> numvar;

    void permute(const std::vector<std::size_t>& order) {
        Population o;
        for (std::size_t k : order) {
            o.crom.push_back(crom[k]);
            o.resp.push_back(resp[k]);
            o.comp.push_back(comp[k]);
            o.numvar.push_back(numvar[k]);
        }
        *this = std::move(o);
    }
};

// chksubs over rows [0, rows): s1 = the rows s is a subset of,
// s2 = the rows that are a subset of s.
void chksubs(const std::vector<Chrom>& crom, std::size_t rows, const Chrom& s,
             std::vector<std::size_t>& s1, std::vector<std::size_t>& s2) {
    s1.clear();
    s2.clear();
    for (std::size_t r = 0; r < rows; ++r) {
        bool plus = false, minus = false;
        for (std::size_t j = 0; j < s.size(); ++j) {
            const int d = static_cast<int>(s[j]) - static_cast<int>(crom[r][j]);
            plus = plus || d == 1;
            minus = minus || d == -1;
        }
        if (!plus) s1.push_back(r);
        if (!minus) s2.push_back(r);
    }
}

double max_resp(const std::vector<double>& resp, const std::vector<std::size_t>& rows) {
    if (rows.empty()) return 0.0;
    std::vector<double> v;
    for (std::size_t r : rows) v.push_back(resp[r]);
    return v[first_max(v)];
}

class GaRunner {
  public:
    GaRunner(Context& ctx, const HybridGaCv& cv, const GaParams& prm, DrawSource& draws, Index p)
        : ctx_(ctx), cv_(cv), prm_(prm), draws_(draws), p_(p),
          cr_(static_cast<std::size_t>(prm.population_size)) {}

    Index maxcomp{0};
    std::vector<double> sel;
    std::vector<double> best_resp, best_comp, max_resp_run, evals;
    std::vector<double> best_chrom;  // runs x p

    CvFit eval(const Chrom& c) const { return cv_.evaluate(find_genes(c), maxcomp); }

    n4m_status_t run_all() {
        sel.assign(static_cast<std::size_t>(p_), 0.0);
        const bool endb = prm_.n_evaluations % prm_.backward_frequency != 0;
        const double probsel = prm_.initial_variables_mean / static_cast<double>(p_);
        for (std::int32_t r = 0; r < prm_.n_runs; ++r) {
            Population pop;
            pop.crom.assign(cr_, Chrom(static_cast<std::size_t>(p_), 0));
            pop.resp.assign(cr_, 0.0);
            pop.comp.assign(cr_, 0.0);
            pop.numvar.assign(cr_, 0);
            std::set<Chrom> lib, libb;
            Index nextb = prm_.backward_frequency;
            Index cc = 0;
            std::vector<double> u;
            while (cc < static_cast<Index>(cr_)) {
                Chrom a(static_cast<std::size_t>(p_));
                Index sumvar = 0;
                while (sumvar == 0 || sumvar > prm_.max_variables) {
                    n4m_status_t st = draws_.uniforms(ctx_, kSiteInitial, a.size(), u);
                    if (st != N4M_OK) return st;
                    sumvar = 0;
                    for (std::size_t j = 0; j < a.size(); ++j) {
                        a[j] = u[j] < probsel ? 1 : 0;
                        sumvar += a[j];
                    }
                }
                if (lib.count(a) != 0) continue;
                lib.insert(a);
                if (cc > 0) chksubs(pop.crom, static_cast<std::size_t>(cc), a, s1_, s2_);
                ++cc;
                const CvFit f = eval(a);
                const double mm = max_resp(pop.resp, s2_);
                if (f.response > mm) {
                    const auto k = static_cast<std::size_t>(cc - 1);
                    pop.crom[k] = a;
                    pop.resp[k] = f.response;
                    pop.comp[k] = static_cast<double>(f.components);
                    pop.numvar[k] = sumvar;
                    for (std::size_t s : s1_) {
                        if (f.response >= pop.resp[s]) pop.resp[s] = 0.0;
                    }
                }
            }
            pop.permute(sort_desc_flip(pop.resp));
            double maxrisp = pop.resp[0];

            while (cc < prm_.n_evaluations) {
                std::vector<double> cum(pop.resp.size());
                std::partial_sum(pop.resp.begin(), pop.resp.end(), cum.begin());
                Chrom p1, p2;
                if (pop.resp[1] == 0.0) {
                    std::vector<Index> rr;
                    n4m_status_t st = draws_.permutation(ctx_, kSitePerm, cr_, rr);
                    if (st != N4M_OK) return st;
                    p1 = pop.crom[static_cast<std::size_t>(rr[0])];
                    p2 = pop.resp[0] == 0.0 ? pop.crom[static_cast<std::size_t>(rr[1])]
                                             : pop.crom[0];
                } else {
                    n4m_status_t st = roulette(pop, cum, p1);
                    if (st != N4M_OK) return st;
                    p2 = p1;
                    while (p2 == p1) {
                        st = roulette(pop, cum, p2);
                        if (st != N4M_OK) return st;
                    }
                }
                Chrom s[2] = {p1, p2};
                std::vector<std::size_t> diff;
                for (std::size_t j = 0; j < p1.size(); ++j) {
                    if (p1[j] != p2[j]) diff.push_back(j);
                }
                n4m_status_t st = draws_.uniforms(ctx_, kSiteCross, diff.size(), u);
                if (st != N4M_OK) return st;
                for (std::size_t k = 0; k < diff.size(); ++k) {
                    if (u[k] < prm_.crossover_probability) {
                        s[0][diff[k]] = p2[diff[k]];
                        s[1][diff[k]] = p1[diff[k]];
                    }
                }
                st = draws_.uniforms(ctx_, kSiteMutation, 2 * static_cast<std::size_t>(p_), u);
                if (st != N4M_OK) return st;
                for (std::size_t i = 0; i < 2; ++i) {
                    for (std::size_t j = 0; j < static_cast<std::size_t>(p_); ++j) {
                        if (u[j * 2 + i] < prm_.mutation_probability) {
                            s[i][j] = s[i][j] == 0 ? 1 : 0;
                        }
                    }
                }
                for (const Chrom& child : s) {
                    Index sumvar = 0;
                    for (std::uint8_t g : child) sumvar += g;
                    if (sumvar == 0 || sumvar > prm_.max_variables || lib.count(child) != 0) {
                        continue;
                    }
                    ++cc;
                    const CvFit f = eval(child);
                    lib.insert(child);
                    if (f.response > maxrisp) maxrisp = f.response;
                    if (f.response > pop.resp[cr_ - 1]) {
                        st = update(pop, child, true, f.response,
                                    static_cast<double>(f.components));
                        if (st != N4M_OK) return st;
                    }
                }
                if (cc >= nextb) {
                    nextb += prm_.backward_frequency;
                    st = backward(pop, cc, maxrisp, libb);
                    if (st != N4M_OK) return st;
                }
            }
            if (endb) {
                const n4m_status_t st = backward(pop, cc, maxrisp, libb);
                if (st != N4M_OK) return st;
            }
            for (std::size_t j = 0; j < static_cast<std::size_t>(p_); ++j) {
                sel[j] += static_cast<double>(pop.crom[0][j]);
                best_chrom.push_back(static_cast<double>(pop.crom[0][j]));
            }
            best_resp.push_back(pop.resp[0]);
            best_comp.push_back(pop.comp[0]);
            max_resp_run.push_back(maxrisp);
            evals.push_back(static_cast<double>(cc));
        }
        return N4M_OK;
    }

  private:
    n4m_status_t roulette(const Population& pop, const std::vector<double>& cum, Chrom& out) {
        double u = 0.0;
        const n4m_status_t st = draws_.uniform(ctx_, kSiteRoulette, u);
        if (st != N4M_OK) return st;
        const double k = u * cum[cr_ - 1];
        std::size_t j = 0;
        while (j + 1 < cum.size() && k > cum[j]) ++j;
        out = pop.crom[j];
        return N4M_OK;
    }

    // update(cr, crom, s, resp, comp, numvar, risp, fac, var); has_risp is
    // false for backw's empty response (the reference's `if risp > mm` on an
    // empty value is false).
    n4m_status_t update(Population& pop, const Chrom& s, bool has_risp, double risp, double fac) {
        if (pop.crom.size() != cr_) {
            ctx_.set_error("GA-PLS: the population grew beyond population_size (every chromosome "
                           "protected); the reference gapls fails here with nonconformant "
                           "arguments. Increase population_size or lower max_variables");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<std::size_t> s1, s2;
        chksubs(pop.crom, cr_, s, s1, s2);
        if (!has_risp) return N4M_OK;
        const double mm = max_resp(pop.resp, s2);
        if (!(risp > mm)) return N4M_OK;
        Index nv = 0;
        for (std::uint8_t g : s) nv += g;
        pop.resp.push_back(risp);
        pop.comp.push_back(fac);
        pop.crom.push_back(s);
        pop.numvar.push_back(nv);
        for (std::size_t k : s1) {
            if (risp >= pop.resp[k]) pop.resp[k] = 0.0;
        }
        pop.permute(sort_desc_flip(pop.resp));
        std::vector<std::uint8_t> pr(pop.crom.size(), 0);
        const Index maxnv = *std::max_element(pop.numvar.begin(), pop.numvar.end());
        for (Index ipr = 1; ipr <= maxnv; ++ipr) {
            for (std::size_t k = 0; k < pop.numvar.size(); ++k) {
                if (pop.numvar[k] <= ipr && pop.numvar[k] > 0) {
                    pr[k] = 1;
                    break;
                }
            }
        }
        for (std::size_t k = pr.size(); k-- > 0;) {
            if (pr[k] == 0) {
                pop.crom.erase(pop.crom.begin() + static_cast<std::ptrdiff_t>(k));
                pop.resp.erase(pop.resp.begin() + static_cast<std::ptrdiff_t>(k));
                pop.comp.erase(pop.comp.begin() + static_cast<std::ptrdiff_t>(k));
                pop.numvar.erase(pop.numvar.begin() + static_cast<std::ptrdiff_t>(k));
                break;
            }
        }
        return N4M_OK;
    }

    // backw() followed by the caller's update() when nc is not empty.
    n4m_status_t backward(Population& pop, Index& cc, double& maxrisp, std::set<Chrom>& libb) {
        std::size_t crb = 0;  // 1-based as in backw.m
        if (!libb.empty()) {
            bool test1 = true;
            while (test1 && crb < pop.crom.size()) {
                ++crb;
                if (libb.count(pop.crom[crb - 1]) == 0) test1 = false;
            }
        } else {
            crb = 1;
        }
        Chrom nc = pop.crom[crb - 1];
        bool has_nc = true;
        double startresp = pop.resp[crb - 1];
        Chrom ncp;
        bool has_ncp = false, has_risp = false;
        double rispmax = 0.0, compmax = 0.0;
        bool impr = true;
        while (impr) {
            impr = false;
            libb.insert(nc);
            const std::vector<Index> start = find_genes(nc);
            if (start.size() > 1) {
                for (std::size_t i = 0; i < start.size(); ++i) {
                    std::vector<Index> varr = start;
                    varr.erase(varr.begin() + static_cast<std::ptrdiff_t>(i));
                    ++cc;
                    const CvFit f = cv_.evaluate(varr, maxcomp);
                    if (f.response >= startresp) {
                        impr = true;
                        ncp = nc;
                        ncp[static_cast<std::size_t>(start[i])] = 0;
                        has_ncp = true;
                        rispmax = f.response;
                        compmax = static_cast<double>(f.components);
                        has_risp = true;
                        startresp = f.response;
                        if (f.response > maxrisp) maxrisp = f.response;
                    }
                }
                nc = ncp;
                has_nc = has_ncp;
            }
        }
        if (!has_nc) return N4M_OK;
        return update(pop, nc, has_risp, rispmax, compmax);
    }

    Context& ctx_;
    const HybridGaCv& cv_;
    const GaParams& prm_;
    DrawSource& draws_;
    Index p_;
    std::size_t cr_;
    // [s1, s2] of the starting-population subset check, kept across runs.
    std::vector<std::size_t> s1_, s2_;
};

// Number of distinct chromosomes with 1..maxvar of p variables (saturated).
double n_chromosomes(Index p, Index maxvar) {
    double total = 0.0, comb = 1.0;
    for (Index k = 1; k <= std::min(p, maxvar) && total < 1e18; ++k) {
        comb = comb * static_cast<double>(p - k + 1) / static_cast<double>(k);
        total += comb;
    }
    return total;
}

}  // namespace

n4m_status_t select_by_ga(Context& ctx, const n4m_matrix_view_t& Xv, const n4m_matrix_view_t& Yv,
                          const GaParams& prm, DrawSource& draws, MethodResult& out) {
    try {
        Matrix X, Y;
        n4m_status_t st = selpls::read_dense(ctx, Xv, "X", X);
        if (st == N4M_OK) st = selpls::read_dense(ctx, Yv, "Y", Y);
        if (st != N4M_OK) return st;
        const Index n = X.rows, p = X.cols;
        if (Y.rows != n || Y.cols != 1) {
            ctx.set_error("GA-PLS (Leardi gapls) takes one response with one value per row of X");
            return N4M_ERR_SHAPE_MISMATCH;
        }
        const Index ng = prm.n_deletion_groups;
        if (prm.autoscaling < 0 || prm.autoscaling > 2 || ng < 2 || ng > n ||
            n - (n + ng - 1) / ng < 2 || p < 2 || prm.population_size < 2 ||
            !(prm.initial_variables_mean > 0.0 &&
              prm.initial_variables_mean < static_cast<double>(p)) ||
            prm.max_variables < 1 || !(prm.mutation_probability >= 0.0 &&
                                       prm.mutation_probability <= 1.0) ||
            !(prm.crossover_probability >= 0.0 && prm.crossover_probability <= 1.0) ||
            prm.backward_frequency < 1 || prm.n_runs < 1 || prm.max_components < 1 ||
            prm.n_evaluations < 1) {
            ctx.set_error("GA-PLS needs autoscaling in {0, 1, 2}, n_deletion_groups in [2, n] "
                          "with >= 2 training rows per group, >= 2 variables, population_size "
                          ">= 2, 0 < initial_variables_mean < p, max_variables >= 1, "
                          "probabilities in [0, 1] and positive backward_frequency, n_runs, "
                          "max_components and n_evaluations");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (n_chromosomes(p, prm.max_variables) < static_cast<double>(prm.population_size)) {
            ctx.set_error("GA-PLS: fewer distinct chromosomes than population_size; the "
                          "starting population could never be completed");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        st = draws.validate(ctx);
        if (st != N4M_OK) return st;
        std::vector<double> y(static_cast<std::size_t>(n));
        for (Index i = 0; i < n; ++i) y[static_cast<std::size_t>(i)] = Y.at(i, 0);
        const HybridGaCv cv(X, y, prm.autoscaling, ng);
        if (cv.degenerate()) {
            ctx.set_error("GA-PLS: a variable or the response is constant within a training "
                          "deletion group (zero scaling) or the response has no variance");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::vector<Index> all(static_cast<std::size_t>(p));
        std::iota(all.begin(), all.end(), Index{0});
        const CvFit full = cv.evaluate(all, prm.max_components);

        GaRunner ga(ctx, cv, prm, draws, p);
        ga.maxcomp = full.components;
        st = ga.run_all();
        if (st != N4M_OK) return st;
        st = draws.finish(ctx);
        if (st != N4M_OK) return st;

        // Stepwise according to the frequency of selection.
        std::vector<Index> order(static_cast<std::size_t>(p));
        std::iota(order.begin(), order.end(), Index{0});
        std::stable_sort(order.begin(), order.end(), [&](Index l, Index r) {
            return -ga.sel[static_cast<std::size_t>(l)] < -ga.sel[static_cast<std::size_t>(r)];
        });
        const Index kmax = std::min<Index>(p - 1, 200);
        std::vector<double> fin_n, fin_r, fin_c, fin_s;
        for (Index c = 1; c <= kmax; ++c) {
            const auto rank = static_cast<std::size_t>(c);
            const double a = ga.sel[static_cast<std::size_t>(order[rank - 1])];
            const double b = ga.sel[static_cast<std::size_t>(order[rank])];
            if (!(a > b)) continue;
            const std::vector<Index> cols(order.begin(), order.begin() + c);
            const CvFit f = cv.evaluate(cols, ga.maxcomp);
            double sep = std::sqrt(1.0 - f.response / 100.0) * cv.sy_all();
            sep = sep - sep / static_cast<double>(2 * n - 2);
            fin_n.push_back(static_cast<double>(c));
            fin_r.push_back(f.response);
            fin_c.push_back(static_cast<double>(f.components));
            fin_s.push_back(sep);
        }
        if (fin_n.empty()) {
            ctx.set_error("GA-PLS: every variable has the same selection frequency; the final "
                          "stepwise of the reference gapls has no model to choose");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const std::size_t k = first_max(fin_r);
        const auto nsel = static_cast<std::size_t>(fin_n[k]);
        std::vector<std::int64_t> selected(order.begin(),
                                           order.begin() + static_cast<std::ptrdiff_t>(nsel));
        std::sort(selected.begin(), selected.end());

        const auto m = static_cast<Index>(fin_n.size());
        std::vector<double> fin;
        for (const auto* row : {&fin_n, &fin_r, &fin_c, &fin_s}) {
            fin.insert(fin.end(), row->begin(), row->end());
        }
        out = MethodResult{};
        out.set_int64_vector("selected_indices", std::move(selected));
        out.set_double_matrix("selection_frequency", ga.sel, 1, p);
        out.set_int64_vector("variable_order",
                             std::vector<std::int64_t>(order.begin(), order.end()));
        out.set_double_matrix("final_stepwise", std::move(fin), 4, m);
        out.set_double_matrix("best_response_by_run", ga.best_resp, 1, prm.n_runs);
        out.set_double_matrix("best_components_by_run", ga.best_comp, 1, prm.n_runs);
        out.set_double_matrix("max_response_by_run", ga.max_resp_run, 1, prm.n_runs);
        out.set_double_matrix("evaluations_by_run", ga.evals, 1, prm.n_runs);
        out.set_double_matrix("best_chromosome_by_run", ga.best_chrom, prm.n_runs, p);
        out.set_scalar("all_variables_components", static_cast<double>(full.components));
        out.set_scalar("all_variables_response", full.response);
        out.set_scalar("best_response", fin_r[k]);
        out.set_scalar("best_components", fin_c[k]);
        out.set_scalar("best_n_variables", fin_n[k]);
        out.set_scalar("n_features", static_cast<double>(p));
        out.set_scalar("n_runs", static_cast<double>(prm.n_runs));
        out.set_scalar("n_evaluations", static_cast<double>(prm.n_evaluations));
        ctx.clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        ctx.set_error("out of memory while running GA-PLS selection");
        return N4M_ERR_OUT_OF_MEMORY;
    }
}

}  // namespace n4m::core
