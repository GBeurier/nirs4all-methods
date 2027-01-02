// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "core/mixed/reml.hpp"
#include "parents.hpp"
#include "relationship.hpp"
namespace n4m::core::genomic {
struct Pool {
    std::vector<int64_t> ids;
    Matrix kernel{};  // null for identity
};
// Separate pools: maternal and paternal general effects and their product
// (Technow et al. 2014). A shared pool has one general effect per parent and
// one specific effect per unordered cross, with optional reciprocal terms:
// the effect of a parent as mother minus as father, and the antisymmetric
// part of the product (Griffing 1956, Cockerham & Weir 1977).
struct Crossing {
    bool shared = false, general_reciprocal = false, specific_reciprocal = false;
    size_t terms() const {
        return shared ? size_t{2} + general_reciprocal + specific_reciprocal : 3;
    }
    // Covariances between crosses (m, f) and (k, l) from the relationships
    // K(m,k), K(m,l), K(f,k) and K(f,l). Separate pools use the outer two.
    template<class Write>
    void covariances(double mk, double ml, double fk, double fl, Write write) const {
        if (!shared) {
            write(0, mk);
            write(1, fl);
            write(2, mk * fl);
            return;
        }
        size_t h = 2;
        write(0, mk + ml + fk + fl);
        write(1, mk * fl + ml * fk);
        if (general_reciprocal)
            write(h++, mk - ml - fk + fl);
        if (specific_reciprocal)
            write(h, mk * fl - ml * fk);
    }
    // Variance of one cross, from the relationships of its parents. Differences
    // of equal relationships leave rounding noise, which would grow into an
    // effect of its own. They count as zero.
    template<class Write>
    void variances(double mm, double mf, double ff, Write write) const {
        covariances(mm, mf, mf, ff, [&](size_t h, double v) {
            const double scale = product(h) ? mm * ff : mm + ff;
            write(h, shared && !(v > 1e-12 * scale) ? 0. : v);
        });
    }
    bool product(size_t term) const {
        return shared ? term == 1 || term == size_t{2} + general_reciprocal : term == 2;
    }
};
struct Combining {
    std::vector<Cross> observed;
    Crossing model;
    std::vector<Vector> kernels;  // one g*g matrix per term
    mixed::Result fit;
};
// Plots index the observed pairs, unique unless `segregation` is given. That
// array holds g rows of terms() variances of the record means around their
// cross, see segregation(). Pass one pool twice with Crossing::shared.
// terms()*g*g kernels plus mixed workspace. Predictions use the same pools,
// O(h*g+g^2) scratch. PEV is for the total latent value of the cross mean
// including fixed effects. A term that cancels for every cross, such as a
// reciprocal effect between equal profiles, fails as Reason::no_variation.
n4m_status_t crosses(const Pool&,
                     const Pool&,
                     const std::vector<Cross>& observed,
                     const mixed::Data&,
                     const mixed::Options&,
                     Combining&,
                     const Vector& variance = {},
                     const Crossing& = {},
                     const Vector& segregation = {}) noexcept;
n4m_status_t predict_crosses(const Pool&,
                             const Pool&,
                             const Combining&,
                             const std::vector<Cross>& query,
                             const Vector& fixed,
                             std::vector<mixed::Prediction>&) noexcept;
// Variance of a mean of n plants around the mean of their cross, in units of
// each variance component. With independent marker effects linkage only
// enters the specific terms of a shared pool, which assume unlinked loci.
// Pairs are rows of the two panels. A missing call takes the mean
// heterozygosity of its parent relative to the markers, at most complete. g*terms() output,
// O((a+b+g)*m) work.
n4m_status_t segregation(const Calls& mothers,
                         const Coding&,
                         const Calls& fathers,
                         const Coding&,
                         const std::vector<Cross>& pairs,
                         const Vector& plants,
                         const Crossing&,
                         Vector&) noexcept;
// Heterozygous share h of each row, sum of x(2-x) over the denominator of
// the relationship.
n4m_status_t heterozygosity(const Calls&, const Coding&, Vector&) noexcept;
}  // namespace n4m::core::genomic
