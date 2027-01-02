// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "calls.hpp"
namespace n4m::core::genomic {
inline constexpr size_t unknown = SIZE_MAX;
struct Individual {
    size_t mother = unknown, father = unknown;  // rows, in any order
    double selfed = 0;                          // generations after the cross, infinity for a DH
};
struct Founding {
    double inbreeding = 0;  // of founders, before their own selfing
    // Probability that the unknown second parent is the known one.
    double selfing = 0;
    size_t groups = 0;       // the first rows are groups of founders, not individuals
    bool grandsire = false;  // the first column holds the sire of the mother
};
struct Lineage {
    size_t individuals = 0;                         // rows after the groups
    Indices order;                                  // parents first, zero-based individuals
    std::vector<Individual> links;                  // known individuals only, zero-based
    std::vector<std::pair<double, double>> shares;  // expected share of each link
    Vector contributions;                           // individuals by groups
};
// Validate, order and resolve the groups. O(n*(1+groups)). On failure `row`
// is the first offending row: a cycle, a group with parents, or an
// individual without a group where groups are declared.
n4m_status_t
lineage(const std::vector<Individual>&, const Founding&, Lineage&, size_t& row) noexcept;
struct Kinship {
    Vector relationship;  // square, individuals in row order
    // Inbreeding and variance of an individual given its parents. Zero
    // variance marks a clone, for example a self of a doubled haploid.
    Vector inbreeding, mendelian;
};
// Tabular method (Henderson 1976), O(n^2) work and n*n doubles.
n4m_status_t kinship(const Lineage&, const Founding&, Kinship&) noexcept;
// The same without the square: `relationship` stays empty. O(n) doubles and,
// for each parent in a generation, one pass over its ancestors and its mates'.
n4m_status_t inbreeding(const Lineage&, const Founding&, Kinship&) noexcept;
struct Triplets {
    Indices rows, columns;  // lower triangle, sorted by row then column
    Vector values;
};
// Inverse from the parental equations (Henderson 1976, Quaas 1976).
// INVALID_ARGUMENT when an individual has no Mendelian variance.
n4m_status_t inverse_kinship(const Lineage&, const Vector& mendelian, Triplets&) noexcept;

// Single-step relationship of Legarra et al. (2009) and Christensen and Lund (2010).
struct Blend {
    double weight = .05;        // share of the pedigree relationship in the genomic one
    bool align = true;          // match the mean and the mean diagonal of the pedigree block
    double tau = 1, omega = 1;  // Martini et al. (2018)
};
enum class Mismatch { none, pedigree, scale, genomic };
// A is n by n, G is g by g, `genotyped` holds the rows of G in A. The result
// replaces A. O(n^2*g) work and at most 3*(n-g)*g + 128*n + 4*g*g doubles.
n4m_status_t single_step(
    Vector& A, const Vector& G, const Indices& genotyped, const Blend&, Mismatch& failure) noexcept;
// The same from the inverse of A to the inverse of the result, without a full
// relationship. The inverse of the pedigree block is what elimination of the
// others leaves. A few g*g doubles and the factor of the inverse.
n4m_status_t single_step(const Triplets& inverse,
                         size_t n,
                         const Vector& G,
                         const Indices& genotyped,
                         const Blend&,
                         Triplets& result,
                         Mismatch& failure) noexcept;
}  // namespace n4m::core::genomic
