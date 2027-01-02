// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "qc.hpp"
namespace n4m::core::genomic {
enum class Kernel { additive, standardized, dominance, epistasis, gaussian };
struct Spec {
    Kernel kind = Kernel::additive;
    double gamma = 1;
    // Ordered original columns for a segment or pruned panel. Empty uses QC.kept.
    Indices markers;
};
struct Coding {
    Kernel kind;
    double gamma, denominator;
    size_t width;
    Indices rows, markers;
    Vector frequency, multiplier;  // in selected order
    double code(double x, size_t j) const;
};
// O(g+m) state. Same immutable panel and allele order throughout.
n4m_status_t coding(const QC&, const Spec&, Coding&) noexcept;
// Raw lower product for a contiguous batch of selected markers. The first
// batch resets the triangle. On failure discard the caller's workspace.
// g*g doubles supplied by caller, at most 256*g scratch.
n4m_status_t
accumulate(const Calls&, const Coding&, size_t first, size_t end, Vector& lower) noexcept;
n4m_status_t relationship(const Calls&, const Coding&, Vector& train) noexcept;
// Query order as supplied, reference columns in Coding.rows order.
// h*g output and h diagonals, at most 256*(g+h)+g scratch.
n4m_status_t cross_rows(const Calls& reference,
                        const Coding&,
                        const Calls& query,
                        Vector& cross,
                        Vector& diagonal) noexcept;
}  // namespace n4m::core::genomic
