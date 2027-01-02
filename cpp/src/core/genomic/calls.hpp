// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <cmath>
#include <cstdint>

#include "core/mixed/reduce.hpp"

namespace n4m::core::genomic {
using mixed::Matrix;
using mixed::Vector;
using std::size_t;
using Indices = std::vector<size_t>;
constexpr size_t block_size = 256;
constexpr double ploidy = 2;

// Borrowed marker-major bytes (3 missing, low bits first, each locus byte
// aligned) or samples x loci F64 in element strides (NaN missing).
struct Calls {
    size_t samples, markers;
    const uint8_t* packed = nullptr;
    const int8_t* bytes = nullptr;
    size_t extent = 0;
    Matrix doses{};
    bool valid() const;
    // Internal, after shape checks. Out-of-domain calls throw a status.
    double operator()(size_t i, size_t j) const;
};

// Row-major imputed tile, at most 256 columns. O(rows * width) words.
// Frequencies indexed by original locus. The optional mask is one byte/cell.
n4m_status_t impute(const Calls&,
                    const Indices& rows,
                    const Indices& markers,
                    const Vector& frequency,
                    Vector& tile,
                    std::vector<uint8_t>* missing = nullptr) noexcept;
}  // namespace n4m::core::genomic
