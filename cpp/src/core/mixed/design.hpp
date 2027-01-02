// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <cstdint>

#include "reduce.hpp"

namespace n4m::core::mixed {
using Keys = std::vector<int64_t>;
using Indices = std::vector<size_t>;
// Each variable expands to a numeric column, treatment indicators in
// declared order, or the columns of a keyed numeric table. Keys are I64.
enum class Kind { numeric, factor, lookup };
struct Variable {
    Kind kind = Kind::numeric;
    Keys keys{};
    size_t baseline = 0, width = 1;
    Matrix table{};
};
struct Design {
    std::vector<Variable> variables;
    // One product per term. First variable varies fastest.
    std::vector<Indices> terms;
    bool intercept = true;
};
struct Column {
    const int64_t* keys = nullptr;
    Matrix numeric{};
};
struct Encoded {
    size_t columns = 0;
    Vector x;
    RankQR rank;
};
// O(n*p) output and QR scratch plus key indices. Apply the identical
// immutable Design to a new batch, including levels absent at training.
n4m_status_t encode(const Design&, size_t rows, const std::vector<Column>&, Encoded&) noexcept;
// Residuals of the alias equations, in pivot order, for a fitted
// reduction. Returns the row in normalized coordinates in scaled.
Vector fixed_aliases(const Reduction&, const double* fixed, Vector& scaled);
bool estimable(const RankQR&, const Vector& contrast);
}  // namespace n4m::core::mixed
