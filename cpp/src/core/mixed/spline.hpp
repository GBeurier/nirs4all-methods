// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include "reduce.hpp"

namespace n4m::core::mixed {
// Random part of a natural cubic spline, for independent effects of one
// variance (Green and Silverman, 1994, chapter 2, and Verbyla et al., 1999).
// The values at the knots are Q (Q'Q)^-1 R^(1/2) u and the second derivatives
// at the inner knots R^(-1/2) u.
class Spline {
public:
    // Three increasing knots or more. Throws std::invalid_argument.
    explicit Spline(const Vector& given);
    // The value at x of each effect. A straight line continues the curve
    // outside the knots.
    Vector at(double x) const;

private:
    Vector knots;            // with a range of 9, the scale of ASReml-R
    Vector values, bending;  // knots by effects
    double origin, unit;
};
}  // namespace n4m::core::mixed
