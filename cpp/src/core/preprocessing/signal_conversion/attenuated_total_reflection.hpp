// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Attenuated total reflection (ATR) of a thick sample that absorbs weakly: the
// absorbance of N reflections is A N d_e / L, with A the absorbance of the
// same sample in transmission over the path L and d_e the effective thickness of
// Harrick and du Pre (1966), Appl. Opt. 5, 1739. d_e is proportional to the
// wavelength, and it is the exact first order of the Fresnel reflectance.
#pragma once

#include <vector>

namespace n4m::core {

enum class AtrPolarization { kUnpolarized = 0, kPerpendicular = 1, kParallel = 2 };

struct AtrGeometry {
    double crystal_index, sample_index;
    double angle;        // degrees, from the normal of the surface
    double reflections;  // N
    AtrPolarization polarization;
    double path_length;  // L, mm
};

// The factor N d_e / L of each wavelength (nm). False when there is no total
// reflection or when a value is out of range.
bool atr_factors(const AtrGeometry& geometry,
                 const std::vector<double>& wavelengths,
                 std::vector<double>& factors);

}  // namespace n4m::core
