// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Absorbance of a mixture (Beer-Lambert): A = C E, with the concentrations C
// (samples x components) and the spectra E (components x channels). Each
// spectrum is a sum of Voigt bands on the grid `axis`, in the unit of the grid:
// centre, standard deviation sigma of the Gaussian, half width at half maximum
// gamma of the Lorentzian. gamma = 0 is the Gaussian, sigma = 0 the Lorentzian.
#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

namespace n4m::core {

struct BandTable {
    std::vector<double> axis;
    std::vector<double> center, sigma, amplitude;
    std::vector<double> gamma;            // empty: every band is Gaussian
    std::vector<std::int64_t> component;  // empty: one component
    bool area = false;                    // amplitude is the area, else the peak height
};

// Voigt profile of unit area at distance x from the centre: Re w(z) / (sigma
// sqrt(2 pi)), z = (x + i gamma) / (sigma sqrt(2)), w the Faddeeva function.
// sigma >= 0, gamma >= 0, not both zero.
double voigt_profile(double x, double sigma, double gamma) noexcept;

// The reason why the table does not describe `n_components` spectra, or null.
const char* band_table_error(const BandTable& bands, std::int64_t n_components) noexcept;

// E, row-major. The table has no error.
std::vector<double> component_spectra(const BandTable& bands, std::int64_t n_components);

// out = X E for X of n_components columns and out of the width of E.
[[nodiscard]] n4m_status_t mix_components(const n4m_matrix_view_t& X,
                                          const std::vector<double>& spectra,
                                          n4m_matrix_view_t& out);

}  // namespace n4m::core
