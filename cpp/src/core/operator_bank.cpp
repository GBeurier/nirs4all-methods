// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/operator_bank.hpp"

#include <limits>
#include <locale>
#include <sstream>

namespace n4m::core {
namespace {

std::string parameter_name(double value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream.precision(std::numeric_limits<double>::digits10);
    stream << value;
    return stream.str();
}

}  // namespace

std::string operator_name(n4m_operator_kind_t kind, const double* params, std::size_t count) {
    const auto value = [&](std::size_t index) {
        return index < count ? parameter_name(params[index]) : std::string("1");
    };
    switch (kind) {
        case N4M_OP_IDENTITY: return "identity";
        case N4M_OP_CENTER: return "center";
        case N4M_OP_AUTOSCALE: return "autoscale";
        case N4M_OP_PARETO_SCALE: return "Pareto";
        case N4M_OP_SNV: return "SNV";
        case N4M_OP_MSC: return "MSC";
        case N4M_OP_EMSC: return "EMSC";
        case N4M_OP_DETREND_POLY: return "detrend d" + value(0);
        case N4M_OP_SAVGOL_SMOOTH:
            return count ? "SG smooth w" + value(0) + " p" + value(1) : "SG smooth";
        case N4M_OP_SAVGOL_DERIVATIVE:
            return count ? "SG d" + value(2) + " w" + value(0) + " p" + value(1) : "SG d1";
        case N4M_OP_NORRIS_WILLIAMS:
            return count ? "NW d" + value(2) + " s" + value(0) + " g" + value(1)
                         : u8"Norris\u2013Williams";
        case N4M_OP_ASLS_BASELINE: return "AsLS";
        case N4M_OP_OSC: return "OSC";
        case N4M_OP_EPO: return "EPO";
        case N4M_OP_WAVELET_DENOISE: return "wavelet";
        case N4M_OP_FINITE_DIFFERENCE: return "diff d" + value(0);
        case N4M_OP_WHITTAKER: return count ? u8"Whittaker \u03bb" + value(0) : "Whittaker";
        case N4M_OP_FCK: return "FCK";
        case N4M_OP_GAUSSIAN: return count ? u8"Gaussian \u03c3" + value(0) : "Gaussian";
        case N4M_OP_LVSE: return "LVSE";
    }
    return "operator " + std::to_string(static_cast<std::int32_t>(kind));
}

std::vector<std::string> operator_names(const std::vector<std::int32_t>& kinds,
                                        const std::vector<std::int32_t>& offsets,
                                        const std::vector<double>& params) {
    std::vector<std::string> names;
    names.reserve(kinds.size());
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto count = static_cast<std::size_t>(offsets[i + 1] - offsets[i]);
        names.push_back(operator_name(static_cast<n4m_operator_kind_t>(kinds[i]),
                                      count ? params.data() + offsets[i] : nullptr, count));
    }
    return names;
}

std::vector<std::string> chain_names(const std::vector<std::int32_t>& offsets,
                                     const std::vector<std::string>& operators) {
    std::vector<std::string> names;
    for (std::size_t c = 1; c < offsets.size(); ++c) {
        std::string name;
        for (auto i = offsets[c - 1]; i < offsets[c]; ++i) {
            if (i > offsets[c - 1]) name += u8" \u203a ";
            name += operators[static_cast<std::size_t>(i)];
        }
        names.push_back(std::move(name));
    }
    return names;
}

}  // namespace n4m::core
