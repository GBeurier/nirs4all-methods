// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "exploration.hpp"
#include "spectral_noise.hpp"

namespace n4m::estimator {
namespace {
using namespace exploration;

const Strings names = {"minimum",
                       "maximum",
                       "range",
                       "mean",
                       "std",
                       "l2_norm",
                       "rms",
                       "area",
                       "absolute_area",
                       "slope",
                       "offset",
                       "peak_count",
                       "largest_prominence",
                       "noise",
                       "signal_to_noise",
                       "roughness",
                       "missing_count",
                       "infinite_count",
                       "zero_count",
                       "saturated_count"};

Codes select(const Params& params) {
    std::string list = params.get_string("descriptors");
    Codes indices;
    if (list == "all") {
        indices.resize(names.size());
        std::iota(indices.begin(), indices.end(), 0);
    } else {
        for (size_t start = 0;;) {
            size_t end = list.find(',', start);
            auto key = list.substr(start, end - start);
            key.erase(0, key.find_first_not_of(" \t"));
            key.erase(key.find_last_not_of(" \t") + 1);
            auto it = std::find(names.begin(), names.end(), key);
            require(it != names.end(), "unknown spectral descriptor '", key, "'");
            auto index = static_cast<size_t>(it - names.begin());
            require(std::find(indices.begin(), indices.end(), index) == indices.end(),
                    "duplicate descriptor ",
                    key);
            indices.push_back(index);
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
    }
    return indices;
}

// At a flat peak the whole plateau shares the same two bases. Search
// through equal-height peaks until reaching a strictly higher summit.
void peaks(const Vector& y, double& count, double& prominence) {
    count = prominence = 0;
    for (size_t i = 1; i + 1 < y.size(); ++i) {
        if (y[i] <= y[i - 1])
            continue;
        size_t end = i;
        while (end + 1 < y.size() && y[end + 1] == y[i])
            ++end;
        if (end + 1 < y.size() && y[end + 1] < y[i]) {
            ++count;
            double left = y[i], right = y[i];
            for (size_t j = i; j && y[j - 1] <= y[i]; --j)
                left = std::min(left, y[j - 1]);
            for (size_t j = end + 1; j < y.size() && y[j] <= y[i]; ++j)
                right = std::min(right, y[j]);
            prominence = std::max(prominence, y[i] - std::max(left, right));
        }
        i = end;
    }
}

class Descriptors final : public Adapter {
    static constexpr uint32_t tag = 0x3144534e;  // NSD1
    Codes indices;
    Vector axis;
    double threshold = 0;
    bool ignore = false, need_noise = false, need_peaks = false;
    Result report;
    void configure(const Params& params) {
        indices = select(params);
        ignore = params.get_bool("ignore_missing");
        Strings labels;
        for (auto index : indices) {
            labels.push_back(names[index]);
            need_noise |= index == 13 || index == 14;
            need_peaks |= index == 11 || index == 12;
        }
        finite(axis);
        for (size_t j = 1; j < axis.size(); ++j)
            require(axis[j] != axis[j - 1] && (axis[j] > axis[j - 1]) == (axis[1] > axis[0]),
                    "axis must be strictly monotone");
        require(!axis.empty() && threshold >= 0 && std::isfinite(threshold),
                "invalid saturation threshold or axis");
        report.set_string_vector("column_names", std::move(labels));
        report.set_scalar("saturation_threshold", threshold);
    }
    void describe(const Vector& x, const Vector& y, Vector& second, Vector& result) const {
        size_t n = y.size();
        double count = static_cast<double>(n);
        auto bounds = std::minmax_element(y.begin(), y.end());
        result[0] = *bounds.first;
        result[1] = *bounds.second;
        result[2] = result[1] - result[0];
        double scale = std::max(std::abs(result[0]), std::abs(result[1]));
        if (scale == 0)
            scale = 1;
        double mx = 0, my = 0, energy = 0, absolute = 0;
        for (size_t j = 0; j < n; ++j) {
            mx += x[j] - x[0];
            my += y[j] - y[0];
            double v = y[j] / scale;
            energy += v * v;
            absolute += std::abs(y[j]);
        }
        mx /= count;
        my /= count;
        result[3] = y[0] + my;
        result[5] = scale * std::sqrt(energy);
        result[6] = scale * std::sqrt(energy / count);
        double xx = 0, xy = 0, yy = 0, area = 0, abs_area = 0, rough = 0;
        second.clear();
        for (size_t j = 0; j < n; ++j) {
            double dx = (x[j] - x[0]) - mx, dy = (y[j] - y[0]) - my;
            xx += dx * dx;
            xy += dx * dy;
            yy += (dy / scale) * (dy / scale);
            if (j) {
                double half = (x[j] - x[j - 1]) * .5;
                area += half * (y[j] + y[j - 1]);
                abs_area += std::abs(half) * (std::abs(y[j]) + std::abs(y[j - 1]));
                rough += std::abs(y[j] - y[j - 1]);
            }
            if (need_noise && j >= 2)
                second.push_back(y[j] - 2 * y[j - 1] + y[j - 2]);
        }
        result[4] = scale * std::sqrt(yy / count);
        result[7] = area;
        result[8] = abs_area;
        if (xx > 0) {
            result[9] = xy / xx;
            result[10] = result[3] - result[9] * (x[0] + mx);
        }
        if (need_peaks)
            peaks(y, result[11], result[12]);
        if (!second.empty()) {
            finite(second);
            result[13] = noise_sigma(second);
            if (result[13] > 0)
                result[14] = (absolute / count) / result[13];
        }
        if (n > 1)
            result[15] = rough / (count - 1);
    }

public:
    uint64_t capabilities() const noexcept override {
        return N4M_CAP_TRANSFORM | N4M_CAP_SERIALIZABLE;
    }
    int64_t n_features_in() const noexcept override {
        return static_cast<int64_t>(axis.size());
    }
    int64_t transform_cols() const noexcept override {
        return static_cast<int64_t>(indices.size());
    }
    int64_t n_outputs() const noexcept override {
        return 0;
    }
    const Result* fit_result() const noexcept override {
        return &report;
    }
    n4m_status_t
    columns(n4m_context_t* ctx, const Params& params, int64_t, Columns& out) const override {
        return checked(ctx, [&] {
            out = exactly(static_cast<int64_t>(select(params).size()));
        });
    }
    n4m_status_t fit(n4m_context_t* ctx, const Params& params, const FitInputs& in) override {
        return checked(ctx, [&] {
            size_t n = size(in.X->rows), p = size(in.X->cols);
            axis.resize(p);
            if (in.axis)
                std::copy_n(in.axis, p, axis.begin());
            else
                std::iota(axis.begin(), axis.end(), 0.);
            threshold = params.get_double("saturation_threshold");
            if (threshold == -1) {
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = 0; j < p; ++j) {
                        double a = value(*in.X, i, j);
                        if (std::isfinite(a))
                            threshold = std::max(threshold, std::abs(a));
                    }
                if (threshold < 0) {
                    auto requested = select(params);
                    require(std::find(requested.begin(), requested.end(), 19) == requested.end(),
                            "saturation fit needs a finite channel or an explicit threshold");
                    threshold = 0;
                }
            }
            configure(params);
        });
    }
    n4m_status_t transform(n4m_context_t* ctx, const View& input, View& out) const override {
        return checked(ctx, [&] {
            Vector x, y, second, row(names.size());
            for (size_t i = 0; i < size(input.rows); ++i) {
                x.clear();
                y.clear();
                std::fill(row.begin(), row.begin() + 16, missing);
                std::fill(row.begin() + 16, row.end(), 0);
                for (size_t j = 0; j < axis.size(); ++j) {
                    double a = value(input, i, j);
                    if (!std::isfinite(a)) {
                        ++row[std::isnan(a) ? 16 : 17];
                        continue;
                    }
                    row[18] += a == 0;
                    row[19] += std::abs(a) >= threshold;
                    x.push_back(axis[j]);
                    y.push_back(a);
                }
                if (!y.empty() && (ignore || y.size() == axis.size()))
                    describe(x, y, second, row);
                for (size_t j = 0; j < indices.size(); ++j)
                    put(out, i, j, row[indices[j]]);
            }
        });
    }
    n4m_status_t save_state(n4m_context_t*, std::vector<StateBlock>& out) const override {
        Writer io;
        io(axis, threshold);
        out.push_back({tag, std::move(io.w.bytes)});
        return N4M_OK;
    }
    n4m_status_t load_state(n4m_context_t* ctx,
                            const Params& params,
                            const std::vector<StateBlock>& blocks) override {
        return checked(
            ctx,
            [&] {
                require(blocks.size() == 1 && blocks[0].tag == tag, "expected one NSD1 block");
                auto& bytes = blocks[0].bytes;
                Reader io{{bytes.data(), bytes.size()}};
                io(axis, threshold);
                require(!io.r.remaining(), "trailing descriptor state");
                configure(params);
            },
            N4M_ERR_CORRUPT_BUFFER);
    }
    n4m_status_t check_params(n4m_context_t* ctx, const Params& params) const override {
        return params.get_double("saturation_threshold") == -1
                   ? N4M_OK
                   : check_double(ctx, params, "saturation_threshold", threshold);
    }
};
}  // namespace
std::unique_ptr<Adapter> make_spectral_descriptors(const MethodSpec&) {
    return std::make_unique<Descriptors>();
}
}  // namespace n4m::estimator
