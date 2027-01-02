// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Manifest-driven conformance suite for the generic estimator surface.
// Every estimator in the compiled manifest is fitted on a train split,
// predicts held-out rows, round-trips through N4ME with bitwise-identical
// outputs, and refuses missing or unused inputs.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "n4m/n4m.h"

#include "fixtures/mb_pls_fixtures.hpp"

#define CHECK(expr)                                                                   \
    do {                                                                              \
        if (!(expr)) throw std::runtime_error(std::string(#expr) + " @" + current_); \
    } while (0)

namespace {

std::string current_;

constexpr int64_t kTrain = 36;
constexpr int64_t kTest = 12;
constexpr int64_t kCols = 12;

n4m_matrix_view_t view(double* data, int64_t rows, int64_t cols) {
    n4m_matrix_view_t v{};
    CHECK(n4m_matrix_view_init_rowmajor(&v, data, rows, cols, N4M_DTYPE_F64) == N4M_OK);
    return v;
}

// Deterministic smooth spectra with a linear response.
struct Data {
    std::vector<double> x_train, y_train, x_test, x_target;
    Data() {
        auto spectrum = [](int64_t i, int64_t j) {
            const double a = std::sin(0.37 * static_cast<double>(i) + 0.11);
            const double b = std::cos(0.23 * static_cast<double>(i * i % 17));
            const double t = static_cast<double>(j) / kCols;
            return a * std::exp(-8.0 * (t - 0.3) * (t - 0.3)) +
                   b * std::exp(-10.0 * (t - 0.7) * (t - 0.7)) + 0.05 * std::sin(static_cast<double>(i) * 1.7 + static_cast<double>(j));
        };
        for (int64_t i = 0; i < kTrain + kTest; ++i) {
            std::vector<double>& x = i < kTrain ? x_train : x_test;
            double y = 0.0;
            for (int64_t j = 0; j < kCols; ++j) {
                const double v = spectrum(i, j);
                x.push_back(v);
                y += (j % 3 == 0 ? 1.5 : -0.4) * v;
            }
            if (i < kTrain) y_train.push_back(y + 0.01 * std::sin(3.1 * static_cast<double>(i)));
        }
        for (int64_t i = 0; i < kTrain; ++i) {
            for (int64_t j = 0; j < kCols; ++j) x_target.push_back(spectrum(i + 101, j) + 0.2);
        }
    }
};

struct Inputs {
    Data data;
    n4m_matrix_view_t X{}, Y{}, Xt{}, Ysurv{}, Yjoint{};
    std::vector<int64_t> feature_groups, blocks, labels;
    std::vector<double> axis, surv, joint;
    Inputs() {
        X = view(data.x_train.data(), kTrain, kCols);
        Y = view(data.y_train.data(), kTrain, 1);
        // PLS-Cox: (time, event) rows, the hazard rising with y, every
        // fourth row censored.
        for (int64_t i = 0; i < kTrain; ++i) {
            const double response = data.y_train[static_cast<size_t>(i)];
            surv.push_back(std::exp(-0.5 * response) *
                           (1.0 + 0.01 * static_cast<double>(i)));
            surv.push_back(i % 4 == 3 ? 0.0 : 1.0);
            joint.push_back(response);
            for (int64_t j = 0; j < 3; ++j) {
                const double feature = data.x_train[static_cast<size_t>(i * kCols + j)];
                joint.push_back(0.5 * response + 0.1 * feature);
            }
        }
        Ysurv = view(surv.data(), kTrain, 2);
        Yjoint = view(joint.data(), kTrain, 4);
        Xt = view(data.x_target.data(), kTrain, kCols);
        for (int64_t j = 0; j < kCols; ++j) feature_groups.push_back(j / 4);
        for (int64_t j = 0; j < kCols; ++j) axis.push_back(1000.0 + 2.0 * static_cast<double>(j));
        blocks = {4, 4, 4};
        // Three classes with non-contiguous ids, balanced by response terciles.
        std::vector<double> sorted(data.y_train);
        std::sort(sorted.begin(), sorted.end());
        for (double v : data.y_train) {
            labels.push_back(v < sorted[kTrain / 3] ? 10 : v < sorted[2 * kTrain / 3] ? 20 : 30);
        }
    }
    // Inputs the method requires, plus Y.
    n4m_fit_inputs_v1_t for_method(const n4m_method_info_v1_t& info) {
        n4m_fit_inputs_v1_t in{};
        in.struct_size = sizeof(in);
        in.X = &X;
        auto wants = [&](n4m_fit_input_t k) { return info.inputs[k] != N4M_INPUT_NONE; };
        if (wants(N4M_FIT_INPUT_LABELS)) {
            in.labels = labels.data();
            in.n_labels = kTrain;
        }
        if (wants(N4M_FIT_INPUT_Y)) {
            in.Y = &Y;
            if (std::strcmp(info.method_id, "models.heads.pls_cox") == 0) in.Y = &Ysurv;
            if (std::strcmp(info.method_id, "models.multiblock.o2pls") == 0 ||
                std::strcmp(info.method_id, "models.pls.pls_canonical") == 0 ||
                std::strcmp(info.method_id, "models.pls.pls_svd") == 0) in.Y = &Yjoint;
        }
        if (wants(N4M_FIT_INPUT_FEATURE_GROUPS)) {
            in.feature_groups = feature_groups.data();
            in.n_feature_groups = kCols;
        }
        if (wants(N4M_FIT_INPUT_BLOCKS)) {
            in.block_sizes = blocks.data();
            in.n_blocks = static_cast<int64_t>(blocks.size());
        }
        if (wants(N4M_FIT_INPUT_AXIS)) {
            in.axis = axis.data();
            in.n_axis = kCols;
        }
        if (wants(N4M_FIT_INPUT_TARGET_DOMAIN)) in.X_target = &Xt;
        return in;
    }
};

// Parameters the test must supply (required, no default).
void fill_required(int32_t index, n4m_params_t* params) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t pi{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
        if (pi.has_default) continue;
        // N-PLS tensor modes: 12 columns = 3 x 4.
        if (std::strcmp(pi.name, "mode_j") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 3) == N4M_OK);
        } else if (std::strcmp(pi.name, "mode_k") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 4) == N4M_OK);
        } else if (std::strcmp(pi.name, "top_k") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 4) == N4M_OK);
        } else if (std::strcmp(pi.name, "start") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "end") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 10) == N4M_OK);
        } else if (std::strcmp(pi.name, "num_samples") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 8) == N4M_OK);
        } else if (std::strcmp(pi.name, "thresholds") == 0) {
            const double v[] = {0.05, 0.1, 0.3};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 3) == N4M_OK);
        } else if (std::strcmp(pi.name, "alpha_thresholds") == 0) {
            const double v[] = {0.95, 0.99};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "splices") == 0) {
            const double v[] = {1008.0, 1016.0};  // within the 1000-1022 test axis
            CHECK(n4m_params_set_double_array(params, pi.name, v, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "wavelengths") == 0) {
            const double v[] = {1000.0, 1005.0, 1010.0, 1015.0, 1022.0};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 5) == N4M_OK);
        } else if (std::strcmp(pi.name, "band_centers") == 0 ||
                   std::strcmp(pi.name, "band_sigmas") == 0 ||
                   std::strcmp(pi.name, "band_amplitudes") == 0) {
            // One band for each column of X.
            const double low = pi.name[5] == 'c' ? 1000.0 : 1.0;
            std::vector<double> v;
            std::vector<int64_t> component;
            for (int64_t j = 0; j < kCols; ++j) {
                v.push_back(low + 0.5 * static_cast<double>(j));
                component.push_back(j);
            }
            CHECK(n4m_params_set_double_array(params, pi.name, v.data(), kCols) == N4M_OK);
            CHECK(n4m_params_set_int_array(params, "band_components", component.data(), kCols) ==
                  N4M_OK);
        } else if (std::strcmp(pi.name, "white_reference") == 0) {
            const std::vector<double> v(static_cast<size_t>(kCols), 4.0);
            CHECK(n4m_params_set_double_array(params, pi.name, v.data(), kCols) == N4M_OK);
        } else if (std::strcmp(pi.name, "edges") == 0) {
            const double v[] = {-0.5, 0.0, 0.5};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 3) == N4M_OK);
        } else if (std::strcmp(pi.name, "kernel_size") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 5) == N4M_OK);
        } else if (std::strcmp(pi.name, "alphas") == 0) {
            const double v[] = {0.0, 1.0};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "sigmas") == 0) {
            const double v[] = {1.0, 2.0};
            CHECK(n4m_params_set_double_array(params, pi.name, v, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "n_neighbors") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 10) == N4M_OK);
        } else if (std::strcmp(pi.name, "window_size") == 0) {
            CHECK(n4m_params_set_int(params, pi.name, 12) == N4M_OK);
        } else if (std::strcmp(pi.name, "chain_offsets") == 0 ||
                   std::strcmp(pi.name, "stage_offsets") == 0) {
            // AOM chains: identity, then a first-order detrend (chain_params {1}).
            const int64_t v[] = {0, 1, 2};
            CHECK(n4m_params_set_int_array(params, pi.name, v, 3) == N4M_OK);
        } else if (std::strcmp(pi.name, "op_kinds") == 0) {
            const int64_t v[] = {N4M_OP_IDENTITY, N4M_OP_DETREND_POLY};
            CHECK(n4m_params_set_int_array(params, pi.name, v, 2) == N4M_OK);
        } else if (std::strcmp(pi.name, "param_offsets") == 0) {
            const int64_t v[] = {0, 0, 1};
            CHECK(n4m_params_set_int_array(params, pi.name, v, 3) == N4M_OK);
            const double order = 1.0;
            CHECK(n4m_params_set_double_array(params, "chain_params", &order, 1) == N4M_OK);
        } else if (std::strcmp(pi.name, "n_components_per_block") == 0 ||
                   std::strcmp(pi.name, "n_unique_per_block") == 0) {
            // One per test block (3 blocks of 4 columns).
            const int64_t v[] = {1, 1, 1};
            CHECK(n4m_params_set_int_array(params, pi.name, v, 3) == N4M_OK);
        } else {
            throw std::runtime_error(std::string("no test value for required parameter ") +
                                     pi.name + " @" + current_);
        }
    }
    // cow.m refuses a segment longer than the spectrum (default interval_size 32 > 12 columns).
    if (std::strcmp(info.method_id, "preprocessing.alignment.cow_align") == 0) {
        CHECK(n4m_params_set_int(params, "interval_size", 5) == N4M_OK);
        CHECK(n4m_params_set_int(params, "max_shift", 2) == N4M_OK);
    }
    // irf.m defaults (windows of 10, 20 initial windows, 1000 iterations) exceed
    // the 12 test columns.
    if (std::strcmp(info.method_id, "selection.irf") == 0) {
        CHECK(n4m_params_set_int(params, "window_size", 3) == N4M_OK);
        CHECK(n4m_params_set_int(params, "initial_intervals", 4) == N4M_OK);
        CHECK(n4m_params_set_int(params, "n_iterations", 20) == N4M_OK);
    }
}

// States that retain training rows export only when the caller allows it.
std::vector<unsigned char> export_bytes(n4m_context_t* ctx, const n4m_estimator_t* est) {
    int32_t idx = -1;
    uint64_t caps = 0;
    CHECK(n4m_estimator_info(est, &idx, &caps) == N4M_OK);
    uint32_t flags = 0;
    size_t size = 0;
    if ((caps & N4M_CAP_RETAINS_TRAINING_ROWS) != 0) {
        CHECK(n4m_estimator_export_size(ctx, est, 0, &size) == N4M_ERR_INVALID_ARGUMENT);
        flags = N4M_EXPORT_ALLOW_TRAINING_ROWS;
    }
    CHECK(n4m_estimator_export_size(ctx, est, flags, &size) == N4M_OK);
    std::vector<unsigned char> bytes(size);
    size_t written = 0;
    CHECK(n4m_estimator_export_to_buffer(ctx, est, flags, bytes.data(), size, &written) ==
          N4M_OK);
    CHECK(written == size);
    return bytes;
}

// ---- N4ME semantic mutations ------------------------------------------------

uint64_t fnv1a64(const unsigned char* data, size_t size) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t get_le(const std::vector<unsigned char>& b, size_t pos, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v |= static_cast<uint64_t>(b[pos + static_cast<size_t>(i)]) << (8 * i);
    return v;
}

void put_le(std::vector<unsigned char>& b, size_t pos, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[pos + static_cast<size_t>(i)] = static_cast<unsigned char>(v >> (8 * i));
}

// Recomputes the trailing FNV-1a checksum: the mutations below test semantic
// consistency, not corruption detection.
void reseal(std::vector<unsigned char>& b) { put_le(b, b.size() - 8, fnv1a64(b.data(), b.size() - 8)); }

// Name, byte range of the whole entry, byte offset of the first value and
// value count of each N4ME parameter, in payload order.
struct ParamSlot {
    std::string name;
    size_t begin;
    size_t end;
    size_t offset;
    uint64_t count;
};
// Offset of the u32 parameter count: magic, format, writer ABI, method id.
size_t param_count_offset(const std::vector<unsigned char>& b) {
    return 20 + 4 + static_cast<size_t>(get_le(b, 20, 4));
}
std::vector<ParamSlot> param_slots(const std::vector<unsigned char>& b) {
    size_t pos = param_count_offset(b);
    const uint64_t n = get_le(b, pos, 4);
    pos += 4;
    std::vector<ParamSlot> slots;
    for (uint64_t k = 0; k < n; ++k) {
        const size_t begin = pos;
        const size_t name_len = get_le(b, pos, 4);
        std::string name(reinterpret_cast<const char*>(b.data() + pos + 4), name_len);
        pos += 4 + name_len;
        const size_t width = get_le(b, pos, 4) == N4M_METHOD_PARAM_STRING ? 1 : 8;
        pos += 4;
        const uint64_t count = get_le(b, pos, 8);
        pos += 8;
        CHECK(pos <= b.size() && count <= (b.size() - pos) / width);
        slots.push_back({name, begin, pos + width * count, pos, count});
        pos += width * count;
    }
    return slots;
}

const ParamSlot* find_slot(const std::vector<ParamSlot>& slots, const char* name) {
    for (const ParamSlot& s : slots)
        if (s.name == name) return &s;
    return nullptr;
}

// The payload without parameter `name` (count decremented, checksum
// recomputed): what a writer that never stored it produces.
std::vector<unsigned char> without_param(const std::vector<unsigned char>& b, const char* name) {
    const auto slots = param_slots(b);
    const ParamSlot* s = find_slot(slots, name);
    CHECK(s != nullptr);
    std::vector<unsigned char> out(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(s->begin));
    out.insert(out.end(), b.begin() + static_cast<std::ptrdiff_t>(s->end), b.end());
    const size_t at = param_count_offset(out);
    const uint64_t n = get_le(out, at, 4) - 1;
    for (int i = 0; i < 4; ++i) out[at + static_cast<size_t>(i)] = static_cast<unsigned char>(n >> (8 * i));
    reseal(out);
    return out;
}

bool in_bounds(const n4m_param_info_v1_t& pi, double v) {
    return std::isfinite(v) && (std::isnan(pi.min_value) || v >= pi.min_value) &&
           (std::isnan(pi.max_value) || v <= pi.max_value);
}

// Writes a different valid value into the first element of a parameter;
// false when the manifest leaves no other value.
bool mutate(std::vector<unsigned char>& b, const ParamSlot& slot, const n4m_param_info_v1_t& pi) {
    if (slot.count == 0) return false;
    if (pi.type == N4M_METHOD_PARAM_STRING) {
        b[slot.offset] ^= 1;
        return true;
    }
    const uint64_t raw = get_le(b, slot.offset, 8);
    if (pi.type == N4M_METHOD_PARAM_DOUBLE || pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
        double v = 0.0;
        std::memcpy(&v, &raw, 8);
        for (double w : {v * 2.0 + 1.0, v / 2.0, v - 1.0}) {
            if (w != v && in_bounds(pi, w)) {
                uint64_t bits = 0;
                std::memcpy(&bits, &w, 8);
                put_le(b, slot.offset, bits);
                return true;
            }
        }
        return false;
    }
    const auto v = static_cast<int64_t>(raw);
    int64_t w = v;
    if (pi.type == N4M_METHOD_PARAM_BOOL) {
        w = 1 - v;
    } else if (pi.type == N4M_METHOD_PARAM_ENUM) {
        if (pi.n_choices < 2) return false;
        w = (v + 1) % pi.n_choices;
    } else if (in_bounds(pi, static_cast<double>(v + 1))) {
        w = v + 1;
    } else if (in_bounds(pi, static_cast<double>(v - 1))) {
        w = v - 1;
    } else {
        return false;
    }
    put_le(b, slot.offset, static_cast<uint64_t>(w));
    return true;
}

int recorded_refusals = 0;

// Every parameter the state records refuses a different value at import
// (checksum recomputed); a payload with another parameter mutated either is
// refused or round-trips unchanged.
void semantic_mutations(n4m_context_t* ctx, int32_t index, const n4m_method_info_v1_t& info,
                        const std::vector<unsigned char>& bytes) {
    std::vector<unsigned char> same = bytes;
    reseal(same);
    CHECK(same == bytes);
    const auto slots = param_slots(bytes);
    CHECK(slots.size() <= static_cast<size_t>(info.n_params));
    size_t matched = 0;
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t pi{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
        const ParamSlot* slot = find_slot(slots, pi.name);
        if (slot == nullptr) {
            // Optional enums, empty arrays and elided scalars omit their defaults.
            CHECK(pi.has_default == 1 && pi.recorded == 0 &&
                  (((pi.type == N4M_METHOD_PARAM_ENUM || pi.type == N4M_METHOD_PARAM_INT_ARRAY ||
                     pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) &&
                    pi.default_length == 0) ||
                   ((pi.type == N4M_METHOD_PARAM_INT || pi.type == N4M_METHOD_PARAM_ENUM ||
                     pi.type == N4M_METHOD_PARAM_BOOL || pi.type == N4M_METHOD_PARAM_DOUBLE) &&
                    pi.default_length == 1)));
            continue;
        }
        ++matched;
        std::vector<unsigned char> mutated = bytes;
        if (!mutate(mutated, *slot, pi)) {
            CHECK(pi.recorded == 0);
            continue;
        }
        reseal(mutated);
        n4m_estimator_t* back = nullptr;
        const n4m_status_t st =
            n4m_estimator_import_from_buffer(ctx, mutated.data(), mutated.size(), &back);
        if (pi.recorded != 0) {
            if (st != N4M_ERR_CORRUPT_BUFFER) {
                throw std::runtime_error(std::string("recorded parameter ") + pi.name +
                                         " accepted a contradicting value @" + current_);
            }
            ++recorded_refusals;
            continue;
        }
        if (st == N4M_OK) {
            CHECK(export_bytes(ctx, back) == mutated);
            n4m_estimator_destroy(back);
        }
    }
    CHECK(matched == slots.size());
}

// Classifiers: labels from the fitted classes, decision width, probabilities
// summing to one when defined, bitwise N4ME round trip.
void conformance_classifier(n4m_context_t* ctx, const n4m_estimator_t* est, Inputs& in) {
    int64_t n_classes = 0, count = 0;
    CHECK(n4m_estimator_n_outputs(est, &n_classes) == N4M_OK && n_classes == 3);
    std::vector<int64_t> classes(3);
    CHECK(n4m_estimator_classes(est, classes.data(), 3, &count) == N4M_OK && count == 3);
    CHECK((classes == std::vector<int64_t>{10, 20, 30}));
    auto X_test = view(in.data.x_test.data(), kTest, kCols);
    std::vector<int64_t> labels(kTest), labels2(kTest);
    CHECK(n4m_estimator_predict_labels(ctx, est, &X_test, labels.data(), kTest) == N4M_OK);
    for (int64_t v : labels) CHECK(v == 10 || v == 20 || v == 30);
    std::vector<double> decision(static_cast<size_t>(kTest * 3)), decision2(decision.size());
    auto D = view(decision.data(), kTest, 3);
    CHECK(n4m_estimator_decision_function(ctx, est, &X_test, &D) == N4M_OK);
    std::vector<double> proba(decision.size());
    auto P = view(proba.data(), kTest, 3);
    int32_t idx = -1;
    uint64_t caps = 0;
    CHECK(n4m_estimator_info(est, &idx, &caps) == N4M_OK);
    if ((caps & N4M_CAP_PREDICT_PROBA) != 0) {
        CHECK(n4m_estimator_predict_proba(ctx, est, &X_test, &P) == N4M_OK);
        for (int64_t i = 0; i < kTest; ++i) {
            double sum = 0.0;
            for (int64_t c = 0; c < 3; ++c) sum += proba[static_cast<size_t>(i * 3 + c)];
            CHECK(std::fabs(sum - 1.0) < 1e-12);
        }
    } else {
        CHECK(n4m_estimator_predict_proba(ctx, est, &X_test, &P) == N4M_ERR_UNSUPPORTED);
    }
    std::vector<double> pred(kTest);
    auto Pr = view(pred.data(), kTest, 1);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &Pr) == N4M_ERR_UNSUPPORTED);
    const auto bytes = export_bytes(ctx, est);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    CHECK(n4m_estimator_predict_labels(ctx, back, &X_test, labels2.data(), kTest) == N4M_OK);
    CHECK(labels == labels2);
    auto D2 = view(decision2.data(), kTest, 3);
    CHECK(n4m_estimator_decision_function(ctx, back, &X_test, &D2) == N4M_OK);
    CHECK(decision == decision2);
    CHECK(export_bytes(ctx, back) == bytes);
    n4m_estimator_destroy(back);
}

// Sample filters: a 0/1 keep mask that keeps rows, identical for column-major
// input, and an identical mask after an N4ME round trip when serializable.
void conformance_sample_filter(n4m_context_t* ctx, const n4m_estimator_t* est, Inputs& in,
                               const n4m_method_info_v1_t& info) {
    std::vector<uint8_t> mask(kTrain, 2), mask2(kTrain, 2);
    const n4m_matrix_view_t* Y = &in.Y;
    CHECK(n4m_estimator_apply_mask(ctx, est, &in.X, Y, mask.data(), kTrain) == N4M_OK);
    int64_t kept = 0;
    for (uint8_t m : mask) {
        CHECK(m <= 1);
        kept += m;
    }
    CHECK(kept > 0);
    if (info.inputs[N4M_FIT_INPUT_Y] == N4M_INPUT_REQUIRED) {
        CHECK(n4m_estimator_apply_mask(ctx, est, &in.X, nullptr, mask2.data(), kTrain) != N4M_OK);
    }
    std::vector<double> x_cm(static_cast<size_t>(kTrain * kCols));
    for (int64_t i = 0; i < kTrain; ++i) {
        for (int64_t j = 0; j < kCols; ++j) {
            x_cm[static_cast<size_t>(j * kTrain + i)] = in.data.x_train[static_cast<size_t>(i * kCols + j)];
        }
    }
    n4m_matrix_view_t Xc{};
    CHECK(n4m_matrix_view_init_colmajor(&Xc, x_cm.data(), kTrain, kCols, N4M_DTYPE_F64) == N4M_OK);
    CHECK(n4m_estimator_apply_mask(ctx, est, &Xc, Y, mask2.data(), kTrain) == N4M_OK);
    CHECK(mask2 == mask);
    int64_t cols = 0;
    CHECK(n4m_estimator_transform_cols(est, &cols) != N4M_OK);
    if ((info.capabilities & N4M_CAP_SERIALIZABLE) == 0) {
        size_t size = 0;
        CHECK(n4m_estimator_export_size(ctx, est, 0, &size) != N4M_OK);
        return;
    }
    const auto bytes = export_bytes(ctx, est);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    std::fill(mask2.begin(), mask2.end(), uint8_t{2});
    CHECK(n4m_estimator_apply_mask(ctx, back, &in.X, Y, mask2.data(), kTrain) == N4M_OK);
    CHECK(mask2 == mask);
    CHECK(export_bytes(ctx, back) == bytes);
    n4m_estimator_destroy(back);
}

// Selectors and pure transformers: out-of-sample transform, selected columns,
// and bitwise N4ME round trip.
void conformance_transform_only(n4m_context_t* ctx, const n4m_estimator_t* est, Inputs& in,
                                const n4m_method_info_v1_t& info) {
    int64_t cols = 0;
    CHECK(n4m_estimator_transform_cols(est, &cols) == N4M_OK && cols > 0);
    CHECK((info.roles & N4M_ROLE_SELECTOR) == 0 || cols <= kCols);
    std::vector<double> out(static_cast<size_t>(kTest * cols)), out2(out.size());
    auto X_test = view(in.data.x_test.data(), kTest, kCols);
    auto O = view(out.data(), kTest, cols);
    CHECK(n4m_estimator_transform(ctx, est, &X_test, &O) == N4M_OK);
    if ((info.roles & N4M_ROLE_SELECTOR) != 0) {
        std::vector<int64_t> idx(static_cast<size_t>(cols));
        int64_t count = 0;
        CHECK(n4m_estimator_selected_indices(est, idx.data(), cols, &count) == N4M_OK);
        CHECK(count == cols);
        std::sort(idx.begin(), idx.end());
        for (int64_t i = 0; i < kTest; ++i) {
            for (int64_t j = 0; j < cols; ++j) {
                CHECK(out[static_cast<size_t>(i * cols + j)] ==
                      in.data.x_test[static_cast<size_t>(i * kCols + idx[static_cast<size_t>(j)])]);
            }
        }
    }
    // Column-major (R/MATLAB layout) input and output give identical values.
    {
        std::vector<double> x_cm(static_cast<size_t>(kTest * kCols)), o_cm(out.size());
        for (int64_t i = 0; i < kTest; ++i) {
            for (int64_t j = 0; j < kCols; ++j) {
                x_cm[static_cast<size_t>(j * kTest + i)] =
                    in.data.x_test[static_cast<size_t>(i * kCols + j)];
            }
        }
        n4m_matrix_view_t Xc{}, Oc{};
        CHECK(n4m_matrix_view_init_colmajor(&Xc, x_cm.data(), kTest, kCols, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_matrix_view_init_colmajor(&Oc, o_cm.data(), kTest, cols, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_estimator_transform(ctx, est, &Xc, &Oc) == N4M_OK);
        for (int64_t i = 0; i < kTest; ++i) {
            for (int64_t j = 0; j < cols; ++j) {
                CHECK(std::memcmp(&o_cm[static_cast<size_t>(j * kTest + i)],
                                  &out[static_cast<size_t>(i * cols + j)], sizeof(double)) == 0);
            }
        }
    }
    const auto bytes = export_bytes(ctx, est);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    auto O2 = view(out2.data(), kTest, cols);
    CHECK(n4m_estimator_transform(ctx, back, &X_test, &O2) == N4M_OK);
    // Bitwise: NaN is a valid output of some transformers.
    CHECK(std::memcmp(out.data(), out2.data(), out.size() * sizeof(double)) == 0);
    CHECK(export_bytes(ctx, back) == bytes);
    n4m_estimator_destroy(back);
}

void breeding(n4m_context_t* ctx, int32_t index, bool hybrid) {
    double x[64]{}, y[16]{}, prediction[16]{}, replay[16]{};
    int64_t codes[3][16]{};
    for (int i = 0; i < 16; ++i) {
        y[i] = i % 5;
        codes[0][i] = i / 4;
        codes[1][i] = hybrid ? i % 4 : i % 4 / 2;
        codes[2][i] = i % 2;
        for (int j = 0; j < (hybrid ? 4 : 2); ++j)
            x[i * (hybrid ? 4 : 2) + j] = 2 * ((i >> (3 - j)) & 1);
    }
    auto X = view(x, 16, hybrid ? 4 : 2), Y = view(y, 16, 1);
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &X;
    in.Y = &Y;
    const char* a[] = {"A", "B", "C", "D"};
    const char* b[] = {"a", "b", "c", "d"};
    const char* keys[] = {hybrid ? "mother" : "genotype", hybrid ? "father" : "trial", "block"};
    n4m_named_input_v1_t names[3]{};
    n4m_matrix_view_t factors[3]{};
    for (int j = 0; j < 3; ++j) {
        CHECK(n4m_matrix_view_init_rowmajor(&factors[j], codes[j], 16, 1, N4M_DTYPE_I64) == N4M_OK);
        names[j] = {sizeof(names[0]),
                    N4M_NAMED_FACTOR,
                    keys[j],
                    &factors[j],
                    j ? b : a,
                    j && !hybrid ? 2 : 4,
                    nullptr,
                    0};
    }
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    const double variance[] = {1, 2, .5, 1}, stage[] = {.6, 1};
    CHECK(n4m_params_set_double_array(params, "variance", variance, hybrid ? 4 : 1) == N4M_OK);
    if (!hybrid)
        CHECK(n4m_params_set_double_array(params, "stage_variance", stage, 2) == N4M_OK);
    n4m_estimator_t *est = nullptr, *back = nullptr;
    CHECK(n4m_estimator_create(ctx, current_.c_str(), params, &est) == N4M_OK);
    n4m_params_destroy(params);
    CHECK(n4m_estimator_fit(ctx, est, &in) == N4M_ERR_INVALID_ARGUMENT);
    in.named = names;
    in.n_named = hybrid ? 2 : 3;
    CHECK(n4m_estimator_fit(ctx, est, &in) == N4M_OK);
    auto P = view(prediction, 16, 1), Q = view(replay, 16, 1);
    CHECK(n4m_estimator_predict(ctx, est, &X, &P) == N4M_OK);
    const auto bytes = export_bytes(ctx, est);
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    CHECK(n4m_estimator_predict(ctx, back, &X, &Q) == N4M_OK);
    CHECK(std::memcmp(prediction, replay, sizeof(replay)) == 0);
    CHECK(std::abs(prediction[0] - (hybrid ? .77458408 : 1.52205882)) < 1e-8);
    n4m_estimator_destroy(back);
    n4m_estimator_destroy(est);
}

void test_exploration_distances(n4m_context_t* ctx) {
    double x[] = {3, 4, 0, 0, 1, 2}, y[] = {0, 0, 3, 4, 1, 2};
    auto X = view(x, 3, 2), Y = view(y, 3, 2);
    int64_t groups[] = {7, 7, -4};
    for (bool paired : {false, true}) {
        current_ = paired ? "diagnostics.paired_distances" : "diagnostics.repetition_spread";
        int32_t index = -1;
        CHECK(n4m_method_find(current_.c_str(), &index) == N4M_OK);
        n4m_fit_inputs_v1_t in{};
        in.struct_size = sizeof(in);
        in.X = &X;
        n4m_method_result_t* result = nullptr;
        CHECK(n4m_procedure_run(ctx, index, nullptr, &in, &result) == N4M_ERR_INVALID_ARGUMENT);
        if (paired) {
            in.Y = &Y;
        } else {
            in.groups = groups;
            in.n_groups = 3;
        }
        CHECK(n4m_procedure_run(ctx, index, nullptr, &in, &result) == N4M_OK);
        const double* values = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(result, "distances", &values, &rows, &cols) ==
              N4M_OK);
        CHECK(rows == 3 && cols == 1 && values[0] == (paired ? 5 : 2.5));
        CHECK(values[0] == values[1] && (paired ? values[2] == 0 : std::isnan(values[2])));
        n4m_method_result_destroy(result);
    }
}

void conformance(n4m_context_t* ctx, Inputs& spectra, int32_t index) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    current_ = info.method_id;
    if (info.kind != N4M_METHOD_ESTIMATOR) return;
    if (current_ == "models.genomic.hybrid_gblup" || current_ == "models.genomic.two_stage") {
        breeding(ctx, index, current_ == "models.genomic.hybrid_gblup");
        return;
    }
    Inputs markers;
    // The same latent response on fractional allele doses in [0, 2].
    for (auto* values : {&markers.data.x_train, &markers.data.x_test})
        for (auto& x : *values) x = 1.0 + x / 3.0;
    Inputs& in = current_.find(".genomic.") != std::string::npos ? markers : spectra;

    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    fill_required(index, params);
    // Random frog's default initial subset (20) exceeds the 12 test columns.
    if (std::strcmp(info.method_id, "selection.random_frog") == 0) {
        CHECK(n4m_params_set_int(params, "initial_size", 6) == N4M_OK);
    }
    // The test spectra have rank 4; the calibration's PLS paths stop there.
    if (std::strcmp(info.method_id, "aom_pop.calibration") == 0) {
        CHECK(n4m_params_set_int(params, "max_components", 4) == N4M_OK);
    }
    CHECK(n4m_params_validate(ctx, params) == N4M_OK);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, info.method_id, params, &est) == N4M_OK);
    n4m_params_destroy(params);

    // Not fitted yet.
    int32_t unfitted_rows = -1;
    CHECK(n4m_estimator_contains_training_rows(est, &unfitted_rows) == N4M_ERR_NOT_FITTED);
    n4m_fit_inputs_v1_t inputs = in.for_method(info);
    if (current_ == "models.mixed.mixed_model") {
        // This regressor takes labelled columns and returns a query result.
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_ERR_INVALID_ARGUMENT);
        inputs.X = nullptr;
        inputs.Y = &in.Y;
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
        inputs.Y = nullptr;
        n4m_method_result_t* result = nullptr;
        CHECK(n4m_estimator_query(ctx, est, "predict", &inputs, &result) == N4M_OK);
        const double* pred = nullptr;
        int64_t rows, cols;
        CHECK(n4m_method_result_get_double_matrix(result, "mean", &pred, &rows, &cols) == N4M_OK);
        CHECK(rows == 1 && cols == 1 && std::isfinite(pred[0]));
        n4m_method_result_destroy(result);
        n4m_estimator_destroy(est);
        return;
    }
    const int64_t response_cols = inputs.Y == &in.Yjoint ? in.Yjoint.cols : 1;
    const auto prediction_size = static_cast<size_t>(kTest * response_cols);
    std::vector<double> pred(prediction_size), pred2(prediction_size);
    auto X_test = view(in.data.x_test.data(), kTest, kCols);
    auto P = view(pred.data(), kTest, response_cols);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &P) == N4M_ERR_NOT_FITTED);

    // Missing / unused inputs are refused and leave the estimator unfitted.
    for (int k = 0; k < N4M_FIT_INPUT_COUNT; ++k) {
        if (info.inputs[k] != N4M_INPUT_REQUIRED || k == N4M_FIT_INPUT_Y) continue;
        n4m_fit_inputs_v1_t missing = inputs;
        if (k == N4M_FIT_INPUT_FEATURE_GROUPS) missing.feature_groups = nullptr;
        if (k == N4M_FIT_INPUT_BLOCKS) missing.block_sizes = nullptr;
        if (k == N4M_FIT_INPUT_AXIS) missing.axis = nullptr;
        if (k == N4M_FIT_INPUT_TARGET_DOMAIN) missing.X_target = nullptr;
        if (k == N4M_FIT_INPUT_LABELS) missing.labels = nullptr;
        CHECK(n4m_estimator_fit(ctx, est, &missing) == N4M_ERR_INVALID_ARGUMENT);
    }
    if (info.inputs[N4M_FIT_INPUT_GROUPS] == N4M_INPUT_NONE) {
        n4m_fit_inputs_v1_t extra = inputs;
        std::vector<int64_t> groups(kTrain, 0);
        extra.groups = groups.data();
        extra.n_groups = kTrain;
        CHECK(n4m_estimator_fit(ctx, est, &extra) == N4M_ERR_INVALID_ARGUMENT);
    }

    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    int32_t fitted = 0, idx = -1;
    uint64_t caps = 0;
    CHECK(n4m_estimator_is_fitted(est, &fitted) == N4M_OK && fitted == 1);
    CHECK(n4m_estimator_info(est, &idx, &caps) == N4M_OK && idx == index);
    CHECK(caps == info.capabilities);
    int32_t retains = -1;
    CHECK(n4m_estimator_contains_training_rows(est, &retains) == N4M_OK);
    CHECK(retains == ((caps & N4M_CAP_RETAINS_TRAINING_ROWS) != 0 ? 1 : 0));
    if ((caps & N4M_CAP_SERIALIZABLE) != 0) {
        semantic_mutations(ctx, index, info, export_bytes(ctx, est));
    } else {
        for (int32_t p = 0; p < info.n_params; ++p) {
            n4m_param_info_v1_t pi{};
            pi.struct_size = sizeof(pi);
            CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK && pi.recorded == 0);
        }
    }
    // Role interfaces and fitted capabilities agree both ways.
    const bool predicts = (info.roles & N4M_ROLE_REGRESSOR) != 0;
    const bool transforms = (info.roles & (N4M_ROLE_TRANSFORMER | N4M_ROLE_SELECTOR)) != 0;
    CHECK(predicts == ((caps & N4M_CAP_PREDICT) != 0));
    CHECK(transforms == ((caps & N4M_CAP_TRANSFORM) != 0));
    CHECK(((info.roles & N4M_ROLE_CLASSIFIER) != 0) == ((caps & N4M_CAP_PREDICT_LABELS) != 0));
    CHECK(((info.roles & N4M_ROLE_SELECTOR) != 0) == ((caps & N4M_CAP_SELECTED_INDICES) != 0));
    CHECK(((info.roles & N4M_ROLE_SAMPLE_FILTER) != 0) == ((caps & N4M_CAP_APPLY_MASK) != 0));
    int64_t n_in = 0, n_out = 0;
    CHECK(n4m_estimator_n_features_in(est, &n_in) == N4M_OK && n_in == kCols);
    if ((info.roles & N4M_ROLE_CLASSIFIER) != 0) {
        conformance_classifier(ctx, est, in);
        n4m_estimator_destroy(est);
        return;
    }
    CHECK(n4m_estimator_n_outputs(est, &n_out) == N4M_OK && n_out == (predicts ? response_cols : 0));
    if ((info.roles & N4M_ROLE_SAMPLE_FILTER) != 0) {
        conformance_sample_filter(ctx, est, in, info);
        n4m_estimator_destroy(est);
        return;
    }

    if (!predicts) {
        CHECK(n4m_estimator_predict(ctx, est, &X_test, &P) == N4M_ERR_UNSUPPORTED);
        conformance_transform_only(ctx, est, in, info);
        n4m_estimator_destroy(est);
        return;
    }

    // Out-of-sample predictions are finite and informative.
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &P) == N4M_OK);
    double spread = 0.0;
    for (double v : pred) {
        CHECK(std::isfinite(v));
        spread += std::fabs(v - pred[0]);
    }
    CHECK(spread > 0.0);
    // Column-major (R/MATLAB layout) input and output give the same result.
    {
        std::vector<double> x_cm(static_cast<size_t>(kTest * kCols)), p_cm(prediction_size);
        for (int64_t i = 0; i < kTest; ++i) {
            for (int64_t j = 0; j < kCols; ++j) {
                x_cm[static_cast<size_t>(j * kTest + i)] =
                    in.data.x_test[static_cast<size_t>(i * kCols + j)];
            }
        }
        n4m_matrix_view_t Xc{}, Pc{};
        CHECK(n4m_matrix_view_init_colmajor(&Xc, x_cm.data(), kTest, kCols, N4M_DTYPE_F64) == N4M_OK);
        CHECK(n4m_matrix_view_init_colmajor(&Pc, p_cm.data(), kTest, response_cols, N4M_DTYPE_F64) ==
              N4M_OK);
        CHECK(n4m_estimator_predict(ctx, est, &Xc, &Pc) == N4M_OK);
        for (int64_t i = 0; i < kTest; ++i) {
            for (int64_t j = 0; j < response_cols; ++j) {
                const double expected = pred[static_cast<size_t>(i * response_cols + j)];
                CHECK(std::fabs(p_cm[static_cast<size_t>(j * kTest + i)] - expected) <=
                      1e-12 * (1.0 + std::fabs(expected)));
            }
        }
    }
    auto bad = view(pred.data(), kTest - 1, response_cols);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &bad) == N4M_ERR_SHAPE_MISMATCH);

    std::vector<double> scores;
    int64_t tcols = 0;
    if ((caps & N4M_CAP_TRANSFORM) != 0) {
        CHECK(n4m_estimator_transform_cols(est, &tcols) == N4M_OK && tcols > 0);
        scores.resize(static_cast<size_t>(kTest * tcols));
        auto S = view(scores.data(), kTest, tcols);
        CHECK(n4m_estimator_transform(ctx, est, &X_test, &S) == N4M_OK);
    } else {
        auto S = view(pred2.data(), kTest, 1);
        CHECK(n4m_estimator_transform(ctx, est, &X_test, &S) == N4M_ERR_UNSUPPORTED);
    }

    // N4ME round trip: identical outputs and identical re-export.
    const auto bytes = export_bytes(ctx, est);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    auto P2 = view(pred2.data(), kTest, response_cols);
    CHECK(n4m_estimator_predict(ctx, back, &X_test, &P2) == N4M_OK);
    CHECK(std::memcmp(pred.data(), pred2.data(), sizeof(double) * prediction_size) == 0);
    if ((caps & N4M_CAP_TRANSFORM) != 0) {
        std::vector<double> scores2(scores.size());
        auto S2 = view(scores2.data(), kTest, tcols);
        CHECK(n4m_estimator_transform(ctx, back, &X_test, &S2) == N4M_OK);
        CHECK(std::memcmp(scores.data(), scores2.data(), sizeof(double) * scores.size()) == 0);
    }
    CHECK(export_bytes(ctx, back) == bytes);
    uint64_t back_caps = 0;
    CHECK(n4m_estimator_info(back, &idx, &back_caps) == N4M_OK && back_caps == caps);

    if (current_ == "models.regularized.ridge") {
        const auto current = n4m_get_abi_version_minor();
        for (const auto minor : {31U, current + 1U}) {
            auto skew = bytes;
            put_le(skew, 12, minor);
            reseal(skew);
            n4m_estimator_t* refused = nullptr;
            CHECK(n4m_estimator_import_from_buffer(ctx, skew.data(), skew.size(), &refused) ==
                  N4M_ERR_VERSION_INCOMPATIBLE);
            CHECK(refused == nullptr);
            if (minor < current)
                CHECK(std::strcmp(n4m_context_last_error(ctx),
                                  "the model was saved by an earlier release of Methods: fit it again") == 0);
        }
    }

    // Corruption and size limits fail closed.
    auto corrupt = bytes;
    corrupt[corrupt.size() / 2] ^= 0x40;
    n4m_estimator_t* none = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, corrupt.data(), corrupt.size(), &none) ==
          N4M_ERR_CORRUPT_BUFFER);
    CHECK(none == nullptr);
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size() - 9, &none) !=
          N4M_OK);
    CHECK(n4m_context_set_max_state_bytes(ctx, bytes.size() - 1) == N4M_OK);
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &none) ==
          N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_context_set_max_state_bytes(ctx, uint64_t{256} << 20) == N4M_OK);

    n4m_estimator_destroy(back);
    n4m_estimator_destroy(est);
}

void test_introspection_and_params(n4m_context_t* ctx) {
    current_ = "introspection";
    int32_t count = 0;
    CHECK(n4m_method_count(&count) == N4M_OK && count > 0);
    int32_t index = -1;
    CHECK(n4m_method_find("no.such.method", &index) == N4M_ERR_INVALID_ARGUMENT && index == -1);
    CHECK(n4m_method_find("models.pls.pls_regression", &index) == N4M_OK);

    // Descriptor rules: short struct_size is refused and zeroed.
    n4m_method_info_v1_t info{};
    info.struct_size = 4;
    CHECK(n4m_method_info_v1(index, &info) == N4M_ERR_INVALID_ARGUMENT);
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    CHECK((info.roles & N4M_ROLE_REGRESSOR) != 0 && (info.roles & N4M_ROLE_TRANSFORMER) != 0);

    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    int64_t v = 0, n = 0;
    CHECK(n4m_params_get_int(params, "n_components", &v, 1, &n) == N4M_OK && v == 2 && n == 1);
    CHECK(n4m_params_get_int(params, "solver", &v, 1, &n) == N4M_OK && v == N4M_SOLVER_NIPALS);
    CHECK(n4m_params_set_enum(params, "solver", "simpls") == N4M_OK);
    CHECK(n4m_params_get_int(params, "solver", &v, 1, &n) == N4M_OK && v == N4M_SOLVER_SIMPLS);
    CHECK(n4m_params_set_enum(params, "solver", "bogus") == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "n_components", 0) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params, "no_such", 1) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_double(params, "n_components", 2.0) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_bool(params, "scale_y", 2) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_bool(params, "scale_y", 0) == N4M_OK);

    // Params belong to one method.
    int32_t other = -1;
    CHECK(n4m_method_find("models.pls.cppls", &other) == N4M_OK);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, "models.pls.cppls", params, &est) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(est == nullptr);
    n4m_params_destroy(params);

    // Required parameters without default are named.
    CHECK(n4m_method_find("models.specialized.tensor_pls", &index) == N4M_OK);
    CHECK(n4m_estimator_create(ctx, "models.specialized.tensor_pls", nullptr, &est) ==
          N4M_ERR_INVALID_ARGUMENT);
    CHECK(std::strstr(n4m_context_last_error(ctx), "mode_j") != nullptr);
}

// The generic PLS estimator reproduces n4m_estimators_pls_fit.
void test_pls_fit_simple_equivalence(n4m_context_t* ctx, Inputs& in) {
    current_ = "pls_fit_simple equivalence";
    std::vector<double> coef(kCols), xm(kCols), ym(1);
    CHECK(n4m_estimators_pls_fit(in.data.x_train.data(), in.data.y_train.data(),
                                 static_cast<int32_t>(kTrain), static_cast<int32_t>(kCols), 1, 2,
                                 coef.data(), xm.data(), ym.data(), nullptr) == N4M_OK);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, "models.pls.pls_fit_simple", nullptr, &est) == N4M_OK);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &in.X;
    inputs.Y = &in.Y;
    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    std::vector<double> pred(kTest);
    auto X_test = view(in.data.x_test.data(), kTest, kCols);
    auto P = view(pred.data(), kTest, 1);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &P) == N4M_OK);
    for (int64_t i = 0; i < kTest; ++i) {
        double ref = ym[0];
        for (int64_t j = 0; j < kCols; ++j) {
            ref += (in.data.x_test[static_cast<size_t>(i * kCols + j)] - xm[static_cast<size_t>(j)]) *
                   coef[static_cast<size_t>(j)];
        }
        CHECK(std::fabs(ref - pred[static_cast<size_t>(i)]) <= 1e-9 * (1.0 + std::fabs(ref)));
    }
    n4m_estimator_destroy(est);
}

// Estimators over kernels that also predict their own training rows
// reproduce those predictions (bitwise when the same kernel path runs).
void test_in_sample_equivalence(n4m_context_t* ctx, Inputs& in) {
    n4m_config_t* cfg = nullptr;
    CHECK(n4m_config_create(&cfg) == N4M_OK);
    std::vector<n4m_matrix_view_t> blocks;
    for (int64_t b = 0; b < 3; ++b) {
        n4m_matrix_view_t v = in.X;
        v.data = in.data.x_train.data() + 4 * b;
        v.cols = 4;
        blocks.push_back(v);
    }
    const int32_t per_block[] = {1, 1, 1};
    struct Case {
        const char* method_id;
        double tolerance;  // 0: bitwise
        n4m_status_t status;
        n4m_method_result_t* result;
    };
    Case cases[] = {
        {"models.pls.kernel", 0.0, N4M_OK, nullptr},
        {"models.local.lw_pls", 0.0, N4M_OK, nullptr},
        {"models.specialized.missing_aware_nipals", 0.0, N4M_OK, nullptr},
        // In-sample GPR uses (K + s2 I) alpha = y; predict evaluates K alpha.
        {"models.specialized.gpr_pls", 1e-9, N4M_OK, nullptr},
        // In-sample SO-PLS / ROSA accumulate scores; predict is the affine map.
        {"models.multiblock.so_pls", 1e-10, N4M_OK, nullptr},
        {"models.multiblock.rosa", 1e-10, N4M_OK, nullptr},
        {"models.heads.pls_glm", 0.0, N4M_OK, nullptr},
        {"models.heads.pls_cox", 0.0, N4M_OK, nullptr},
    };
    cases[0].status = n4m_estimators_kernel_pls_fit(ctx, cfg, 1, 0.0, 1.0, 3, &in.X, &in.Y,
                                                    &cases[0].result);
    cases[1].status = n4m_estimators_lw_pls_fit(ctx, cfg, &in.X, &in.Y, 10, &cases[1].result);
    cases[2].status =
        n4m_estimators_missing_aware_nipals_fit(ctx, cfg, &in.X, &in.Y, &cases[2].result);
    cases[3].status =
        n4m_estimators_gpr_pls_fit(ctx, cfg, &in.X, &in.Y, 1.0, 1e-3, 0, &cases[3].result);
    cases[4].status = n4m_estimators_so_pls_fit(ctx, cfg, blocks.data(), 3, &in.Y, per_block, 3,
                                                &cases[4].result);
    cases[5].status =
        n4m_estimators_rosa_fit(ctx, cfg, blocks.data(), 3, &in.Y, 2, &cases[5].result);
    cases[6].status = n4m_estimators_pls_glm_fit(ctx, cfg, &in.X, &in.Y, 0, &cases[6].result);
    std::vector<double> times;
    std::vector<int32_t> events;
    for (int64_t i = 0; i < kTrain; ++i) {
        times.push_back(in.surv[static_cast<size_t>(2 * i)]);
        events.push_back(static_cast<int32_t>(in.surv[static_cast<size_t>(2 * i + 1)]));
    }
    cases[7].status = n4m_estimators_pls_cox_fit(ctx, cfg, &in.X, times.data(), kTrain,
                                                 events.data(), kTrain, &cases[7].result);
    n4m_config_destroy(cfg);
    for (Case& c : cases) {
        current_ = std::string(c.method_id) + " in-sample equivalence";
        CHECK(c.status == N4M_OK);
        const double* ref = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(c.result, "predictions", &ref, &rows, &cols) ==
              N4M_OK);
        CHECK(rows == kTrain && cols == 1);
        int32_t index = -1;
        CHECK(n4m_method_find(c.method_id, &index) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        fill_required(index, params);
        // The direct function derives the bandwidth from the neighbour count.
        if (&c == &cases[1])
            CHECK(n4m_params_set_double(params, "lambda_in_similarity", 0.0) == N4M_OK);
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, c.method_id, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
        n4m_fit_inputs_v1_t inputs = in.for_method(info);
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
        std::vector<double> pred(kTrain);
        auto P = view(pred.data(), kTrain, 1);
        CHECK(n4m_estimator_predict(ctx, est, &in.X, &P) == N4M_OK);
        for (int64_t i = 0; i < kTrain; ++i) {
            const double r = ref[i], v = pred[static_cast<size_t>(i)];
            CHECK(c.tolerance == 0.0 ? std::memcmp(&r, &v, sizeof(double)) == 0
                                     : std::fabs(r - v) <= c.tolerance * (1.0 + std::fabs(r)));
        }
        n4m_estimator_destroy(est);
        n4m_method_result_destroy(c.result);
    }
}

// The AOM regressors predict new rows from their selected model folded into
// the input space; on the training rows that reproduces the kernel's own
// (transformed-space) in-sample predictions.
void test_aom_in_sample(n4m_context_t* ctx, Inputs& in) {
    int32_t count = 0;
    CHECK(n4m_method_count(&count) == N4M_OK);
    for (int32_t index = 0; index < count; ++index) {
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
        // The calibration result keeps CV scores, not in-sample predictions.
        if (std::strncmp(info.method_id, "aom_pop.", 8) != 0 ||
            (info.roles & N4M_ROLE_REGRESSOR) == 0 ||
            std::strcmp(info.method_id, "aom_pop.calibration") == 0) {
            continue;
        }
        current_ = std::string(info.method_id) + " in-sample equivalence";
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        fill_required(index, params);
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, info.method_id, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        n4m_fit_inputs_v1_t inputs = in.for_method(info);
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
        const n4m_method_result_t* result = nullptr;
        CHECK(n4m_estimator_fit_result(est, &result) == N4M_OK);
        const double* ref = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(result, "predictions", &ref, &rows, &cols) ==
              N4M_OK);
        CHECK(rows == kTrain && cols == 1);
        std::vector<double> pred(kTrain);
        auto P = view(pred.data(), kTrain, 1);
        CHECK(n4m_estimator_predict(ctx, est, &in.X, &P) == N4M_OK);
        for (int64_t i = 0; i < kTrain; ++i) {
            CHECK(std::fabs(ref[i] - pred[static_cast<size_t>(i)]) <=
                  1e-10 * (1.0 + std::fabs(ref[i])));
        }
        n4m_estimator_destroy(est);
    }
}

// The AOM fit results describe every screened candidate (chain or operator
// descriptors plus internal scores) consistently with the reported selection.
struct AomFit {
    n4m_estimator_t* est = nullptr;
    const n4m_method_result_t* result = nullptr;
    ~AomFit() { n4m_estimator_destroy(est); }
    std::vector<double> matrix(const char* name, int64_t& rows, int64_t& cols) const {
        const double* data = nullptr;
        CHECK(n4m_method_result_get_double_matrix(result, name, &data, &rows, &cols) == N4M_OK);
        return std::vector<double>(data, data + rows * cols);
    }
    std::vector<int32_t> ints(const char* name) const {
        const int32_t* data = nullptr;
        int32_t size = 0;
        CHECK(n4m_method_result_get_int_vector(result, name, &data, &size) == N4M_OK);
        return std::vector<int32_t>(data, data + size);
    }
    std::vector<std::string> strings(const char* name) const {
        int64_t count = 0;
        CHECK(n4m_method_result_get_string_vector_size(result, name, &count) == N4M_OK);
        std::vector<std::string> names;
        for (int64_t i = 0; i < count; ++i) {
            const char* text = nullptr;
            int64_t bytes = 0;
            CHECK(n4m_method_result_get_string_vector_entry(result, name, i, &text, &bytes) ==
                  N4M_OK);
            CHECK(std::strlen(text) == static_cast<size_t>(bytes));
            names.emplace_back(text, static_cast<size_t>(bytes));
        }
        return names;
    }
    double scalar(const char* name) const {
        double value = 0.0;
        CHECK(n4m_method_result_get_scalar(result, name, &value) == N4M_OK);
        return value;
    }
    bool has(const char* name) const {
        double value = 0.0;
        const double* data = nullptr;
        int64_t r = 0, c = 0;
        return n4m_method_result_get_scalar(result, name, &value) == N4M_OK ||
               n4m_method_result_get_double_matrix(result, name, &data, &r, &c) == N4M_OK;
    }
};

template <typename Setup>
void fit_aom(n4m_context_t* ctx, Inputs& in, const char* method_id, Setup setup, AomFit& out) {
    int32_t index = -1;
    CHECK(n4m_method_find(method_id, &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    setup(params);
    CHECK(n4m_estimator_create(ctx, method_id, params, &out.est) == N4M_OK);
    n4m_params_destroy(params);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &in.X;
    inputs.Y = &in.Y;
    CHECK(n4m_estimator_fit(ctx, out.est, &inputs) == N4M_OK);
    CHECK(n4m_estimator_fit_result(out.est, &out.result) == N4M_OK);
}

// chain_offsets partitions operator_kinds; operator_param_offsets partitions
// operator_params; the identity occurs once, as a singleton chain.
void check_chain_descriptors(const AomFit& fit, int64_t n_chains) {
    const auto chains = fit.ints("chain_offsets");
    const auto kinds = fit.ints("operator_kinds");
    const auto param_offsets = fit.ints("operator_param_offsets");
    int64_t rows = 0, cols = 0;
    const auto values = fit.matrix("operator_params", rows, cols);
    CHECK(static_cast<int64_t>(chains.size()) == n_chains + 1);
    CHECK(chains.front() == 0 && chains.back() == static_cast<int32_t>(kinds.size()));
    CHECK(std::is_sorted(chains.begin(), chains.end()));
    CHECK(param_offsets.size() == kinds.size() + 1 && param_offsets.front() == 0);
    CHECK(param_offsets.back() == static_cast<int32_t>(values.size()) && cols == 1);
    const auto names = fit.strings("chain_names");
    const auto operators = fit.strings("operator_names");
    CHECK(names.size() + 1 == chains.size());
    CHECK(operators.size() == kinds.size());
    int identity = 0;
    for (size_t c = 0; c + 1 < chains.size(); ++c) {
        const bool single = chains[c + 1] - chains[c] == 1;
        identity += single && kinds[static_cast<size_t>(chains[c])] == N4M_OP_IDENTITY;
        std::string expected;
        for (auto i = chains[c]; i < chains[c + 1]; ++i) {
            if (i != chains[c]) expected += u8" \u203a ";
            expected += operators[static_cast<size_t>(i)];
            if (kinds[static_cast<size_t>(i)] == N4M_OP_IDENTITY) {
                CHECK(operators[static_cast<size_t>(i)] == "identity");
            }
        }
        CHECK(names[c] == expected);
    }
    CHECK(identity == 1);
}

void test_aom_fit_diagnostics(n4m_context_t* ctx, Inputs& in) {
    current_ = "aom calibration diagnostics";
    {
        AomFit fit;
        fit_aom(ctx, in, "aom_pop.calibration", [](n4m_params_t* p) {
            CHECK(n4m_params_set_int(p, "max_components", 4) == N4M_OK);
            CHECK(n4m_params_set_int(p, "max_depth", 2) == N4M_OK);
        }, fit);
        check_chain_descriptors(fit, 62);
        const auto branches = fit.ints("branches");
        CHECK((branches == std::vector<int32_t>{0, 1, 2}));
        CHECK(!fit.has("screen_scores"));
        int64_t rows = 0, cols = 0;
        const auto scores = fit.matrix("cv_scores", rows, cols);
        CHECK(rows == 3 * 62 && cols == 4);
        const auto best = static_cast<int64_t>(
            std::min_element(scores.begin(), scores.end()) - scores.begin());
        CHECK(branches[static_cast<size_t>(best / cols / 62)] == fit.scalar("selected_branch"));
        CHECK((best / cols) % 62 == fit.scalar("selected_chain_index"));
        CHECK(best % cols == fit.scalar("selected_parameter_index"));
        CHECK(fit.scalar("selected_n_components") == best % cols + 1);
    }
    current_ = "aom calibration fast diagnostics";
    {
        AomFit fit;
        fit_aom(ctx, in, "aom_pop.calibration", [](n4m_params_t* p) {
            CHECK(n4m_params_set_int(p, "max_components", 4) == N4M_OK);
            CHECK(n4m_params_set_bool(p, "fast", 1) == N4M_OK);
        }, fit);
        check_chain_descriptors(fit, 10);
        int64_t rows = 0, cols = 0;
        const auto cv = fit.matrix("cv_scores", rows, cols);
        CHECK(rows == 1 && cols == 4);
        const auto screen = fit.matrix("screen_scores", rows, cols);
        CHECK(rows == 3 * 10 && cols == 1);
        int64_t best = -1;
        for (int64_t i = 0; i < rows; ++i) {
            const double v = screen[static_cast<size_t>(i)];
            if (std::isfinite(v) && (best < 0 || v > screen[static_cast<size_t>(best)])) best = i;
        }
        CHECK(best >= 0);
        const auto branches = fit.ints("branches");
        CHECK(branches[static_cast<size_t>(best / 10)] == fit.scalar("selected_branch"));
        CHECK(best % 10 == fit.scalar("selected_chain_index"));
    }
    current_ = "aom calibration ridge diagnostics";
    {
        AomFit fit;
        fit_aom(ctx, in, "aom_pop.calibration", [](n4m_params_t* p) {
            CHECK(n4m_params_set_enum(p, "head", "ridge") == N4M_OK);
            CHECK(n4m_params_set_int(p, "max_depth", 1) == N4M_OK);
        }, fit);
        int64_t rows = 0, cols = 0;
        const auto alphas = fit.matrix("alphas", rows, cols);
        CHECK(rows == 1 && cols == 50);
        const auto scores = fit.matrix("cv_scores", rows, cols);
        CHECK(rows == 3 * 10 && cols == 50);
        const auto parameter = static_cast<size_t>(fit.scalar("selected_parameter_index"));
        CHECK(alphas[parameter] == fit.scalar("selected_alpha"));
        CHECK(!fit.has("selected_n_components"));
    }
    current_ = "aom pls diagnostics";
    {
        AomFit fit;
        fit_aom(ctx, in, "aom_pop.aom_pls", [](n4m_params_t*) {}, fit);
        const auto kinds = fit.ints("operator_kinds");
        CHECK((kinds == std::vector<int32_t>{0, 8, 8, 9, 9, 9, 7, 7, 15}));
        CHECK(fit.ints("operator_param_offsets").size() == kinds.size() + 1);
        CHECK((fit.strings("operator_names") ==
              std::vector<std::string>{"identity", "SG smooth w11 p2", "SG smooth w21 p3",
                                       "SG d1 w11 p2", "SG d1 w21 p3", "SG d2 w11 p2",
                                       "detrend d1", "detrend d2", "diff d1"}));
        int64_t rows = 0, cols = 0;
        const auto scores = fit.matrix("operator_scores", rows, cols);
        CHECK(rows == static_cast<int64_t>(kinds.size()) && cols == 1);
        const auto op = static_cast<size_t>(fit.scalar("selected_operator_index"));
        CHECK(scores[op] == fit.scalar("best_score"));
        CHECK(*std::min_element(scores.begin(), scores.end()) == scores[op]);
        const auto curves = fit.matrix("rmse_curves", rows, cols);
        // The default of 15 components, cut to the columns.
        CHECK(rows == static_cast<int64_t>(kinds.size()) && cols == kCols);
    }
    current_ = "pop pls diagnostics";
    {
        AomFit fit;
        fit_aom(ctx, in, "aom_pop.pop_pls", [](n4m_params_t*) {}, fit);
        const auto kinds = fit.ints("operator_kinds");
        int64_t rows = 0, cols = 0;
        fit.matrix("component_scores", rows, cols);
        CHECK(rows == kCols && cols == static_cast<int64_t>(kinds.size()));
        fit.matrix("prefix_scores", rows, cols);
        CHECK(rows == kCols && cols == 1);
    }
    current_ = "aom defaults on six rows";
    n4m_matrix_view_t X = in.X, Y = in.Y;
    X.rows = Y.rows = 6;
    n4m_fit_inputs_v1_t few{};
    few.struct_size = sizeof(few);
    few.X = &X;
    few.Y = &Y;
    const auto status = [&](const char* id, std::vector<int64_t> components) {
        int32_t index = -1;
        n4m_params_t* params = nullptr;
        CHECK(n4m_method_find(id, &index) == N4M_OK);
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        if (!components.empty()) {
            CHECK(n4m_params_set_int_array(params, "pls_components", components.data(),
                                           static_cast<int64_t>(components.size())) == N4M_OK);
        }
        AomFit fit;
        CHECK(n4m_estimator_create(ctx, id, params, &fit.est) == N4M_OK);
        n4m_params_destroy(params);
        return n4m_estimator_fit(ctx, fit.est, &few);
    };
    for (const char* id : {"aom_pop.aom_pls", "aom_pop.pop_pls"}) CHECK(status(id, {}) == N4M_OK);
    for (const char* id : {"aom_pop.aom_pls_superblock", "aom_pop.aom_ridge_pls_superblock",
                           "aom_pop.aom_chain_ridge_pls"}) {
        CHECK(status(id, {}) == N4M_OK);
        // Only the default list is an upper limit.
        CHECK(status(id, {1, 5}) == N4M_ERR_INVALID_ARGUMENT);
    }
}

// The AOM-Ridge classifier: the numbering of the classes changes nothing, and
// the head needs held-out rows of a class that the ridge has seen.
void test_aom_ridge_classifier(n4m_context_t* ctx, Inputs& in) {
    const auto n = static_cast<size_t>(kTrain);
    std::vector<int64_t> labels, other;
    for (int64_t label : in.labels) labels.push_back(label == 20 && labels.size() % 3 ? 30 : label);
    // 10, 20, 30 become 7, 5, 6: the first class is now the last one.
    for (int64_t v : labels) other.push_back(v == 10 ? 7 : v == 20 ? 5 : 6);
    const auto fit = [&](const std::vector<int64_t>& y, AomFit& out) {
        CHECK(n4m_estimator_create(ctx, "aom_pop.aom_ridge_classifier", nullptr, &out.est) ==
              N4M_OK);
        n4m_fit_inputs_v1_t inputs{};
        inputs.struct_size = sizeof(inputs);
        inputs.X = &in.X;
        inputs.labels = y.data();
        inputs.n_labels = kTrain;
        const n4m_status_t st = n4m_estimator_fit(ctx, out.est, &inputs);
        if (st == N4M_OK) CHECK(n4m_estimator_fit_result(out.est, &out.result) == N4M_OK);
        return st;
    };
    const auto proba = [&](const AomFit& f) {
        std::vector<double> values(n * 3);
        auto P = view(values.data(), kTrain, 3);
        CHECK(n4m_estimator_predict_proba(ctx, f.est, &in.X, &P) == N4M_OK);
        return values;
    };
    current_ = "aom ridge classifier";
    AomFit f, renumbered, one, lonely;
    CHECK(fit(labels, f) == N4M_OK);
    CHECK(fit(other, renumbered) == N4M_OK);
    CHECK(f.strings("operator_names").size() == 9);
    CHECK(f.scalar("selected_alpha") == renumbered.scalar("selected_alpha"));
    const auto p = proba(f), q = proba(renumbered);
    for (size_t i = 0; i < n; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            CHECK(std::fabs(p[i * 3 + c] - q[i * 3 + (c + 2) % 3]) < 1e-9);
        }
    }
    CHECK(fit(std::vector<int64_t>(n, 4), one) == N4M_ERR_INVALID_ARGUMENT);
    labels[0] = 99;
    CHECK(fit(labels, lonely) == N4M_ERR_INVALID_ARGUMENT);
}

// AOM-PLS-DA against properties of the balanced head that need no reference:
// at the optimum the weighted probabilities of every class sum to n / K, and
// the penalty treats the classes alike, so their numbering changes nothing.
void test_aom_pls_da(n4m_context_t* ctx, Inputs& in) {
    const auto n = static_cast<size_t>(kTrain);
    std::vector<int64_t> labels;
    for (int64_t label : in.labels) labels.push_back(label == 20 && labels.size() % 3 ? 30 : label);
    const auto fit = [&](const std::vector<int64_t>& y, int64_t selection, int64_t fixed,
                         const int64_t* folds, AomFit& out) {
        int32_t index = -1;
        CHECK(n4m_method_find("aom_pop.aom_pls_da", &index) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_enum(params, "selection", selection ? "per_component" : "global") ==
              N4M_OK);
        CHECK(n4m_params_set_int(params, "n_components", fixed) == N4M_OK);
        CHECK(n4m_params_set_int(params, "max_components", 4) == N4M_OK);
        CHECK(n4m_estimator_create(ctx, "aom_pop.aom_pls_da", params, &out.est) == N4M_OK);
        n4m_params_destroy(params);
        n4m_fit_inputs_v1_t inputs{};
        inputs.struct_size = sizeof(inputs);
        inputs.X = &in.X;
        inputs.labels = y.data();
        inputs.n_labels = kTrain;
        inputs.fold_ids = folds;
        inputs.n_fold_ids = folds ? kTrain : 0;
        const n4m_status_t st = n4m_estimator_fit(ctx, out.est, &inputs);
        if (st == N4M_OK) CHECK(n4m_estimator_fit_result(out.est, &out.result) == N4M_OK);
        return st;
    };
    const auto proba = [&](const AomFit& f) {
        std::vector<double> values(n * 3);
        auto P = view(values.data(), kTrain, 3);
        CHECK(n4m_estimator_predict_proba(ctx, f.est, &in.X, &P) == N4M_OK);
        return values;
    };
    for (int64_t selection : {0, 1}) {
        for (int64_t fixed : {0, 3}) {
            current_ = "aom pls da " + std::to_string(selection) + " " + std::to_string(fixed);
            AomFit f, renumbered;
            CHECK(fit(labels, selection, fixed, nullptr, f) == N4M_OK);
            const auto k = f.scalar("selected_n_components");
            CHECK(fixed ? k == 3.0 : k >= 1.0 && k <= 4.0);
            CHECK(f.strings("operator_names").size() == 9);
            const auto p = proba(f);
            const int64_t names[3] = {10, 20, 30};
            for (size_t c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const auto size = std::count(labels.begin(), labels.end(), labels[i]);
                    sum += static_cast<double>(n) / (3.0 * static_cast<double>(size)) * p[i * 3 + c];
                }
                CHECK(std::fabs(sum - static_cast<double>(n) / 3.0) < 1e-8);
            }
            // 10, 20, 30 become 7, 5, 6: the first class is now the last one.
            std::vector<int64_t> other;
            for (int64_t v : labels) other.push_back(v == names[0] ? 7 : v == names[1] ? 5 : 6);
            CHECK(fit(other, selection, fixed, nullptr, renumbered) == N4M_OK);
            const auto q = proba(renumbered);
            for (size_t i = 0; i < n; ++i) {
                for (size_t c = 0; c < 3; ++c) {
                    CHECK(std::fabs(p[i * 3 + c] - q[i * 3 + (c + 2) % 3]) < 1e-9);
                }
            }
        }
    }
    current_ = "aom pls da refusals";
    AomFit one, large, empty;
    CHECK(fit(std::vector<int64_t>(n, 4), 0, 0, nullptr, one) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(fit(labels, 0, kCols + 1, nullptr, large) == N4M_ERR_INVALID_ARGUMENT);
    const std::vector<int64_t> same_fold(n, 0);
    CHECK(fit(labels, 0, 0, same_fold.data(), empty) == N4M_ERR_INVALID_ARGUMENT);
}

// Koopman PLS on a system whose matrix is known: two series that start at
// opposite states, so the rows have mean zero, stored in interleaved order.
void test_koopman_pls(n4m_context_t* ctx) {
    current_ = "koopman pls";
    constexpr int64_t kSteps = 24, kRows = 2 * kSteps, kChannels = 5;
    const double turn = 0.3, decay = 0.95;
    std::vector<double> X, y, time;
    std::vector<int64_t> series;
    for (int64_t t = 0; t < kSteps; ++t) {
        for (int64_t s : {0, 1}) {
            const double size = (s ? -1.0 : 1.0) * std::pow(decay, static_cast<double>(t));
            const double a = size * std::cos(turn * static_cast<double>(t));
            const double b = size * std::sin(turn * static_cast<double>(t));
            for (int64_t j = 0; j < kChannels; ++j) {
                X.push_back(1.0 + a * static_cast<double>(j + 1) + b * static_cast<double>(j * j));
            }
            y.push_back(4.0 + 2.0 * a - b);
            time.push_back(static_cast<double>(t));
            series.push_back(s);
        }
    }
    const auto x_view = view(X.data(), kRows, kChannels), y_view = view(y.data(), kRows, 1);
    const auto fit = [&](int64_t horizon, const std::vector<double>* when, AomFit& out) {
        int32_t index = -1;
        CHECK(n4m_method_find("models.specialized.koopman_pls", &index) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_int(params, "horizon", horizon) == N4M_OK);
        CHECK(n4m_estimator_create(ctx, "models.specialized.koopman_pls", params, &out.est) ==
              N4M_OK);
        n4m_params_destroy(params);
        n4m_fit_inputs_v1_t inputs{};
        inputs.struct_size = sizeof(inputs);
        inputs.X = &x_view;
        inputs.Y = &y_view;
        inputs.groups = series.data();
        inputs.n_groups = kRows;
        inputs.external_parameter = when ? when->data() : nullptr;
        inputs.n_external_parameter = when ? kRows : 0;
        const n4m_status_t st = n4m_estimator_fit(ctx, out.est, &inputs);
        if (st == N4M_OK) CHECK(n4m_estimator_fit_result(out.est, &out.result) == N4M_OK);
        return st;
    };
    for (const auto* when : {static_cast<const std::vector<double>*>(nullptr),
                             static_cast<const std::vector<double>*>(&time)}) {
        for (int64_t horizon : {0, 1, 3}) {
            AomFit f;
            CHECK(fit(horizon, when, f) == N4M_OK);
            int64_t rows = 0, cols = 0;
            const auto F = f.matrix("dynamics", rows, cols);
            CHECK(rows == 2 && cols == 2);
            CHECK(std::fabs(F[0] + F[3] - 2.0 * decay * std::cos(turn)) < 1e-10);
            CHECK(std::fabs(F[0] * F[3] - F[1] * F[2] - decay * decay) < 1e-10);
            std::vector<double> predicted(static_cast<size_t>(kRows));
            auto out = view(predicted.data(), kRows, 1);
            CHECK(n4m_estimator_predict(ctx, f.est, &x_view, &out) == N4M_OK);
            for (size_t i = 0; i + 2 * static_cast<size_t>(horizon) < y.size(); ++i) {
                CHECK(std::fabs(predicted[i] - y[i + 2 * static_cast<size_t>(horizon)]) < 1e-10);
            }
        }
    }
    AomFit same, apart;
    const std::vector<double> equal(time.size(), 1.0);
    CHECK(fit(0, &equal, same) == N4M_ERR_INVALID_ARGUMENT);
    std::vector<double> sparse;
    for (double t : time) sparse.push_back(3.0 * t);
    CHECK(fit(1, &sparse, apart) == N4M_ERR_INVALID_ARGUMENT);
}

// Every context-taking entry point refuses a NULL context before reaching a
// method (some adapters and kernels dereference it), for every method.
void test_null_context_refused(n4m_context_t* ctx, Inputs& in) {
    int32_t count = 0;
    CHECK(n4m_method_count(&count) == N4M_OK);
    std::vector<double> buffer(static_cast<size_t>(kTrain * kCols));
    auto out = view(buffer.data(), kTrain, 1);
    for (int32_t index = 0; index < count; ++index) {
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
        current_ = std::string(info.method_id) + " NULL context";
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        n4m_fit_inputs_v1_t inputs = in.for_method(info);
        if (info.kind != N4M_METHOD_ESTIMATOR) {
            auto* result = reinterpret_cast<n4m_method_result_t*>(std::uintptr_t{0x1234});
            CHECK(n4m_procedure_run(nullptr, index, params, &inputs, &result) == N4M_ERR_NULL_POINTER);
            CHECK(result == nullptr);
            n4m_params_destroy(params);
            continue;
        }
        fill_required(index, params);
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, info.method_id, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        CHECK(n4m_estimator_fit(nullptr, est, &inputs) == N4M_ERR_NULL_POINTER);
        int32_t fitted = -1;
        CHECK(n4m_estimator_is_fitted(est, &fitted) == N4M_OK && fitted == 0);
        CHECK(n4m_estimator_predict(nullptr, est, &in.X, &out) == N4M_ERR_NULL_POINTER);
        CHECK(n4m_estimator_transform(nullptr, est, &in.X, &out) == N4M_ERR_NULL_POINTER);
        size_t size = 99;
        CHECK(n4m_estimator_export_size(nullptr, est, 0, &size) == N4M_ERR_NULL_POINTER);
        CHECK(size == 0);
        auto* imported = reinterpret_cast<n4m_estimator_t*>(std::uintptr_t{0x1234});
        const unsigned char byte = 0;
        CHECK(n4m_estimator_import_from_buffer(nullptr, &byte, 1, &imported) == N4M_ERR_NULL_POINTER);
        CHECK(imported == nullptr);
        n4m_estimator_destroy(est);
    }
    current_ = "fitted estimator NULL context output counts";
    n4m_estimator_t* fitted_pls = nullptr;
    CHECK(n4m_estimator_create(ctx, "models.pls.pls_regression", nullptr, &fitted_pls) == N4M_OK);
    n4m_fit_inputs_v1_t fitted_inputs{};
    fitted_inputs.struct_size = sizeof(fitted_inputs);
    fitted_inputs.X = &in.X;
    fitted_inputs.Y = &in.Y;
    CHECK(n4m_estimator_fit(ctx, fitted_pls, &fitted_inputs) == N4M_OK);
    int64_t components = 99;
    CHECK(n4m_estimator_latent_structure_v1(nullptr, fitted_pls, &components, nullptr, nullptr,
                                           nullptr, 0, nullptr, 0, nullptr, nullptr, 0) ==
          N4M_ERR_NULL_POINTER);
    CHECK(components == 0);
    size_t written = 99;
    CHECK(n4m_estimator_export_to_buffer(nullptr, fitted_pls, 0, nullptr, 0, &written) ==
          N4M_ERR_NULL_POINTER);
    CHECK(written == 0);
    unsigned char export_buffer = 0;
    written = 99;
    CHECK(n4m_estimator_export_to_buffer(nullptr, fitted_pls, 0, &export_buffer, 1, &written) ==
          N4M_ERR_NULL_POINTER);
    CHECK(written == 0);
    n4m_estimator_destroy(fitted_pls);

    current_ = "role pipeline NULL context";
    size_t size = 0;
    const char* ids[] = {"models.pls.pls_regression"};
    auto* pipeline = reinterpret_cast<n4m_role_pipeline_t*>(std::uintptr_t{0x1234});
    CHECK(n4m_role_pipeline_create(nullptr, 1, ids, nullptr, &pipeline) == N4M_ERR_NULL_POINTER);
    CHECK(pipeline == nullptr);
    CHECK(n4m_role_pipeline_create(ctx, 1, ids, nullptr, &pipeline) == N4M_OK);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &in.X;
    inputs.Y = &in.Y;
    CHECK(n4m_role_pipeline_fit(nullptr, pipeline, &inputs) == N4M_ERR_NULL_POINTER);
    CHECK(n4m_role_pipeline_fit(ctx, pipeline, &inputs) == N4M_OK);
    CHECK(n4m_role_pipeline_predict(nullptr, pipeline, &in.X, &out) == N4M_ERR_NULL_POINTER);
    size = 99;
    CHECK(n4m_role_pipeline_export_state_size(nullptr, pipeline, 0, 0, &size) == N4M_ERR_NULL_POINTER);
    CHECK(size == 0);
    n4m_role_pipeline_destroy(pipeline);
}

// A failed refit keeps the previous fitted state; per-row inputs must match
// the rows of X exactly (never broadcast).
void test_refit_and_input_lengths(n4m_context_t* ctx, Inputs& in) {
    current_ = "refit";
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, "models.pls.pls_regression", nullptr, &est) == N4M_OK);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &in.X;
    inputs.Y = &in.Y;
    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    auto X_test = view(in.data.x_test.data(), kTest, kCols);
    std::vector<double> before(kTest), after(kTest);
    auto B = view(before.data(), kTest, 1);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &B) == N4M_OK);
    // Fewer target rows than X rows, and a transposed target.
    n4m_fit_inputs_v1_t bad = inputs;
    auto short_y = view(in.data.y_train.data(), kTrain - 1, 1);
    bad.Y = &short_y;
    CHECK(n4m_estimator_fit(ctx, est, &bad) == N4M_ERR_SHAPE_MISMATCH);
    CHECK(std::strstr(n4m_context_last_error(ctx), "'y'") != nullptr);
    auto wide_y = view(in.data.y_train.data(), 1, kTrain);
    bad.Y = &wide_y;
    CHECK(n4m_estimator_fit(ctx, est, &bad) == N4M_ERR_SHAPE_MISMATCH);
    int32_t fitted = 0;
    CHECK(n4m_estimator_is_fitted(est, &fitted) == N4M_OK && fitted == 1);
    auto A = view(after.data(), kTest, 1);
    CHECK(n4m_estimator_predict(ctx, est, &X_test, &A) == N4M_OK);
    CHECK(before == after);
    // Output views must match the operation's shape exactly: a narrower or
    // wider view, or another dtype, is refused before anything is written.
    {
        std::vector<double> buf(static_cast<size_t>(kTest * 3), -7.0);
        auto wide = view(buf.data(), kTest, 2);
        CHECK(n4m_estimator_predict(ctx, est, &X_test, &wide) == N4M_ERR_SHAPE_MISMATCH);
        auto narrow = view(buf.data(), kTest, 1);
        CHECK(n4m_estimator_transform(ctx, est, &X_test, &narrow) == N4M_ERR_SHAPE_MISMATCH);
        CHECK(std::strstr(n4m_context_last_error(ctx), "output view") != nullptr);
        auto three = view(buf.data(), kTest, 3);
        CHECK(n4m_estimator_transform(ctx, est, &X_test, &three) == N4M_ERR_SHAPE_MISMATCH);
        std::vector<float> f32(static_cast<size_t>(kTest));
        n4m_matrix_view_t single{};
        CHECK(n4m_matrix_view_init_rowmajor(&single, f32.data(), kTest, 1, N4M_DTYPE_F32) == N4M_OK);
        CHECK(n4m_estimator_predict(ctx, est, &X_test, &single) == N4M_ERR_SHAPE_MISMATCH);
        for (double v : buf) CHECK(v == -7.0);
    }
    // A refit that fails inside the kernel (more components than rows allow).
    n4m_params_t* params = nullptr;
    int32_t index = -1;
    CHECK(n4m_method_find("models.pls.pls_regression", &index) == N4M_OK);
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "n_components", 3) == N4M_OK);
    n4m_estimator_t* three = nullptr;
    CHECK(n4m_estimator_create(ctx, "models.pls.pls_regression", params, &three) == N4M_OK);
    n4m_params_destroy(params);
    CHECK(n4m_estimator_fit(ctx, three, &inputs) == N4M_OK);
    auto two_rows = view(in.data.x_train.data(), 2, kCols);
    auto two_y = view(in.data.y_train.data(), 2, 1);
    n4m_fit_inputs_v1_t tiny = inputs;
    tiny.X = &two_rows;
    tiny.Y = &two_y;
    CHECK(n4m_estimator_fit(ctx, three, &tiny) != N4M_OK);
    CHECK(n4m_estimator_is_fitted(three, &fitted) == N4M_OK && fitted == 1);
    int64_t n_in = 0;
    CHECK(n4m_estimator_n_features_in(three, &n_in) == N4M_OK && n_in == kCols);
    n4m_estimator_destroy(three);
    n4m_estimator_destroy(est);

    // Classifier: labels, weights and groups have one entry per row.
    current_ = "classifier refit";
    CHECK(n4m_estimator_create(ctx, "models.classification.pls_lda", nullptr, &est) == N4M_OK);
    n4m_fit_inputs_v1_t cls{};
    cls.struct_size = sizeof(cls);
    cls.X = &in.X;
    cls.labels = in.labels.data();
    cls.n_labels = kTrain;
    CHECK(n4m_estimator_fit(ctx, est, &cls) == N4M_OK);
    n4m_fit_inputs_v1_t one_class = cls;
    std::vector<int64_t> same(kTrain, 7);
    one_class.labels = same.data();
    CHECK(n4m_estimator_fit(ctx, est, &one_class) == N4M_ERR_INVALID_ARGUMENT);
    n4m_fit_inputs_v1_t short_labels = cls;
    short_labels.n_labels = kTrain - 1;
    CHECK(n4m_estimator_fit(ctx, est, &short_labels) == N4M_ERR_SHAPE_MISMATCH);
    std::vector<int64_t> classes(3);
    int64_t count = 0;
    CHECK(n4m_estimator_classes(est, classes.data(), 3, &count) == N4M_OK && count == 3);
    std::vector<double> scores(static_cast<size_t>(kTest * 2));
    auto two = view(scores.data(), kTest, 2);
    CHECK(n4m_estimator_decision_function(ctx, est, &X_test, &two) == N4M_ERR_SHAPE_MISMATCH);
    CHECK((classes == std::vector<int64_t>{10, 20, 30}));
    n4m_estimator_destroy(est);

    // Sample filters read an aligned target only.
    current_ = "filter y";
    CHECK(n4m_estimator_create(ctx, "filters.y_outlier", nullptr, &est) == N4M_OK);
    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    std::vector<uint8_t> mask(kTrain);
    CHECK(n4m_estimator_apply_mask(ctx, est, &in.X, &short_y, mask.data(), kTrain) ==
          N4M_ERR_SHAPE_MISMATCH);
    n4m_estimator_destroy(est);
}

// Every input matrix (X, y, target domain, new rows) is validated before an
// adapter reads it: a float32 view of exactly its declared size is refused,
// never read as doubles past its extent, and so is an invalid layout.
void test_input_views(n4m_context_t* ctx, Inputs& in) {
    current_ = "input views";
    std::vector<float> x32(in.data.x_train.begin(), in.data.x_train.end());
    std::vector<float> y32(in.data.y_train.begin(), in.data.y_train.end());
    n4m_matrix_view_t X32{}, Y32{};
    CHECK(n4m_matrix_view_init_rowmajor(&X32, x32.data(), kTrain, kCols, N4M_DTYPE_F32) == N4M_OK);
    CHECK(n4m_matrix_view_init_rowmajor(&Y32, y32.data(), kTrain, 1, N4M_DTYPE_F32) == N4M_OK);
    auto expect = [&](n4m_status_t st, n4m_status_t status, const char* fragment) {
        CHECK(st == status);
        CHECK(std::strstr(n4m_context_last_error(ctx), fragment) != nullptr);
    };
    auto fit = [&](const char* id, const n4m_fit_inputs_v1_t& inputs) {
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, id, nullptr, &est) == N4M_OK);
        const n4m_status_t st = n4m_estimator_fit(ctx, est, &inputs);
        int32_t fitted = 1;
        CHECK(n4m_estimator_is_fitted(est, &fitted) == N4M_OK);
        n4m_estimator_destroy(est);
        CHECK(st == N4M_OK || fitted == 0);
        return st;
    };
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &X32;
    expect(fit("preprocessing.scaling.simple_scale", inputs), N4M_ERR_DTYPE_MISMATCH,
           "matrix 'X' must hold float64 values");
    inputs.X = &in.X;
    inputs.Y = &Y32;
    expect(fit("models.pls.pls_regression", inputs), N4M_ERR_DTYPE_MISMATCH,
           "matrix 'y' must hold float64 values");
    inputs.Y = nullptr;
    inputs.X_target = &X32;
    expect(fit("preprocessing.transfer.direct_standardization", inputs), N4M_ERR_DTYPE_MISMATCH,
           "matrix 'target_domain' must hold float64 values");
    inputs.X_target = nullptr;
    n4m_matrix_view_t strided = in.X;
    strided.row_stride = 0;
    inputs.X = &strided;
    expect(fit("preprocessing.scaling.simple_scale", inputs), N4M_ERR_STRIDE_INVALID,
           "matrix 'X' is not a valid view");
    // Procedures share the adapters and the same validation.
    int32_t index = -1;
    CHECK(n4m_method_find("augmentation.drift.linear_drift", &index) == N4M_OK);
    inputs.X = &X32;
    n4m_method_result_t* result = nullptr;
    expect(n4m_procedure_run(ctx, index, nullptr, &inputs, &result), N4M_ERR_DTYPE_MISMATCH,
           "matrix 'X' must hold float64 values");
    CHECK(result == nullptr);

    // New rows at predict / transform / mask time.
    n4m_estimator_t* est = nullptr;
    inputs.X = &in.X;
    inputs.Y = &in.Y;
    CHECK(n4m_estimator_create(ctx, "models.pls.pls_regression", nullptr, &est) == N4M_OK);
    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    std::vector<double> out(static_cast<size_t>(kTrain), -7.0);
    auto O = view(out.data(), kTrain, 1);
    expect(n4m_estimator_predict(ctx, est, &X32, &O), N4M_ERR_DTYPE_MISMATCH,
           "matrix 'X' must hold float64 values");
    for (double v : out) CHECK(v == -7.0);
    n4m_estimator_destroy(est);
    CHECK(n4m_estimator_create(ctx, "filters.y_outlier", nullptr, &est) == N4M_OK);
    CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
    std::vector<uint8_t> mask(kTrain);
    expect(n4m_estimator_apply_mask(ctx, est, &in.X, &Y32, mask.data(), kTrain),
           N4M_ERR_DTYPE_MISMATCH, "matrix 'y' must hold float64 values");
    n4m_estimator_destroy(est);
}

// One row alone holds the second target value: the inner fold that leaves it
// out has a constant target and every error is NaN. No selector may index with
// "no best candidate", loop, or return a selection.
void test_selectors_refuse_constant_inner_fold(n4m_context_t* ctx, const Inputs& in) {
    std::vector<double> rare(static_cast<size_t>(kTrain), 0.0);
    rare.back() = 1.0;
    auto Y = view(rare.data(), kTrain, 1);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &in.X;
    inputs.Y = &Y;
    auto check_refusal = [&](n4m_status_t st) {
        CHECK(st == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::string(n4m_context_last_error(ctx)).find("constant within an inner training") !=
              std::string::npos);
    };
    for (const char* id :
         {"selection.bve", "selection.cars", "selection.ga", "selection.ipw", "selection.irf",
          "selection.iriv", "selection.random_frog", "selection.rep", "selection.shaving",
          "selection.sipls", "selection.st", "selection.stability", "selection.t2",
          "selection.vissa"}) {
        current_ = std::string(id) + " constant inner fold";
        int32_t index = -1;
        CHECK(n4m_method_find(id, &index) == N4M_OK);
        n4m_params_t* raw = nullptr;
        CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
        std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw,
                                                                            n4m_params_destroy);
        fill_required(index, raw);
        // With autoscaling GA has its own refusal; centering used to loop.
        if (std::strcmp(id, "selection.ga") == 0) {
            CHECK(n4m_params_set_enum(raw, "autoscaling", "center") == N4M_OK);
        }
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, id, raw, &est) == N4M_OK);
        const n4m_status_t st = n4m_estimator_fit(ctx, est, &inputs);
        int32_t fitted = 1;
        CHECK(n4m_estimator_is_fitted(est, &fitted) == N4M_OK);
        n4m_estimator_destroy(est);
        CHECK(fitted == 0);
        check_refusal(st);
    }
    current_ = "n4m_feature_selection_cars_select_v2 constant inner fold";
    n4m_method_result_t* result = nullptr;
    check_refusal(n4m_feature_selection_cars_select_v2(ctx, &in.X, &Y, 2, 5, 0, 10, 0, 0, 0,
                                                       &result));
    CHECK(result == nullptr);
}

// Exercise the kernel readers past the outer checksum and length checks.
void test_x_outlier_payload(n4m_context_t* ctx, Inputs& in) {
    constexpr const char* id = "filters.x_outlier";
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    for (const char* method : {"mahalanobis",
                               "robust_mahalanobis",
                               "pca_residual",
                               "pca_leverage",
                               "isolation_forest",
                               "lof"}) {
        current_ = std::string("XOF1 ") + method;
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_enum(params, "method", method) == N4M_OK);
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, id, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        auto inputs = in.for_method(info);
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
        auto bytes = export_bytes(ctx, est);
        n4m_estimator_destroy(est);
        const size_t caps = param_slots(bytes).back().end;
        const size_t block_size = caps + 3 * 8 + 4 + 4;
        const size_t start = block_size + 8 + 8;  // SFL1 length and width
        CHECK(get_le(bytes, start, 8) == 0x31464f58);
        auto refuse = [&](std::vector<unsigned char> damaged) {
            reseal(damaged);
            n4m_estimator_t* back = nullptr;
            CHECK(n4m_estimator_import_from_buffer(ctx, damaged.data(), damaged.size(), &back)
                  == N4M_ERR_CORRUPT_BUFFER);
            CHECK(back == nullptr);
        };
        auto change = [&](size_t offset, uint64_t value) {
            auto damaged = bytes;
            put_le(damaged, offset, value);
            refuse(std::move(damaged));
        };
        change(caps, get_le(bytes, caps, 8) ^ N4M_CAP_RETAINS_TRAINING_ROWS);
        change(start + 8, 77);
        change(start + 16, kCols + 1);
        change(start + 40, 0x7ff8000000000000ULL);  // NaN cutoff
        change(start + 88, UINT64_MAX);             // array length, cutoff mode, tree size or k
        if (std::strcmp(method, "isolation_forest") == 0)
            change(start + 96, kCols);
        put_le(bytes, block_size, get_le(bytes, block_size, 8) - 1);
        bytes.pop_back();
        refuse(std::move(bytes));
    }
}

// Parameters a kernel may legitimately reduce bound the effective value the
// state holds: import refuses a request below it (and a changed reference or
// absolute threshold), with the parameter named.
void test_bounded_parameters(n4m_context_t* ctx, Inputs& in) {
    struct Case {
        const char* method_id;
        const char* param;
        double fitted;   // value set before the fit (NaN: default)
        double mutated;  // value written into the payload
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Case cases[] = {
        {"models.classification.pls_qda", "n_components", nan, 1},
        {"preprocessing.feature_selection.flexible_pca", "n_components", nan, 2.0},
        {"preprocessing.wavelets.wavelet_svd", "n_components", nan, 2.0},
        {"preprocessing.orthogonalization.osc", "n_components", 2, 1},
        {"preprocessing.orthogonalization.osc", "scale", nan, 0},
        {"filters.high_leverage", "absolute_threshold", 0.5, 0.25},
        {"filters.high_leverage", "center", nan, 0},
        {"filters.x_outlier", "threshold", 0.5, 0.25},
        {"selection.vip_spa", "m_min", 1, 1000},
        {"selection.random_frog", "top_k", 4, 3},
        {"selection.interval_select", "interval_width", 4, 5},
        {"preprocessing.alignment.xcorr_align", "reference", 1.0, 2.0},
        {"models.transfer.pds", "window_half_width", 5, 1},
    };
    for (const Case& c : cases) {
        current_ = std::string("bounded ") + c.method_id + "." + c.param;
        int32_t index = -1;
        CHECK(n4m_method_find(c.method_id, &index) == N4M_OK);
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        fill_required(index, params);
        int32_t slot = -1;
        n4m_param_info_v1_t pi{};
        for (int32_t p = 0; p < info.n_params; ++p) {
            pi = n4m_param_info_v1_t{};
            pi.struct_size = sizeof(pi);
            CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
            if (std::strcmp(pi.name, c.param) == 0) {
                slot = p;
                break;
            }
        }
        CHECK(slot >= 0);
        const std::vector<double> reference(kCols, c.fitted);
        if (!std::isnan(c.fitted)) {
            if (pi.type == N4M_METHOD_PARAM_DOUBLE) {
                CHECK(n4m_params_set_double(params, c.param, c.fitted) == N4M_OK);
            } else if (pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
                CHECK(n4m_params_set_double_array(params, c.param, reference.data(), kCols) ==
                      N4M_OK);
            } else {
                CHECK(n4m_params_set_int(params, c.param, static_cast<int64_t>(c.fitted)) == N4M_OK);
            }
        }
        n4m_estimator_t* est = nullptr;
        CHECK(n4m_estimator_create(ctx, c.method_id, params, &est) == N4M_OK);
        n4m_params_destroy(params);
        n4m_fit_inputs_v1_t inputs = in.for_method(info);
        CHECK(n4m_estimator_fit(ctx, est, &inputs) == N4M_OK);
        std::vector<unsigned char> bytes = export_bytes(ctx, est);
        n4m_estimator_destroy(est);
        const ParamSlot at = param_slots(bytes)[static_cast<size_t>(slot)];
        if (pi.type == N4M_METHOD_PARAM_DOUBLE || pi.type == N4M_METHOD_PARAM_DOUBLE_ARRAY) {
            uint64_t bits = 0;
            std::memcpy(&bits, &c.mutated, 8);
            put_le(bytes, at.offset, bits);
        } else {
            put_le(bytes, at.offset, static_cast<uint64_t>(static_cast<int64_t>(c.mutated)));
        }
        reseal(bytes);
        n4m_estimator_t* back = nullptr;
        CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) ==
              N4M_ERR_CORRUPT_BUFFER);
        CHECK(back == nullptr);
    }
}

// Copy every resolved parameter of `from` as an explicit value, as a binding
// does when it re-sends get_params or an imported state's parameters.
n4m_params_t* explicit_copy(n4m_context_t* ctx, int32_t index, const n4m_params_t* from) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    n4m_params_t* to = nullptr;
    CHECK(n4m_params_create(ctx, index, &to) == N4M_OK);
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t param{};
        param.struct_size = sizeof(param);
        CHECK(n4m_method_param_info_v1(index, p, &param) == N4M_OK);
        int64_t count = 0;
        const bool floating = param.type == N4M_METHOD_PARAM_DOUBLE ||
                              param.type == N4M_METHOD_PARAM_DOUBLE_ARRAY;
        const bool array = param.type == N4M_METHOD_PARAM_INT_ARRAY ||
                           param.type == N4M_METHOD_PARAM_DOUBLE_ARRAY;
        if (floating) {
            if (n4m_params_get_double(from, param.name, nullptr, 0, &count) != N4M_OK) continue;
            std::vector<double> values(static_cast<size_t>(count));
            CHECK(n4m_params_get_double(from, param.name, values.data(), count, &count) == N4M_OK);
            if (!array && count != 1) continue;  // optional scalar left unset
            CHECK((array ? n4m_params_set_double_array(to, param.name, values.data(), count)
                         : n4m_params_set_double(to, param.name, values[0])) == N4M_OK);
        } else {
            if (n4m_params_get_int(from, param.name, nullptr, 0, &count) != N4M_OK) continue;
            std::vector<int64_t> values(static_cast<size_t>(count));
            CHECK(n4m_params_get_int(from, param.name, values.data(), count, &count) == N4M_OK);
            if (!array && count != 1) continue;
            n4m_status_t st = N4M_OK;
            if (array) {
                st = n4m_params_set_int_array(to, param.name, values.data(), count);
            } else if (param.type == N4M_METHOD_PARAM_ENUM) {
                st = n4m_params_set_enum(to, param.name, param.choices[values[0]]);
            } else if (param.type == N4M_METHOD_PARAM_BOOL) {
                st = n4m_params_set_bool(to, param.name, static_cast<int32_t>(values[0]));
            } else {
                st = n4m_params_set_int(to, param.name, values[0]);
            }
            CHECK(st == N4M_OK);
        }
    }
    return to;
}

// Resolved parameters round-trip through validation for every enum choice of
// every method, including parameters inactive under that choice (they are
// re-sent at their default). A non-default inactive value stays refused.
void test_resolved_params_round_trip(n4m_context_t* ctx, const Inputs& inputs) {
    int32_t n_methods = 0;
    CHECK(n4m_method_count(&n_methods) == N4M_OK);
    for (int32_t index = 0; index < n_methods; ++index) {
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
        current_ = info.method_id;
        for (int32_t p = 0; p < info.n_params; ++p) {
            n4m_param_info_v1_t param{};
            param.struct_size = sizeof(param);
            CHECK(n4m_method_param_info_v1(index, p, &param) == N4M_OK);
            if (param.type != N4M_METHOD_PARAM_ENUM) continue;
            for (int32_t c = 0; c < param.n_choices; ++c) {
                current_ = std::string(info.method_id) + " " + param.name + "=" + param.choices[c];
                n4m_params_t* raw = nullptr;
                CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
                std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> chosen(
                    raw, n4m_params_destroy);
                CHECK(n4m_params_set_enum(chosen.get(), param.name, param.choices[c]) == N4M_OK);
                if (n4m_params_validate(ctx, chosen.get()) != N4M_OK) continue;  // required params
                std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> resent(
                    explicit_copy(ctx, index, chosen.get()), n4m_params_destroy);
                CHECK(n4m_params_validate(ctx, resent.get()) == N4M_OK);
            }
        }
    }

    // selection.cars with a single chain: top_k is inactive. Fit, export,
    // import, read the imported parameters and create a new estimator from them.
    current_ = "selection.cars round trip";
    int32_t index = -1;
    CHECK(n4m_method_find("selection.cars", &index) == N4M_OK);
    n4m_params_t* raw = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw, n4m_params_destroy);
    CHECK(n4m_params_set_enum(params.get(), "procedure", "single_chain") == N4M_OK);
    CHECK(n4m_params_set_int(params.get(), "top_k", 3) == N4M_OK);  // non-default
    CHECK(n4m_params_validate(ctx, params.get()) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(std::string(n4m_context_last_error(ctx)).find("'top_k' is inactive") != std::string::npos);
    CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
    params.reset(raw);
    CHECK(n4m_params_set_enum(params.get(), "procedure", "single_chain") == N4M_OK);
    n4m_estimator_t* est = nullptr;
    CHECK(n4m_estimator_create(ctx, "selection.cars", params.get(), &est) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> fitted(
        est, n4m_estimator_destroy);
    n4m_fit_inputs_v1_t fit{};
    fit.struct_size = sizeof(fit);
    fit.X = &inputs.X;
    fit.Y = &inputs.Y;
    CHECK(n4m_estimator_fit(ctx, fitted.get(), &fit) == N4M_OK);
    const std::vector<unsigned char> bytes = export_bytes(ctx, fitted.get());
    n4m_estimator_t* imported_raw = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &imported_raw) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> imported(
        imported_raw, n4m_estimator_destroy);
    n4m_params_t* copy = nullptr;
    CHECK(n4m_estimator_get_params(ctx, imported.get(), &copy) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> imported_params(
        copy, n4m_params_destroy);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> resent(
        explicit_copy(ctx, index, imported_params.get()), n4m_params_destroy);
    n4m_estimator_t* recreated = nullptr;
    CHECK(n4m_estimator_create(ctx, "selection.cars", imported_params.get(), &recreated) ==
          N4M_OK);
    n4m_estimator_destroy(recreated);
    recreated = nullptr;
    CHECK(n4m_estimator_create(ctx, "selection.cars", resent.get(), &recreated) == N4M_OK);
    n4m_estimator_destroy(recreated);
}

// ABI 2.14 parameter descriptors: the 2.13 layout stays accepted, recorded
// parameters are flagged, and seeds are optional (no published default).
void test_procedure_activity(n4m_context_t* ctx, const Inputs& inputs) {
    for (const char* id : {"selection.spa", "selection.vip_spa"}) {
        current_ = id;
        std::int32_t index = 0;
        CHECK(n4m_method_find(id, &index) == N4M_OK);
        n4m_params_t* raw = nullptr;
        CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
        std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw, n4m_params_destroy);
        CHECK(n4m_params_set_int(params.get(), "top_k", 0) == N4M_OK);  // the default
        CHECK(n4m_params_validate(ctx, params.get()) == N4M_OK);
        CHECK(n4m_params_set_int(params.get(), "top_k", 3) == N4M_OK);
        CHECK(n4m_params_validate(ctx, params.get()) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::string(n4m_context_last_error(ctx)).find("'top_k' is inactive") != std::string::npos);

        CHECK(n4m_params_set_enum(params.get(), "procedure", "fixed_length_pls") == N4M_OK);
        CHECK(n4m_params_validate(ctx, params.get()) == N4M_OK);
        CHECK(n4m_params_set_int(params.get(), "validation_fold", 0) == N4M_OK);
        n4m_estimator_t* invalid = nullptr;
        CHECK(n4m_estimator_create(ctx, id, params.get(), &invalid) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(invalid == nullptr);
        CHECK(std::string(n4m_context_last_error(ctx)).find("'validation_fold' is inactive") !=
              std::string::npos);

        n4m_estimator_t* valid = nullptr;
        CHECK(n4m_estimator_create(ctx, id, nullptr, &valid) == N4M_OK);
        std::vector<std::int64_t> folds(static_cast<std::size_t>(inputs.X.rows), 0);
        n4m_fit_inputs_v1_t with_folds{};
        with_folds.struct_size = sizeof(with_folds);
        with_folds.X = &inputs.X;
        with_folds.Y = &inputs.Y;
        with_folds.fold_ids = folds.data();
        with_folds.n_fold_ids = inputs.X.rows;
        const auto status = n4m_estimator_fit(ctx, valid, &with_folds);
        n4m_estimator_destroy(valid);
        CHECK(status == N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::string(n4m_context_last_error(ctx)).find("fold_ids is inactive") !=
              std::string::npos);
    }
}

void test_param_descriptors() {
    current_ = "param descriptors";
    int32_t index = -1;
    CHECK(n4m_method_find("models.pls.pls_regression", &index) == N4M_OK);
    n4m_param_info_v1_t pi{};
    pi.struct_size = offsetof(n4m_param_info_v1_t, recorded);
    CHECK(n4m_method_param_info_v1(index, 0, &pi) == N4M_OK);
    CHECK(std::strcmp(pi.name, "n_components") == 0 && pi.recorded == 0);
    pi.struct_size = sizeof(pi);
    CHECK(n4m_method_param_info_v1(index, 0, &pi) == N4M_OK && pi.recorded == 1);
    CHECK(n4m_method_find("augmentation.noise.gaussian_noise", &index) == N4M_OK);
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    bool seen = false;
    for (int32_t p = 0; p < info.n_params; ++p) {
        pi = n4m_param_info_v1_t{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
        if (std::strcmp(pi.name, "seed") != 0) continue;
        seen = true;
        CHECK(pi.has_default == 1 && pi.default_length == 0);
        int64_t count = -1;
        CHECK(n4m_method_param_default_int(index, p, nullptr, 0, &count) == N4M_OK && count == 0);
    }
    CHECK(seen);
    // An unset seed runs as seed 0.
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(nullptr, index, &params) == N4M_OK);
    int64_t seed = -1, count = 0;
    CHECK(n4m_params_get_int(params, "seed", &seed, 1, &count) == N4M_OK && seed == 0);
    n4m_params_destroy(params);
}

}  // namespace

// The generic adapter must propagate the shared SNV extent refusal. Every
// row is observed before asserting, so an old kernel cannot hide later reds.
void test_snv_parameter_domain(n4m_context_t* ctx) {
    double x[16] = {1, 3, 8, 20, 10, 11, 13, 18, -7, -3, 2, 9, 5, 5, 5, 5};
    auto xv = view(x, 4, 4);
    std::vector<std::string> failures;
    for (bool mean : {false, true})
        for (bool scale : {false, true})
            for (int64_t ddof : {int64_t{0},
                                 int64_t{1},
                                 int64_t{3},
                                 int64_t{4},
                                 int64_t{5},
                                 int64_t{2147483647}}) {
                int32_t index = -1;
                CHECK(n4m_method_find("preprocessing.scatter.snv", &index) == N4M_OK);
                n4m_params_t* params = nullptr;
                CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
                CHECK(n4m_params_set_bool(params, "with_mean", mean) == N4M_OK);
                CHECK(n4m_params_set_bool(params, "with_std", scale) == N4M_OK);
                CHECK(n4m_params_set_int(params, "ddof", ddof) == N4M_OK);
                n4m_estimator_t* est = nullptr;
                CHECK(n4m_estimator_create(ctx, "preprocessing.scatter.snv", params, &est)
                      == N4M_OK);
                n4m_params_destroy(params);
                n4m_fit_inputs_v1_t input{};
                input.struct_size = sizeof input;
                input.X = &xv;
                CHECK(n4m_estimator_fit(ctx, est, &input) == N4M_OK);
                double out[16];
                for (double& value : out)
                    value = -12345.0;
                auto ov = view(out, 4, 4);
                const auto status = n4m_estimator_transform(ctx, est, &xv, &ov);
                const bool invalid = scale && ddof >= 4;
                bool ok = status == (invalid ? N4M_ERR_INVALID_ARGUMENT : N4M_OK);
                if (invalid)
                    for (double value : out)
                        ok = ok && value == -12345.0;
                if (!invalid && !scale) {
                    const double centers[4] = {8.0, 13.0, 0.25, 5.0};
                    for (int i = 0; i < 16; ++i)
                        ok = ok && out[i] == x[i] - (mean ? centers[i / 4] : 0.0);
                }
                n4m_estimator_destroy(est);
                const auto label = "snv/mean=" + std::to_string(mean) + "/std="
                                   + std::to_string(scale) + "/ddof=" + std::to_string(ddof);
                std::printf("%s status=%d %s\n", label.c_str(), status, ok ? "PASS" : "FAIL");
                if (!ok)
                    failures.push_back(label);
            }
    for (const auto& failure : failures)
        std::fprintf(stderr, "FAIL %s\n", failure.c_str());
    CHECK(failures.empty());
}

// The generic MB-PLS role must fit the canonical NIPALS multi-block path: the
// public C API with an explicit scale_x = 0 configuration, never the legacy
// block-balanced path (scale_x = 1) that test_models_extra::test_mb_pls pins
// on the same fixture. Same engine: a configuration wiring check, not an
// independent reference. Tolerance is the fixture's MB-PLS gate (1e-8).
void test_mb_pls_role_is_canonical(n4m_context_t* ctx) {
    for (const auto& fx : ::n4m::test::fixtures::kMbPlsFixtures) {
        current_ = std::string("models.multiblock.mb_pls/canonical_role/") + fx.id;
        std::printf("%s\n", current_.c_str());
        std::vector<double> x(fx.X.values, fx.X.values + fx.X.size);
        std::vector<double> y(fx.Y.values, fx.Y.values + fx.Y.size);
        const int64_t n = fx.X.rows;
        const int64_t q = fx.Y.cols;
        auto X = view(x.data(), n, fx.X.cols);
        auto Y = view(y.data(), n, q);
        const auto n_blocks = static_cast<int64_t>(fx.block_sizes.size);
        // In-sample predictions of the explicit low-level C API.
        auto api = [&](int32_t scale_x) {
            n4m_config_t* cfg = nullptr;
            CHECK(n4m_config_create(&cfg) == N4M_OK);
            CHECK(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
            CHECK(n4m_config_set_scale_x(cfg, scale_x) == N4M_OK);
            n4m_method_result_t* result = nullptr;
            const n4m_status_t st = n4m_estimators_mb_pls_fit(
                ctx, cfg, &X, &Y, fx.block_sizes.values, n_blocks, &result);
            n4m_config_destroy(cfg);
            CHECK(st == N4M_OK);
            const double* data = nullptr;
            int64_t rows = 0, cols = 0;
            CHECK(n4m_method_result_get_double_matrix(result, "predictions", &data, &rows,
                                                      &cols) == N4M_OK);
            CHECK(rows == n && cols == q);
            std::vector<double> out(data, data + rows * cols);
            n4m_method_result_destroy(result);
            return out;
        };
        const auto canonical = api(0);
        const auto legacy = api(1);
        int32_t index = -1;
        CHECK(n4m_method_find("models.multiblock.mb_pls", &index) == N4M_OK);
        n4m_params_t* params = nullptr;
        CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
        CHECK(n4m_params_set_int(params, "n_components", fx.n_components) == N4M_OK);
        n4m_estimator_t* est = nullptr;
        const n4m_status_t created =
            n4m_estimator_create(ctx, "models.multiblock.mb_pls", params, &est);
        n4m_params_destroy(params);
        CHECK(created == N4M_OK);
        n4m_fit_inputs_v1_t input{};
        input.struct_size = sizeof input;
        input.X = &X;
        input.Y = &Y;
        input.block_sizes = fx.block_sizes.values;
        input.n_blocks = n_blocks;
        CHECK(n4m_estimator_fit(ctx, est, &input) == N4M_OK);
        std::vector<double> role(canonical.size()), replay(canonical.size());
        auto R = view(role.data(), n, q);
        CHECK(n4m_estimator_predict(ctx, est, &X, &R) == N4M_OK);
        double from_legacy = 0.0;
        for (size_t i = 0; i < role.size(); ++i) {
            const double diff = std::fabs(role[i] - canonical[i]);
            const double scale = std::max({std::fabs(role[i]), std::fabs(canonical[i]), 1.0});
            CHECK(diff <= 1e-8 || diff <= 1e-8 * scale);
            from_legacy = std::max(from_legacy, std::fabs(role[i] - legacy[i]));
        }
        // An unconfigured (legacy) factory cannot satisfy both checks.
        CHECK(from_legacy > 1e-6);
        const auto bytes = export_bytes(ctx, est);
        n4m_estimator_t* back = nullptr;
        CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
        auto P = view(replay.data(), n, q);
        CHECK(n4m_estimator_predict(ctx, back, &X, &P) == N4M_OK);
        CHECK(std::memcmp(role.data(), replay.data(), role.size() * sizeof(double)) == 0);
        n4m_estimator_destroy(back);
        n4m_estimator_destroy(est);
    }
}

// `scale_y` of the two MB-PLS roles is the C option of the same name, and a
// state keeps it.
void test_mb_pls_roles_scale_the_responses(n4m_context_t* ctx) {
    const auto& fx = ::n4m::test::fixtures::kMbPlsFixtures[0];
    std::vector<double> x(fx.X.values, fx.X.values + fx.X.size);
    std::vector<double> y(fx.Y.values, fx.Y.values + fx.Y.size);
    for (size_t i = 0; i < y.size(); i += 2) y[i] *= 100.0;
    const int64_t n = fx.X.rows;
    const int64_t q = fx.Y.cols;
    auto X = view(x.data(), n, fx.X.cols);
    auto Y = view(y.data(), n, q);
    const auto n_blocks = static_cast<int64_t>(fx.block_sizes.size);
    for (const bool standardized : {false, true}) {
        const char* method = standardized ? "models.multiblock.mb_pls_standardized_simpls"
                                          : "models.multiblock.mb_pls";
        current_ = std::string(method) + "/scale_y";
        std::printf("%s\n", current_.c_str());
        std::vector<double> plain;
        for (const int32_t scale_y : {0, 1}) {
            n4m_config_t* cfg = nullptr;
            CHECK(n4m_config_create(&cfg) == N4M_OK);
            CHECK(n4m_config_set_n_components(cfg, fx.n_components) == N4M_OK);
            CHECK(n4m_config_set_scale_x(cfg, standardized ? 1 : 0) == N4M_OK);
            CHECK(n4m_config_set_solver(cfg, standardized ? N4M_SOLVER_SIMPLS
                                                          : N4M_SOLVER_NIPALS) == N4M_OK);
            CHECK(n4m_config_set_mb_pls_scale_y(cfg, scale_y) == N4M_OK);
            n4m_method_result_t* result = nullptr;
            const n4m_status_t fitted = n4m_estimators_mb_pls_fit(
                ctx, cfg, &X, &Y, fx.block_sizes.values, n_blocks, &result);
            n4m_config_destroy(cfg);
            CHECK(fitted == N4M_OK);
            const double* data = nullptr;
            int64_t rows = 0, cols = 0;
            CHECK(n4m_method_result_get_double_matrix(result, "predictions", &data, &rows,
                                                      &cols) == N4M_OK);
            CHECK(rows == n && cols == q);
            const std::vector<double> expected(data, data + rows * cols);
            n4m_method_result_destroy(result);

            int32_t index = -1;
            CHECK(n4m_method_find(method, &index) == N4M_OK);
            n4m_params_t* params = nullptr;
            CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
            CHECK(n4m_params_set_int(params, "n_components", fx.n_components) == N4M_OK);
            CHECK(n4m_params_set_bool(params, "scale_y", scale_y) == N4M_OK);
            n4m_estimator_t* est = nullptr;
            const n4m_status_t created = n4m_estimator_create(ctx, method, params, &est);
            n4m_params_destroy(params);
            CHECK(created == N4M_OK);
            n4m_fit_inputs_v1_t input{};
            input.struct_size = sizeof input;
            input.X = &X;
            input.Y = &Y;
            input.block_sizes = fx.block_sizes.values;
            input.n_blocks = n_blocks;
            CHECK(n4m_estimator_fit(ctx, est, &input) == N4M_OK);
            std::vector<double> role(expected.size()), replay(expected.size());
            auto R = view(role.data(), n, q);
            CHECK(n4m_estimator_predict(ctx, est, &X, &R) == N4M_OK);
            for (size_t i = 0; i < role.size(); ++i)
                CHECK(std::fabs(role[i] - expected[i]) <=
                      1e-10 * std::max(1.0, std::fabs(expected[i])));
            const auto bytes = export_bytes(ctx, est);
            n4m_estimator_t* back = nullptr;
            CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) ==
                  N4M_OK);
            auto P = view(replay.data(), n, q);
            CHECK(n4m_estimator_predict(ctx, back, &X, &P) == N4M_OK);
            CHECK(role == replay);
            CHECK(export_bytes(ctx, back) == bytes);
            n4m_estimator_destroy(back);
            n4m_estimator_destroy(est);
            if (scale_y == 0) {
                plain = role;
            } else {
                double change = 0.0;
                for (size_t i = 0; i < role.size(); ++i)
                    change = std::max(change, std::fabs(role[i] - plain[i]));
                CHECK(change > 1e-3);
            }
        }
    }
}

// Saturated sigmoid kernel PLS: z = 0.6 <x, y> + 2 lies in [9.2, 27.2], so
// every tanh(z) rounds to within a few ulps of 1 (or to 1) and centering
// keeps only the differences between entries. The expected predictions were
// computed from the same binary64 inputs with 60-digit decimal arithmetic
// (exact Gram matrix, centering and two-component PLS1). Centering the
// rounded tanh() values instead misses them by up to 3e-8.
void test_kernel_pls_saturated_sigmoid(n4m_context_t* ctx) {
    current_ = "models.pls.kernel/saturated_sigmoid";
    std::vector<double> x = {3, 1, 2, 2, 4, 1, 1, 2, 5, 4, 3, 3,
                             2, 2, 2, 5, 1, 4, 3, 5, 2, 1, 3, 3};
    std::vector<double> y = {1.5, -0.5, 2.0, 0.25, -1.0, 3.0, 0.75, -2.0};
    std::vector<double> query = {2, 3, 4, 4, 2, 1, 3, 3, 3};
    const double expected_train[] = {1.634554582450419,  -1.013540894554777,  1.404167273271266,
                                     1.4626702002563443, -1.3842072168382777, 1.4630783240673075,
                                     1.460890270151328,  -1.0276125388036106};
    const double expected_query[] = {1.4563532115753024, 1.6774014523902872,
                                     1.4605801264998017};
    auto X = view(x.data(), 8, 3);
    auto Y = view(y.data(), 8, 1);
    auto Q = view(query.data(), 3, 3);
    int32_t index = -1;
    CHECK(n4m_method_find("models.pls.kernel", &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "n_components", 2) == N4M_OK);
    CHECK(n4m_params_set_enum(params, "kernel", "sigmoid") == N4M_OK);
    CHECK(n4m_params_set_double(params, "gamma", 0.6) == N4M_OK);
    CHECK(n4m_params_set_double(params, "coef0", 2.0) == N4M_OK);
    n4m_estimator_t* est = nullptr;
    const n4m_status_t created = n4m_estimator_create(ctx, "models.pls.kernel", params, &est);
    n4m_params_destroy(params);
    CHECK(created == N4M_OK);
    n4m_fit_inputs_v1_t input{};
    input.struct_size = sizeof input;
    input.X = &X;
    input.Y = &Y;
    CHECK(n4m_estimator_fit(ctx, est, &input) == N4M_OK);
    auto check = [&](n4m_matrix_view_t& rows, const double* expected, int64_t n) {
        std::vector<double> out(static_cast<size_t>(n));
        auto P = view(out.data(), n, 1);
        CHECK(n4m_estimator_predict(ctx, est, &rows, &P) == N4M_OK);
        for (int64_t i = 0; i < n; ++i) {
            const double e = expected[i];
            CHECK(std::fabs(out[static_cast<size_t>(i)] - e) <= 1e-12 + 1e-10 * std::fabs(e));
        }
    };
    check(X, expected_train, 8);
    check(Q, expected_query, 3);
    n4m_estimator_destroy(est);
}

void test_kernel_pls_rosipal_trejo(n4m_context_t* ctx) {
    const char* id = "models.pls.kernel_rosipal_trejo";
    current_ = id;
    double x[] = {-1, 0, 0, 1, 1, -1, 2, 1, -1, 2, 1, 2};
    double y[] = {1, -1, 1, -1, 0, 0, 5, 1, 3, -5, 3, -3};
    double query[] = {0.2, -0.1, 0.8, 0.7};
    // rchemo 0.1.4 kplsr, krbf(gamma=0.3), nlv=2, tol=1e-13, maxit=500.
    const double expected[] = {0.34666601490979021, 0.03140983251230467,
                               2.3633842387751205, -0.31478909328632154};
    auto X = view(x, 6, 2);
    auto Y = view(y, 6, 2);
    auto Q = view(query, 2, 2);
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    n4m_params_t* raw_params = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw_params) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>
        params(raw_params, n4m_params_destroy);
    CHECK(n4m_params_set_double(params.get(), "gamma", 0.3) == N4M_OK);

    n4m_estimator_t* raw_estimator = nullptr;
    CHECK(n4m_estimator_create(ctx, id, params.get(), &raw_estimator) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>
        estimator(raw_estimator, n4m_estimator_destroy);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof inputs;
    inputs.X = &X;
    inputs.Y = &Y;
    CHECK(n4m_estimator_fit(ctx, estimator.get(), &inputs) == N4M_OK);
    double predictions[4] = {};
    auto P = view(predictions, 2, 2);
    CHECK(n4m_estimator_predict(ctx, estimator.get(), &Q, &P) == N4M_OK);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(std::abs(predictions[i] - expected[i]) <= 1e-12 + 1e-10 * std::abs(expected[i]));
    }
}

// MI32_ESTIMATOR_V1: public ABI only; no hidden conversion helper export.
static void test_raw_i32_case(
    n4m_context_t* ctx, const char* id, const char* parameter, int64_t value, bool supervised) {
    current_ = std::string("MI32_ESTIMATOR_V1/") + id + "/" + std::to_string(value);
    std::printf("%s\n", current_.c_str());
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    n4m_params_t* raw_params = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw_params) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw_params,
                                                                        n4m_params_destroy);
    CHECK(n4m_params_set_int(params.get(), parameter, value) == N4M_OK);
    int64_t stored = 0, count = 0;
    CHECK(n4m_params_get_int(params.get(), parameter, &stored, 1, &count) == N4M_OK);
    CHECK(count == 1 && stored == value);
    CHECK(n4m_params_validate(ctx, params.get()) == N4M_OK);
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_create(ctx, id, params.get(), &raw) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> est(raw,
                                                                           n4m_estimator_destroy);
    double x[] = {1, 3, 5, 2, 2, 4, 6, 9, 3, 1, 0, 4, 9, 8, 1, 2, 4, 4, 7, 1, 0, 2, 3, 8};
    const std::vector<double> original(x, x + 24);
    double y[] = {-4, -4, 3, 8, -3, -3};
    auto X = view(x, 6, 4), Y = view(y, 6, 1);
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &X;
    in.Y = supervised ? &Y : nullptr;
    CHECK(n4m_estimator_fit(ctx, est.get(), &in) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(std::strcmp(n4m_context_last_error(ctx), "integer parameter exceeds int32") == 0);
    int32_t fitted = -1;
    CHECK(n4m_estimator_is_fitted(est.get(), &fitted) == N4M_OK && fitted == 0);
    double output[24];
    std::fill(output, output + 24, -777.25);
    auto out = view(output, 6, supervised ? 1 : 4);
    const auto st = supervised ? n4m_estimator_predict(ctx, est.get(), &X, &out)
                               : n4m_estimator_transform(ctx, est.get(), &X, &out);
    CHECK(st == N4M_ERR_NOT_FITTED);
    CHECK(std::all_of(output, output + 24, [](double v) {
        return v == -777.25;
    }));
    CHECK(std::equal(original.begin(), original.end(), x));
}

static void test_raw_i32_public_upper_and_wide_seed(n4m_context_t* ctx) {
    current_ = "MI32_ESTIMATOR_V1/upper-and-wide-seed";
    std::puts(current_.c_str());
    int32_t index = -1;
    CHECK(n4m_method_find("preprocessing.scatter.snv", &index) == N4M_OK);
    n4m_params_t* raw_params = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw_params) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> params(raw_params,
                                                                        n4m_params_destroy);
    CHECK(n4m_params_set_int(params.get(), "ddof", std::numeric_limits<int32_t>::max()) == N4M_OK);
    CHECK(n4m_params_set_bool(params.get(), "with_std", 0) == N4M_OK);
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_create(ctx, "preprocessing.scatter.snv", params.get(), &raw) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> est(raw,
                                                                           n4m_estimator_destroy);
    double x[] = {1, 3, 5, 2, 4, 6}, out[6]{};
    auto X = view(x, 2, 3), Y = view(out, 2, 3);
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &X;
    CHECK(n4m_estimator_fit(ctx, est.get(), &in) == N4M_OK);
    CHECK(n4m_estimator_transform(ctx, est.get(), &X, &Y) == N4M_OK);
    const double expected[] = {-2, 0, 2, -2, 0, 2};
    CHECK(std::equal(out, out + 6, expected));
    CHECK(n4m_method_find("augmentation.noise.gaussian_noise", &index) == N4M_OK);
    n4m_params_t* seed_raw = nullptr;
    CHECK(n4m_params_create(ctx, index, &seed_raw) == N4M_OK);
    std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)> seed(seed_raw, n4m_params_destroy);
    const int64_t wide = (int64_t{1} << 40) + 17;
    CHECK(n4m_params_set_int(seed.get(), "seed", wide) == N4M_OK);
    CHECK(n4m_params_validate(ctx, seed.get()) == N4M_OK);
    int64_t stored = 0, count = 0;
    CHECK(n4m_params_get_int(seed.get(), "seed", &stored, 1, &count) == N4M_OK);
    CHECK(stored == wide && count == 1);
    n4m_method_result_t* result = nullptr;
    CHECK(n4m_procedure_run(ctx, index, seed.get(), &in, &result) == N4M_OK);
    CHECK(result != nullptr);
    n4m_method_result_destroy(result);
}

static void test_raw_i32_failed_refit(n4m_context_t* ctx, Inputs& fixture, int64_t bad) {
    current_ = "MI32_ESTIMATOR_V1/feature-groups/" + std::to_string(bad);
    std::puts(current_.c_str());
    const char* id = "models.sparse.group_sparse_pls";
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_create(ctx, id, nullptr, &raw) == N4M_OK);
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)> est(raw,
                                                                           n4m_estimator_destroy);
    auto groups = fixture.feature_groups;
    n4m_fit_inputs_v1_t in{};
    in.struct_size = sizeof(in);
    in.X = &fixture.X;
    in.Y = &fixture.Y;
    in.feature_groups = groups.data();
    in.n_feature_groups = kCols;
    CHECK(n4m_estimator_fit(ctx, est.get(), &in) == N4M_OK);
    std::vector<double> before(static_cast<size_t>(kTrain)), after(before.size(), -777.25);
    auto A = view(before.data(), kTrain, 1), Z = view(after.data(), kTrain, 1);
    CHECK(n4m_estimator_predict(ctx, est.get(), &fixture.X, &A) == N4M_OK);
    groups[0] = bad;
    CHECK(n4m_estimator_fit(ctx, est.get(), &in) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(std::strcmp(n4m_context_last_error(ctx), "integer parameter exceeds int32") == 0);
    int32_t fitted = 0;
    CHECK(n4m_estimator_is_fitted(est.get(), &fitted) == N4M_OK && fitted == 1);
    CHECK(n4m_estimator_predict(ctx, est.get(), &fixture.X, &Z) == N4M_OK);
    CHECK(std::memcmp(before.data(), after.data(), before.size() * sizeof(double)) == 0);
}

// Focused case callable by the existing private narrow-driver pattern.
void test_standard_scale_ddof(n4m_context_t* ctx) {
    current_ = "standard_scale/ddof";
    using Estimator = std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>;
    using Parameters = std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>;
    int32_t index = -1;
    CHECK(n4m_method_find("preprocessing.scaling.standard_scale", &index) == N4M_OK);
    auto make = [&](int64_t ddof, bool explicit_ddof, bool mean, bool scale) {
        n4m_params_t* raw_params = nullptr;
        CHECK(n4m_params_create(ctx, index, &raw_params) == N4M_OK);
        Parameters params(raw_params, n4m_params_destroy);
        int64_t value = -1, count = 0;
        CHECK(n4m_params_get_int(params.get(), "ddof", &value, 1, &count) == N4M_OK);
        CHECK(value == 0 && count == 1);
        if (explicit_ddof) CHECK(n4m_params_set_int(params.get(), "ddof", ddof) == N4M_OK);
        CHECK(n4m_params_set_bool(params.get(), "with_mean", mean ? 1 : 0) == N4M_OK);
        CHECK(n4m_params_set_bool(params.get(), "with_std", scale ? 1 : 0) == N4M_OK);
        n4m_estimator_t* raw = nullptr;
        CHECK(n4m_estimator_create(ctx, "preprocessing.scaling.standard_scale", params.get(),
                                   &raw) == N4M_OK);
        return Estimator(raw, n4m_estimator_destroy);
    };
    const double offset = 1099511627776.0;  // 2^40, exactly representable.
    double train[] = {offset, 7, 0, offset + 2, 7, 2,
                      offset + 4, 7, 4, offset + 6, 7, 6};
    double heldout[] = {offset + 1, 7, 1, offset + 5, 7, 5};
    auto X = view(train, 4, 3), H = view(heldout, 2, 3);
    n4m_fit_inputs_v1_t inputs{};
    inputs.struct_size = sizeof(inputs);
    inputs.X = &X;
    auto transform = [&](const n4m_estimator_t* est) {
        std::vector<double> out(6);
        auto O = view(out.data(), 2, 3);
        CHECK(n4m_estimator_transform(ctx, est, &H, &O) == N4M_OK);
        return out;
    };
    for (int64_t ddof : {int64_t{0}, int64_t{1}}) {
        for (bool mean : {false, true}) {
            for (bool scale : {false, true}) {
                auto est = make(ddof, true, mean, scale);
                CHECK(n4m_estimator_fit(ctx, est.get(), &inputs) == N4M_OK);
                const auto out = transform(est.get());
                for (size_t r = 0; r < 2; ++r) {
                    for (size_t c = 0; c < 3; ++c) {
                        const double center = c == 0 ? offset + 3 : c == 1 ? 7 : 3;
                        const double sd = c == 1 ? 1 : std::sqrt(20.0 / (4 - ddof));
                        const double expected = (heldout[r * 3 + c] - (mean ? center : 0)) /
                                                (scale ? sd : 1);
                        CHECK(std::fabs(out[r * 3 + c] - expected) <=
                              1e-12 * (1 + std::fabs(expected)));
                    }
                    CHECK(out[r * 3 + 1] == (mean ? 0 : 7));
                }
                const auto bytes = export_bytes(ctx, est.get());
                n4m_estimator_t* raw_back = nullptr;
                CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(),
                                                       &raw_back) == N4M_OK);
                Estimator back(raw_back, n4m_estimator_destroy);
                const auto replay = transform(back.get());
                CHECK(std::memcmp(out.data(), replay.data(), out.size() * sizeof(double)) == 0);
                CHECK(export_bytes(ctx, back.get()) == bytes);
                if (ddof == 0) {
                    auto defaults = make(0, false, mean, scale);
                    CHECK(n4m_estimator_fit(ctx, defaults.get(), &inputs) == N4M_OK);
                    const auto omitted = transform(defaults.get());
                    CHECK(std::memcmp(out.data(), omitted.data(), out.size() * sizeof(double)) == 0);
                    CHECK(export_bytes(ctx, defaults.get()) == bytes);
                }
            }
        }
    }
    double singleton[] = {0.1, 7};
    auto S = view(singleton, 1, 2);
    inputs.X = &S;
    for (bool scale : {false, true}) {
        auto est = make(0, false, true, scale);
        CHECK(n4m_estimator_fit(ctx, est.get(), &inputs) == N4M_OK);
        double zeros[] = {-1, -1};
        auto Z = view(zeros, 1, 2);
        CHECK(n4m_estimator_transform(ctx, est.get(), &S, &Z) == N4M_OK);
        CHECK(zeros[0] == 0 && zeros[1] == 0);
        for (int64_t ddof : {int64_t{1}, int64_t{2}, std::numeric_limits<int64_t>::max()}) {
            auto invalid = make(ddof, true, true, scale);
            CHECK(n4m_estimator_fit(ctx, invalid.get(), &inputs) == N4M_ERR_INVALID_ARGUMENT);
        }
    }
    n4m_params_t* raw_params = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw_params) == N4M_OK);
    Parameters params(raw_params, n4m_params_destroy);
    CHECK(n4m_params_set_int(params.get(), "ddof", -1) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_double(params.get(), "ddof", 0.5) == N4M_ERR_INVALID_ARGUMENT);
}

using EstimatorPtr = std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>;
using ParamsPtr = std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>;

ParamsPtr method_params(n4m_context_t* ctx, const char* method_id) {
    int32_t index = -1;
    CHECK(n4m_method_find(method_id, &index) == N4M_OK);
    n4m_params_t* raw = nullptr;
    CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
    return ParamsPtr(raw, n4m_params_destroy);
}

// Fits `method_id` on X (with an optional axis); returns null when refused.
EstimatorPtr fit_with(n4m_context_t* ctx, const char* method_id, const n4m_params_t* params,
                      std::vector<double>& X, int64_t rows, int64_t cols,
                      const std::vector<double>* axis = nullptr,
                      n4m_status_t expected = N4M_OK) {
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_create(ctx, method_id, params, &raw) == N4M_OK);
    EstimatorPtr est(raw, n4m_estimator_destroy);
    auto V = view(X.data(), rows, cols);
    n4m_fit_inputs_v1_t fit{};
    fit.struct_size = sizeof(fit);
    fit.X = &V;
    if (axis != nullptr) {
        fit.axis = axis->data();
        fit.n_axis = static_cast<int64_t>(axis->size());
    }
    const n4m_status_t st = n4m_estimator_fit(ctx, est.get(), &fit);
    CHECK(st == expected);
    if (st != N4M_OK) est.reset();
    return est;
}

std::vector<double> transform_with(n4m_context_t* ctx, const n4m_estimator_t* est,
                                   std::vector<double>& X, int64_t rows, int64_t cols) {
    std::vector<double> out(X.size(), -1.0);
    auto V = view(X.data(), rows, cols);
    auto O = view(out.data(), rows, cols);
    CHECK(n4m_estimator_transform(ctx, est, &V, &O) == N4M_OK);
    return out;
}

void test_spectral_conversions(n4m_context_t* ctx) {
    // (X - D) / (W - D): 40 / 100, 30 / 60, and a dead pixel (W == D).
    current_ = "reflectance_from_references/analytic";
    {
        const char* id = "preprocessing.signal_conversion.reflectance_from_references";
        auto params = method_params(ctx, id);
        const double white[] = {110.0, 60.0, 10.0}, dark[] = {10.0, 0.0, 10.0};
        CHECK(n4m_params_set_double_array(params.get(), "white_reference", white, 3) == N4M_OK);
        CHECK(n4m_params_set_double_array(params.get(), "dark_reference", dark, 3) == N4M_OK);
        std::vector<double> X{50.0, 30.0, 10.0, 10.0, 60.0, 99.0};
        auto est = fit_with(ctx, id, params.get(), X, 2, 3);
        auto out = transform_with(ctx, est.get(), X, 2, 3);
        CHECK(out[0] == 0.4);
        CHECK(out[1] == 0.5);
        CHECK(std::isnan(out[2]));
        CHECK(out[3] == 0.0);
        CHECK(out[4] == 1.0);
        CHECK(std::isnan(out[5]));
        CHECK(n4m_params_set_bool(params.get(), "as_percent", 1) == N4M_OK);
        auto pct = fit_with(ctx, id, params.get(), X, 2, 3);
        auto out_pct = transform_with(ctx, pct.get(), X, 2, 3);
        CHECK(out_pct[0] == 40.0);
        CHECK(out_pct[1] == 50.0);
        // N4ME replays the references.
        const auto bytes = export_bytes(ctx, pct.get());
        n4m_estimator_t* back = nullptr;
        CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
        EstimatorPtr replay(back, n4m_estimator_destroy);
        auto again = transform_with(ctx, replay.get(), X, 2, 3);
        CHECK(std::memcmp(again.data(), out_pct.data(), again.size() * sizeof(double)) == 0);
        // References of another width are refused.
        std::vector<double> narrow{1.0, 2.0};
        fit_with(ctx, id, params.get(), narrow, 1, 2, nullptr, N4M_ERR_SHAPE_MISMATCH);
        const double short_dark[] = {0.0};
        CHECK(n4m_params_set_double_array(params.get(), "dark_reference", short_dark, 1) ==
              N4M_OK);
        n4m_estimator_t* bad = nullptr;
        CHECK(n4m_estimator_create(ctx, id, params.get(), &bad) == N4M_OK);
        EstimatorPtr bad_est(bad, n4m_estimator_destroy);
        auto V = view(X.data(), 2, 3);
        n4m_fit_inputs_v1_t fit{};
        fit.struct_size = sizeof(fit);
        fit.X = &V;
        CHECK(n4m_estimator_fit(ctx, bad_est.get(), &fit) != N4M_OK);
    }

    // R = 1 / (1 + F + sqrt(F (F + 2))) inverts F = (1 - R)^2 / (2 R).
    current_ = "from_kubelka_munk/analytic";
    {
        const char* id = "preprocessing.signal_conversion.from_kubelka_munk";
        auto params = method_params(ctx, id);
        const std::vector<double> r{1e-6, 0.01, 0.2, 0.5, 0.9, 0.999999, 1.0};
        std::vector<double> F;
        for (double v : r) F.push_back((1.0 - v) * (1.0 - v) / (2.0 * v));
        F.push_back(-1e-3);
        F.push_back(std::numeric_limits<double>::infinity());
        F.push_back(1e12);
        const int64_t n = static_cast<int64_t>(F.size());
        auto est = fit_with(ctx, id, params.get(), F, 1, n);
        auto out = transform_with(ctx, est.get(), F, 1, n);
        for (size_t i = 0; i < r.size(); ++i) {
            CHECK(std::abs(out[i] - r[i]) <= 2e-15 * r[i] + 1e-16);
        }
        CHECK(out[r.size() - 1] == 1.0);
        CHECK(std::isnan(out[r.size()]));
        CHECK(out[r.size() + 1] == 0.0);
        // Large F: R = 1 / (2 F) - 1 / (2 F^2) + O(F^-3), no cancellation.
        CHECK(std::abs(out[r.size() + 2] / (0.5e-12 - 0.5e-24) - 1.0) < 1e-12);
        CHECK(n4m_params_set_bool(params.get(), "is_percent", 1) == N4M_OK);
        auto pct = fit_with(ctx, id, params.get(), F, 1, n);
        auto out_pct = transform_with(ctx, pct.get(), F, 1, n);
        CHECK(out_pct[3] == 100.0 * out[3]);
    }

    current_ = "axis_unit_conversion/analytic";
    {
        const char* id = "preprocessing.resampling.axis_unit_conversion";
        auto params = method_params(ctx, id);  // nm -> cm-1
        std::vector<double> axis{1000.0, 1250.0, 2500.0};
        std::vector<double> X{1.0, 2.0, 3.0, 10.0, 20.0, 30.0};
        auto est = fit_with(ctx, id, params.get(), X, 2, 3, &axis);
        auto out = transform_with(ctx, est.get(), X, 2, 3);
        CHECK((out == std::vector<double>{3.0, 2.0, 1.0, 30.0, 20.0, 10.0}));
        const n4m_method_result_t* result = nullptr;
        CHECK(n4m_estimator_fit_result(est.get(), &result) == N4M_OK);
        const double* converted = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(result, "axis", &converted, &rows, &cols) ==
              N4M_OK);
        CHECK((rows == 1 && cols == 3));
        CHECK((std::vector<double>(converted, converted + 3) ==
               std::vector<double>{4000.0, 8000.0, 10000.0}));
        const int64_t* order = nullptr;
        int64_t n_order = 0;
        CHECK(n4m_method_result_get_int64_vector(result, "source_columns", &order, &n_order) ==
              N4M_OK);
        CHECK((std::vector<int64_t>(order, order + n_order) == std::vector<int64_t>{2, 1, 0}));
        // Densities per nm become densities per cm-1: |d lambda / d nu| = lambda^2 / 1e7.
        CHECK(n4m_params_set_bool(params.get(), "spectral_density", 1) == N4M_OK);
        auto density = fit_with(ctx, id, params.get(), X, 2, 3, &axis);
        auto d = transform_with(ctx, density.get(), X, 2, 3);
        CHECK(d[0] == 3.0 * 0.625);
        CHECK(d[1] == 2.0 * 0.15625);
        CHECK(d[2] == 1.0 * 0.1);
        // The state is the source axis; the import rebuilds the same plan.
        const auto bytes = export_bytes(ctx, density.get());
        n4m_estimator_t* back = nullptr;
        CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
        EstimatorPtr replay(back, n4m_estimator_destroy);
        CHECK(transform_with(ctx, replay.get(), X, 2, 3) == d);
        // um -> nm, and cm-1 -> um.
        auto um = method_params(ctx, id);
        CHECK(n4m_params_set_enum(um.get(), "source_unit", "um") == N4M_OK);
        CHECK(n4m_params_set_enum(um.get(), "target_unit", "nm") == N4M_OK);
        std::vector<double> um_axis{2.5, 1.0, 1.25};
        auto um_est = fit_with(ctx, id, um.get(), X, 2, 3, &um_axis);
        CHECK(n4m_estimator_fit_result(um_est.get(), &result) == N4M_OK);
        CHECK(n4m_method_result_get_double_matrix(result, "axis", &converted, &rows, &cols) ==
              N4M_OK);
        CHECK((std::vector<double>(converted, converted + 3) ==
               std::vector<double>{1000.0, 1250.0, 2500.0}));
        CHECK((transform_with(ctx, um_est.get(), X, 2, 3) ==
               std::vector<double>{2.0, 3.0, 1.0, 20.0, 30.0, 10.0}));
        CHECK(n4m_params_set_enum(um.get(), "source_unit", "cm-1") == N4M_OK);
        CHECK(n4m_params_set_enum(um.get(), "target_unit", "um") == N4M_OK);
        std::vector<double> nu{4000.0, 10000.0};
        std::vector<double> two{1.0, 2.0};
        auto nu_est = fit_with(ctx, id, um.get(), two, 1, 2, &nu);
        CHECK(n4m_estimator_fit_result(nu_est.get(), &result) == N4M_OK);
        CHECK(n4m_method_result_get_double_matrix(result, "axis", &converted, &rows, &cols) ==
              N4M_OK);
        CHECK((std::vector<double>(converted, converted + 2) == std::vector<double>{1.0, 2.5}));
        // Non-positive, non-finite, duplicate or mismatched axes are refused.
        for (const auto& bad : {std::vector<double>{0.0, 1.0, 2.0},
                                std::vector<double>{-1.0, 1.0, 2.0},
                                std::vector<double>{1.0, std::nan(""), 2.0},
                                std::vector<double>{1.0, 1.0, 2.0},
                                std::vector<double>{1.0, 2.0}}) {
            n4m_estimator_t* raw = nullptr;
            CHECK(n4m_estimator_create(ctx, id, params.get(), &raw) == N4M_OK);
            EstimatorPtr refused(raw, n4m_estimator_destroy);
            auto V = view(X.data(), 2, 3);
            n4m_fit_inputs_v1_t fit{};
            fit.struct_size = sizeof(fit);
            fit.X = &V;
            fit.axis = bad.data();
            fit.n_axis = static_cast<int64_t>(bad.size());
            CHECK(n4m_estimator_fit(ctx, refused.get(), &fit) != N4M_OK);
        }
    }
}

// A catalog preset (preprocessing.signal_conversion.reflectance_from_references
// preset=plantcv fixes clip=unit_interval): it reproduces the explicit option,
// N4ME writes the fixed value explicitly and imports it under the preset, and
// the resolved parameters of the imported estimator create and fit again.
void test_preset_n4me_round_trip(n4m_context_t* ctx) {
    current_ = "preset/n4me round trip";
    const char* id = "preprocessing.signal_conversion.reflectance_from_references";
    const double white[] = {1.0, 2.0, 3.0, 4.0, 5.0}, dark[] = {0.0, 0.5, 1.0, 1.5, 2.0};
    // Reflectances on both sides of [0, 1].
    std::vector<double> X{-0.5, 1.0, 2.0, 3.0, 9.0, 0.5, 1.25, 2.0, 2.75, 3.5,
                          1.2,  2.9, 3.4, 4.5, 1.0};
    const auto make = [&](const char* name, const char* value) {
        auto params = method_params(ctx, id);
        CHECK(n4m_params_set_double_array(params.get(), "white_reference", white, 5) == N4M_OK);
        CHECK(n4m_params_set_double_array(params.get(), "dark_reference", dark, 5) == N4M_OK);
        CHECK(n4m_params_set_enum(params.get(), name, value) == N4M_OK);
        return params;
    };
    auto preset_params = make("preset", "plantcv");
    auto explicit_params = make("clip", "unit_interval");
    auto est = fit_with(ctx, id, preset_params.get(), X, 3, 5);
    auto out = transform_with(ctx, est.get(), X, 3, 5);
    auto clipped = transform_with(ctx, fit_with(ctx, id, explicit_params.get(), X, 3, 5).get(), X,
                                  3, 5);
    CHECK(std::memcmp(out.data(), clipped.data(), out.size() * sizeof(double)) == 0);
    CHECK(out[0] == 0.0 && out[4] == 1.0 && out[5] == 0.5);
    const auto bytes = export_bytes(ctx, est.get());
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &raw) == N4M_OK);
    EstimatorPtr imported(raw, n4m_estimator_destroy);
    auto again = transform_with(ctx, imported.get(), X, 3, 5);
    CHECK(std::memcmp(again.data(), out.data(), out.size() * sizeof(double)) == 0);
    CHECK(export_bytes(ctx, imported.get()) == bytes);
    n4m_params_t* copy = nullptr;
    CHECK(n4m_estimator_get_params(ctx, imported.get(), &copy) == N4M_OK);
    ParamsPtr resolved(copy, n4m_params_destroy);
    int64_t clip = -1, count = 0;
    CHECK(n4m_params_get_int(resolved.get(), "clip", &clip, 1, &count) == N4M_OK && clip == 1);
    auto refit = transform_with(ctx, fit_with(ctx, id, resolved.get(), X, 3, 5).get(), X, 3, 5);
    CHECK(std::memcmp(refit.data(), out.data(), out.size() * sizeof(double)) == 0);
}

void test_splice_correction(n4m_context_t* ctx) {
    current_ = "splice_correction/analytic";
    const char* id = "preprocessing.signal_conversion.splice_correction";
    // Three detectors over bands 1..9: [1, 2, 3], [4, 5, 6], [7, 8, 9].
    std::vector<double> axis{1, 2, 3, 4, 5, 6, 7, 8, 9};
    const double splices[] = {4.0, 7.0};
    std::vector<double> X{1, 1, 1, 2, 2, 2, 8, 8, 8};
    auto params = method_params(ctx, id);
    CHECK(n4m_params_set_double_array(params.get(), "splices", splices, 2) == N4M_OK);
    // Multiplicative, middle reference: x2 on the left, x1/4 on the right.
    auto est = fit_with(ctx, id, params.get(), X, 1, 9, &axis);
    CHECK((transform_with(ctx, est.get(), X, 1, 9) ==
           std::vector<double>{2, 2, 2, 2, 2, 2, 2, 2, 2}));
    // Additive, first segment as reference, chained: +1 then -6.
    CHECK(n4m_params_set_enum(params.get(), "method", "additive") == N4M_OK);
    CHECK(n4m_params_set_int(params.get(), "reference_segment", 0) == N4M_OK);
    auto add = fit_with(ctx, id, params.get(), X, 1, 9, &axis);
    CHECK((transform_with(ctx, add.get(), X, 1, 9) ==
           std::vector<double>{1, 1, 1, 1, 1, 1, 1, 1, 1}));
    // Window: the mean of the bands within 1.5 of the splice on each side.
    std::vector<double> ramp{1, 2, 3, 10, 20, 30, 40, 50, 60};
    CHECK(n4m_params_set_double(params.get(), "window", 1.5) == N4M_OK);
    auto win = fit_with(ctx, id, params.get(), ramp, 1, 9, &axis);
    auto w = transform_with(ctx, win.get(), ramp, 1, 9);
    // Splice 4: bands 3 | 4, 5 -> shift 3 - 15 = -12. Splice 7: corrected band
    // 6 (18) | 7, 8 -> shift 18 - 45 = -27.
    CHECK((w == std::vector<double>{1, 2, 3, -2, 8, 18, 13, 23, 33}));
    // Taper: full correction at the splice, none at the far end.
    CHECK(n4m_params_set_double(params.get(), "window", 0.0) == N4M_OK);
    CHECK(n4m_params_set_bool(params.get(), "taper", 1) == N4M_OK);
    CHECK(n4m_params_set_enum(params.get(), "method", "multiplicative") == N4M_OK);
    CHECK(n4m_params_set_int(params.get(), "reference_segment", 1) == N4M_OK);
    auto taper = fit_with(ctx, id, params.get(), X, 1, 9, &axis);
    auto tp = transform_with(ctx, taper.get(), X, 1, 9);
    CHECK((tp == std::vector<double>{1, 1.5, 2, 2, 2, 2, 2, 5, 8}));
    // A zero level on the moved side has no factor: NaN for that segment.
    std::vector<double> zero{1, 1, 0, 2, 2, 2, 8, 8, 8};
    auto z = transform_with(ctx, taper.get(), zero, 1, 9);
    CHECK((std::isnan(z[0]) && std::isnan(z[2]) && z[3] == 2.0 && z[8] == 8.0));
    // The state is the axis; the import rebuilds the same correction.
    const auto bytes = export_bytes(ctx, taper.get());
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    EstimatorPtr replay(back, n4m_estimator_destroy);
    CHECK(transform_with(ctx, replay.get(), X, 1, 9) == tp);
    // Empty segments, unordered axes and a missing reference segment are refused.
    const double outside[] = {4.0, 10.0};
    CHECK(n4m_params_set_double_array(params.get(), "splices", outside, 2) == N4M_OK);
    fit_with(ctx, id, params.get(), X, 1, 9, &axis, N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_double_array(params.get(), "splices", splices, 2) == N4M_OK);
    std::vector<double> unordered{1, 2, 3, 4, 5, 5, 7, 8, 9};
    fit_with(ctx, id, params.get(), X, 1, 9, &unordered, N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_int(params.get(), "reference_segment", 3) == N4M_OK);
    fit_with(ctx, id, params.get(), X, 1, 9, &axis, N4M_ERR_INVALID_ARGUMENT);
}

// Spectral coordinate contract of the transformers that take the `axis` fit
// input: the fit result names the output coordinate of each column ("axis",
// with "axis_unit" when the unit changes) and the fit coordinates the state
// keeps ("fit_axis", "fit_axis_columns", with "fit_axis_unit" when the method
// requires one), and an N4ME import publishes the same entries.
std::vector<double> result_row(const n4m_method_result_t* r, const char* name) {
    const double* data = nullptr;
    int64_t rows = 0, cols = 0;
    CHECK(n4m_method_result_get_double_matrix(r, name, &data, &rows, &cols) == N4M_OK);
    CHECK(rows == 1);
    return {data, data + cols};
}

std::vector<int64_t> result_index(const n4m_method_result_t* r, const char* name) {
    const int64_t* data = nullptr;
    int64_t n = 0;
    CHECK(n4m_method_result_get_int64_vector(r, name, &data, &n) == N4M_OK);
    return {data, data + n};
}

bool has_string(const n4m_method_result_t* r, const char* name) {
    int64_t n = 0;
    return n4m_method_result_get_string_vector_size(r, name, &n) == N4M_OK;
}

std::string result_label(const n4m_method_result_t* r, const char* name) {
    int64_t n = 0;
    CHECK(n4m_method_result_get_string_vector_size(r, name, &n) == N4M_OK);
    CHECK(n == 1);
    const char* data = nullptr;
    int64_t bytes = 0;
    CHECK(n4m_method_result_get_string_vector_entry(r, name, 0, &data, &bytes) == N4M_OK);
    return {data, static_cast<std::size_t>(bytes)};
}

const n4m_method_result_t* fitted_result(const n4m_estimator_t* est) {
    const n4m_method_result_t* r = nullptr;
    CHECK(n4m_estimator_fit_result(est, &r) == N4M_OK);
    CHECK(r != nullptr);
    return r;
}

EstimatorPtr reimported(n4m_context_t* ctx, const n4m_estimator_t* est) {
    const auto bytes = export_bytes(ctx, est);
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    return EstimatorPtr(back, n4m_estimator_destroy);
}

// The coordinate entries of `a` and `b` are identical.
void same_coordinates(const n4m_method_result_t* a, const n4m_method_result_t* b,
                      bool output_axis) {
    CHECK(result_row(a, "fit_axis") == result_row(b, "fit_axis"));
    CHECK(result_index(a, "fit_axis_columns") == result_index(b, "fit_axis_columns"));
    if (output_axis) CHECK(result_row(a, "axis") == result_row(b, "axis"));
}

bool column_aligned(const char* id) {
    int32_t index = -1;
    CHECK(n4m_method_find(id, &index) == N4M_OK);
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    return (info.capabilities & N4M_CAP_COLUMN_ALIGNED) != 0;
}

// Declared calibration unit of the resampler and splice correction. The
// optional enum `axis_unit` (nm, um, cm-1, the labels of the axis unit
// conversion; unset means unspecified) is provenance only. Declared, the fit
// result names it as "fit_axis_unit" (and "axis_unit" for the resampler's
// output grid) after fit and after N4ME import, with values and coordinates
// unchanged. Unspecified, no unit is published (none is inferred) and N4ME
// omits the parameter, so the payload is the one a writer without the
// parameter produces: such bare states keep importing, as unspecified. A
// role pipeline recipe and its state must agree on the unit.
struct UnitCase {
    const char* id;
    std::vector<double> axis;
    std::vector<double> X;
    int64_t rows;
    int64_t cols;
    void (*setup)(n4m_params_t*);
    bool output_axis;      // publishes "axis" (and then "axis_unit")
    std::vector<double> fit_axis;
    std::vector<int64_t> fit_columns;
};

int64_t transform_width(const n4m_estimator_t* est) {
    int64_t cols = 0;
    CHECK(n4m_estimator_transform_cols(est, &cols) == N4M_OK);
    return cols;
}

std::vector<double> transform_rows(n4m_context_t* ctx, const n4m_estimator_t* est,
                                   std::vector<double>& X, int64_t rows, int64_t cols) {
    const int64_t width = transform_width(est);
    std::vector<double> out(static_cast<size_t>(rows * width), -1.0);
    auto V = view(X.data(), rows, cols);
    auto O = view(out.data(), rows, width);
    CHECK(n4m_estimator_transform(ctx, est, &V, &O) == N4M_OK);
    return out;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

void no_unit(const n4m_method_result_t* r) {
    CHECK(!has_string(r, "fit_axis_unit") && !has_string(r, "axis_unit"));
}

void declared_unit(const n4m_method_result_t* r, const UnitCase& c, const char* unit) {
    CHECK(result_label(r, "fit_axis_unit") == unit);
    if (c.output_axis) {
        CHECK(result_label(r, "axis_unit") == unit);
    } else {
        CHECK(!has_string(r, "axis_unit"));
    }
}

// Coordinates of a fit result: fit axis and its input columns as expected,
// and the output axis (when published) equal to `reference`'s.
void linked(const n4m_method_result_t* r, const UnitCase& c, const n4m_method_result_t* reference) {
    CHECK(result_row(r, "fit_axis") == c.fit_axis);
    CHECK(result_index(r, "fit_axis_columns") == c.fit_columns);
    same_coordinates(reference, r, c.output_axis);
    if (!c.output_axis) {
        const double* none = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(r, "axis", &none, &rows, &cols) != N4M_OK);
    }
}

EstimatorPtr imported(n4m_context_t* ctx, const std::vector<unsigned char>& bytes) {
    n4m_estimator_t* back = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &back) == N4M_OK);
    return EstimatorPtr(back, n4m_estimator_destroy);
}

ParamsPtr unit_params(n4m_context_t* ctx, const UnitCase& c, const char* unit) {
    auto params = method_params(ctx, c.id);
    c.setup(params.get());
    if (unit != nullptr) CHECK(n4m_params_set_enum(params.get(), "axis_unit", unit) == N4M_OK);
    return params;
}

// Role pipeline [c.id, ridge] whose recipe declares `recipe_unit` (nullptr:
// unset) importing `state` for its first step; returns the import status.
// The ridge state comes from fitting that recipe on the case's data.
n4m_status_t pipeline_import(n4m_context_t* ctx, const UnitCase& c, const char* recipe_unit,
                             const std::vector<unsigned char>& state) {
    auto params = unit_params(ctx, c, recipe_unit);
    auto ridge = method_params(ctx, "models.regularized.ridge");
    CHECK(n4m_params_set_bool(ridge.get(), "scale_x", 0) == N4M_OK);
    const char* ids[] = {c.id, "models.regularized.ridge"};
    const n4m_params_t* step_params[] = {params.get(), ridge.get()};
    n4m_role_pipeline_t* raw = nullptr;
    CHECK(n4m_role_pipeline_create(ctx, 2, ids, step_params, &raw) == N4M_OK);
    std::unique_ptr<n4m_role_pipeline_t, decltype(&n4m_role_pipeline_destroy)> pipeline(
        raw, n4m_role_pipeline_destroy);
    std::vector<double> X = c.X;
    std::vector<double> y(static_cast<size_t>(c.rows));
    for (size_t i = 0; i < y.size(); ++i) y[i] = static_cast<double>(i + 1);
    auto V = view(X.data(), c.rows, c.cols);
    auto Y = view(y.data(), c.rows, 1);
    n4m_fit_inputs_v1_t fit{};
    fit.struct_size = sizeof(fit);
    fit.X = &V;
    fit.Y = &Y;
    fit.axis = c.axis.data();
    fit.n_axis = static_cast<int64_t>(c.axis.size());
    CHECK(n4m_role_pipeline_fit(ctx, pipeline.get(), &fit) == N4M_OK);
    size_t size = 0, written = 0;
    CHECK(n4m_role_pipeline_export_state_size(ctx, pipeline.get(), 1, 0, &size) == N4M_OK);
    std::vector<unsigned char> terminal(size);
    CHECK(n4m_role_pipeline_export_state_to_buffer(ctx, pipeline.get(), 1, 0, terminal.data(), size,
                                                   &written) == N4M_OK);
    const void* states[] = {state.data(), terminal.data()};
    const size_t sizes[] = {state.size(), terminal.size()};
    return n4m_role_pipeline_import_states(ctx, pipeline.get(), 2, states, sizes);
}

void test_declared_axis_unit(n4m_context_t* ctx) {
    const std::vector<UnitCase> cases = {
        {"preprocessing.resampling.resampler",
         {4000.0, 4400.0, 5450.0, 6200.0},
         {3.0, 1.0, 6.0, 8.0, 2.0, 5.0, 7.0, 1.0},
         2, 4,
         [](n4m_params_t* p) {
             const double grid[] = {4050.0, 5000.0, 5900.0};
             CHECK(n4m_params_set_double_array(p, "target_wavelengths", grid, 3) == N4M_OK);
         },
         true,
         {4000.0, 4400.0, 5450.0, 6200.0},
         {0, 1, 2, 3}},
        // Crop: the state keeps input columns 1 and 2 only.
        {"preprocessing.resampling.resampler",
         {4000.0, 4400.0, 5450.0, 6200.0},
         {3.0, 1.0, 6.0, 8.0, 2.0, 5.0, 7.0, 1.0},
         2, 4,
         [](n4m_params_t* p) {
             const double grid[] = {4500.0, 5000.0};
             CHECK(n4m_params_set_double_array(p, "target_wavelengths", grid, 2) == N4M_OK);
             CHECK(n4m_params_set_bool(p, "use_crop", 1) == N4M_OK);
             CHECK(n4m_params_set_double(p, "crop_min", 4300.0) == N4M_OK);
             CHECK(n4m_params_set_double(p, "crop_max", 6000.0) == N4M_OK);
         },
         true,
         {4400.0, 5450.0},
         {1, 2}},
        {"preprocessing.signal_conversion.splice_correction",
         {1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0, 1006.0, 1007.0, 1008.0},
         {1, 1, 1, 2, 2, 2, 8, 8, 8, 1.5, 1.25, 1, 3, 2.5, 2, 9, 8, 7},
         2, 9,
         [](n4m_params_t* p) {
             const double splices[] = {1003.0, 1006.0};
             CHECK(n4m_params_set_double_array(p, "splices", splices, 2) == N4M_OK);
             CHECK(n4m_params_set_bool(p, "taper", 1) == N4M_OK);
         },
         false,
         {1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0, 1006.0, 1007.0, 1008.0},
         {0, 1, 2, 3, 4, 5, 6, 7, 8}},
    };
    for (const UnitCase& c : cases) {
        current_ = std::string("declared_axis_unit/") + c.id;
        int32_t index = -1;
        CHECK(n4m_method_find(c.id, &index) == N4M_OK);
        n4m_method_info_v1_t info{};
        info.struct_size = sizeof(info);
        CHECK(n4m_method_info_v1(index, &info) == N4M_OK);

        // Introspection: an optional enum with no published default, like seeds.
        int32_t slot = -1;
        for (int32_t k = 0; k < info.n_params; ++k) {
            n4m_param_info_v1_t pi{};
            pi.struct_size = sizeof(pi);
            CHECK(n4m_method_param_info_v1(index, k, &pi) == N4M_OK);
            if (std::strcmp(pi.name, "axis_unit") != 0) continue;
            slot = k;
            CHECK(pi.type == N4M_METHOD_PARAM_ENUM && pi.has_default == 1);
            CHECK(pi.default_length == 0 && pi.recorded == 0 && pi.n_choices == 4);
            CHECK(std::strcmp(pi.choices[0], "unspecified") == 0 &&
                  std::strcmp(pi.choices[1], "nm") == 0 && std::strcmp(pi.choices[2], "um") == 0 &&
                  std::strcmp(pi.choices[3], "cm-1") == 0);
            int64_t count = -1;
            CHECK(n4m_method_param_default_int(index, k, nullptr, 0, &count) == N4M_OK);
            CHECK(count == 0);
        }
        CHECK(slot >= 0);

        // Unset reads back as one value, `unspecified` (every binding reads
        // scalars that way): no unit after fit or import; N4ME omits it.
        auto bare_params = unit_params(ctx, c, nullptr);
        int64_t count = -1, value = -1;
        CHECK(n4m_params_get_int(bare_params.get(), "axis_unit", &value, 1, &count) == N4M_OK);
        CHECK(count == 1 && value == 0);
        std::vector<double> X = c.X;
        std::vector<double> axis = c.axis;
        auto bare = fit_with(ctx, c.id, bare_params.get(), X, c.rows, c.cols, &axis);
        const n4m_method_result_t* r0 = fitted_result(bare.get());
        no_unit(r0);
        linked(r0, c, r0);
        const std::vector<double> out0 = transform_rows(ctx, bare.get(), X, c.rows, c.cols);
        const auto bare_bytes = export_bytes(ctx, bare.get());
        const auto bare_slots = param_slots(bare_bytes);
        CHECK(find_slot(bare_slots, "axis_unit") == nullptr);
        CHECK(bare_slots.size() == static_cast<size_t>(info.n_params) - 1);
        auto bare_back = imported(ctx, bare_bytes);
        no_unit(fitted_result(bare_back.get()));
        linked(fitted_result(bare_back.get()), c, r0);
        CHECK(same_bits(transform_rows(ctx, bare_back.get(), X, c.rows, c.cols), out0));
        CHECK(export_bytes(ctx, bare_back.get()) == bare_bytes);

        // Labels outside the vocabulary, and other types, are refused.
        for (const char* bad : {"NM", "cm^-1", "cm-1 ", "", "wavenumber"})
            CHECK(n4m_params_set_enum(bare_params.get(), "axis_unit", bad) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(n4m_params_set_int(bare_params.get(), "axis_unit", 0) == N4M_ERR_INVALID_ARGUMENT);
        CHECK(n4m_params_get_int(bare_params.get(), "axis_unit", &value, 1, &count) == N4M_OK);
        CHECK(count == 1 && value == 0);

        // An explicit `unspecified` is the unset state: same result, same bytes.
        {
            auto explicit_params = unit_params(ctx, c, "unspecified");
            auto est = fit_with(ctx, c.id, explicit_params.get(), X, c.rows, c.cols, &axis);
            no_unit(fitted_result(est.get()));
            CHECK(export_bytes(ctx, est.get()) == bare_bytes);
            CHECK(pipeline_import(ctx, c, "unspecified", bare_bytes) == N4M_OK);
        }

        for (const char* unit : {"cm-1", "nm", "um"}) {
            current_ = std::string("declared_axis_unit/") + c.id + "/" + unit;
            auto params = unit_params(ctx, c, unit);
            auto est = fit_with(ctx, c.id, params.get(), X, c.rows, c.cols, &axis);
            const n4m_method_result_t* r = fitted_result(est.get());
            declared_unit(r, c, unit);
            linked(r, c, r0);
            // Provenance only: the transform is bit-identical to the unset fit.
            CHECK(same_bits(transform_rows(ctx, est.get(), X, c.rows, c.cols), out0));

            const auto bytes = export_bytes(ctx, est.get());
            const auto slots = param_slots(bytes);
            const ParamSlot* stored = find_slot(slots, "axis_unit");
            CHECK(stored != nullptr && stored->count == 1);
            const uint64_t choice = std::strcmp(unit, "nm") == 0 ? 1 : std::strcmp(unit, "um") == 0 ? 2 : 3;
            CHECK(get_le(bytes, stored->offset, 8) == choice);
            // Without the parameter, the payload is exactly the unset one.
            CHECK(without_param(bytes, "axis_unit") == bare_bytes);

            auto back = imported(ctx, bytes);
            const n4m_method_result_t* replay = fitted_result(back.get());
            declared_unit(replay, c, unit);
            linked(replay, c, r0);
            CHECK(same_bits(transform_rows(ctx, back.get(), X, c.rows, c.cols), out0));
            CHECK(export_bytes(ctx, back.get()) == bytes);

            // The recipe's unit and the state's must agree: a bare state
            // gets no unit from a recipe, nor a declared one loses it.
            CHECK(pipeline_import(ctx, c, unit, bytes) == N4M_OK);
            CHECK(pipeline_import(ctx, c, unit, bare_bytes) == N4M_ERR_INVALID_ARGUMENT);
            CHECK(std::strstr(n4m_context_last_error(ctx),
                              "parameter 'axis_unit' is 'unspecified' in the state") != nullptr);
            CHECK(pipeline_import(ctx, c, nullptr, bytes) == N4M_ERR_INVALID_ARGUMENT);
            CHECK(std::strstr(n4m_context_last_error(ctx), "but 'unspecified' in the recipe") !=
                  nullptr);
            const char* other = std::strcmp(unit, "nm") == 0 ? "cm-1" : "nm";
            CHECK(pipeline_import(ctx, c, other, bytes) == N4M_ERR_INVALID_ARGUMENT);
        }
        CHECK(pipeline_import(ctx, c, nullptr, bare_bytes) == N4M_OK);

        // Only the absent optional parameter may be missing from a payload.
        current_ = std::string("declared_axis_unit/") + c.id + "/omitted";
        n4m_estimator_t* raw = nullptr;
        const auto truncated = without_param(bare_bytes, "method");
        CHECK(n4m_estimator_import_from_buffer(ctx, truncated.data(), truncated.size(), &raw) ==
              N4M_ERR_CORRUPT_BUFFER);
        CHECK(raw == nullptr);
        CHECK(std::strstr(n4m_context_last_error(ctx), "N4ME payload omits parameter 'method'") !=
              nullptr);
    }

    // The manifest publishes the optional enum with a null default.
    current_ = "declared_axis_unit/manifest";
    size_t size = 0;
    CHECK(n4m_method_manifest_json(nullptr, 0, &size) == N4M_OK);
    std::string json(size, '\0');
    CHECK(n4m_method_manifest_json(json.data(), size, &size) == N4M_OK);
    for (const char* id : {"\"preprocessing.resampling.resampler\"",
                           "\"preprocessing.signal_conversion.splice_correction\""}) {
        const size_t at = json.find(id);
        CHECK(at != std::string::npos);
        const size_t next = json.find("\"method_id\":", at + 1);
        const std::string method = json.substr(at, next == std::string::npos ? std::string::npos : next - at);
        CHECK(method.find("{\"name\":\"axis_unit\",\"type\":\"enum\",\"required\":false,"
                          "\"default\":null") != std::string::npos);
        CHECK(method.find("\"choices\":[\"unspecified\",\"nm\",\"um\",\"cm-1\"]") !=
              std::string::npos);
    }
}

void test_spectral_coordinates(n4m_context_t* ctx) {
    current_ = "spectral_coordinates/resampler";
    {
        const char* id = "preprocessing.resampling.resampler";
        std::vector<double> axis{4000.0, 4400.0, 5450.0, 6200.0};
        std::vector<double> X{3.0, 1.0, 6.0, 8.0};
        const double grid[] = {4050.0, 5000.0, 5900.0};
        auto params = method_params(ctx, id);
        CHECK(n4m_params_set_double_array(params.get(), "target_wavelengths", grid, 3) == N4M_OK);
        auto est = fit_with(ctx, id, params.get(), X, 1, 4, &axis);
        const n4m_method_result_t* r = fitted_result(est.get());
        CHECK((result_row(r, "axis") == std::vector<double>{4050.0, 5000.0, 5900.0}));
        CHECK(result_row(r, "fit_axis") == axis);
        CHECK((result_index(r, "fit_axis_columns") == std::vector<int64_t>{0, 1, 2, 3}));
        // The resampler keeps the unit of its fit axis: no unit label.
        CHECK(!has_string(r, "axis_unit") && !has_string(r, "fit_axis_unit"));
        auto back = reimported(ctx, est.get());
        same_coordinates(r, fitted_result(back.get()), true);
        // Crop: the state keeps the source bands inside [4300, 6000] only.
        auto crop = method_params(ctx, id);
        const double inside[] = {4500.0, 5000.0};
        CHECK(n4m_params_set_double_array(crop.get(), "target_wavelengths", inside, 2) == N4M_OK);
        CHECK(n4m_params_set_bool(crop.get(), "use_crop", 1) == N4M_OK);
        CHECK(n4m_params_set_double(crop.get(), "crop_min", 4300.0) == N4M_OK);
        CHECK(n4m_params_set_double(crop.get(), "crop_max", 6000.0) == N4M_OK);
        auto cropped = fit_with(ctx, id, crop.get(), X, 1, 4, &axis);
        r = fitted_result(cropped.get());
        CHECK((result_row(r, "axis") == std::vector<double>{4500.0, 5000.0}));
        CHECK((result_row(r, "fit_axis") == std::vector<double>{4400.0, 5450.0}));
        CHECK((result_index(r, "fit_axis_columns") == std::vector<int64_t>{1, 2}));
        auto cropped_back = reimported(ctx, cropped.get());
        same_coordinates(r, fitted_result(cropped_back.get()), true);
        // Identity grid: the output axis is the post-crop source axis.
        auto pass = method_params(ctx, id);
        CHECK(n4m_params_set_bool(pass.get(), "use_crop", 1) == N4M_OK);
        CHECK(n4m_params_set_double(pass.get(), "crop_min", 4300.0) == N4M_OK);
        CHECK(n4m_params_set_double(pass.get(), "crop_max", 6000.0) == N4M_OK);
        auto identity = fit_with(ctx, id, pass.get(), X, 1, 4, &axis);
        r = fitted_result(identity.get());
        CHECK((result_row(r, "axis") == std::vector<double>{4400.0, 5450.0}));
        std::vector<double> kept(2, -1.0);
        auto V = view(X.data(), 1, 4);
        auto O = view(kept.data(), 1, 2);
        CHECK(n4m_estimator_transform(ctx, identity.get(), &V, &O) == N4M_OK);
        CHECK((kept == std::vector<double>{1.0, 6.0}));
        // A descending axis stays in the order of the input, also in the state.
        const std::vector<double> falling{6200.0, 5450.0, 4400.0, 4000.0};
        for (const auto* p : {params.get(), crop.get(), pass.get()}) {
            auto down = fit_with(ctx, id, p, X, 1, 4, &falling);
            r = fitted_result(down.get());
            const bool all = p == params.get();
            CHECK(result_row(r, "fit_axis") ==
                  (all ? falling : std::vector<double>{5450.0, 4400.0}));
            CHECK((result_index(r, "fit_axis_columns") ==
                   (all ? std::vector<int64_t>{0, 1, 2, 3} : std::vector<int64_t>{1, 2})));
            if (p == pass.get()) CHECK(result_row(r, "axis") == result_row(r, "fit_axis"));
            auto again = reimported(ctx, down.get());
            same_coordinates(r, fitted_result(again.get()), true);
            const int64_t width = static_cast<int64_t>(result_row(r, "axis").size());
            std::vector<double> before(3, -1.0), after(3, -1.0);
            auto first = view(before.data(), 1, width), second = view(after.data(), 1, width);
            CHECK(n4m_estimator_transform(ctx, down.get(), &V, &first) == N4M_OK);
            CHECK(n4m_estimator_transform(ctx, again.get(), &V, &second) == N4M_OK);
            CHECK(before == after);
        }
        const std::vector<double> mixed{6200.0, 4400.0, 5450.0, 4000.0};
        fit_with(ctx, id, params.get(), X, 1, 4, &mixed, N4M_ERR_INVALID_ARGUMENT);
        CHECK(std::strstr(n4m_context_last_error(ctx), "strictly decreasing") != nullptr);
    }

    current_ = "spectral_coordinates/axis_unit_conversion";
    {
        const char* id = "preprocessing.resampling.axis_unit_conversion";
        auto params = method_params(ctx, id);  // nm -> cm-1
        std::vector<double> axis{1000.0, 1250.0, 2500.0};
        std::vector<double> X{1.0, 2.0, 3.0};
        auto est = fit_with(ctx, id, params.get(), X, 1, 3, &axis);
        const n4m_method_result_t* r = fitted_result(est.get());
        CHECK((result_row(r, "axis") == std::vector<double>{4000.0, 8000.0, 10000.0}));
        CHECK(result_label(r, "axis_unit") == "cm-1");
        CHECK(result_row(r, "fit_axis") == axis);
        CHECK((result_index(r, "fit_axis_columns") == std::vector<int64_t>{0, 1, 2}));
        CHECK(result_label(r, "fit_axis_unit") == "nm");
        auto back = reimported(ctx, est.get());
        const n4m_method_result_t* replay = fitted_result(back.get());
        same_coordinates(r, replay, true);
        CHECK(result_label(replay, "axis_unit") == "cm-1");
        CHECK(result_label(replay, "fit_axis_unit") == "nm");
        CHECK((result_index(replay, "source_columns") == std::vector<int64_t>{2, 1, 0}));
        CHECK(!column_aligned(id));
    }

    current_ = "spectral_coordinates/splice_correction";
    {
        const char* id = "preprocessing.signal_conversion.splice_correction";
        std::vector<double> axis{1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<double> X{1, 1, 1, 2, 2, 2, 8, 8, 8};
        const double splices[] = {4.0, 7.0};
        auto params = method_params(ctx, id);
        CHECK(n4m_params_set_double_array(params.get(), "splices", splices, 2) == N4M_OK);
        auto est = fit_with(ctx, id, params.get(), X, 1, 9, &axis);
        const n4m_method_result_t* r = fitted_result(est.get());
        CHECK(result_row(r, "fit_axis") == axis);
        CHECK((result_index(r, "fit_axis_columns") ==
               std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
        // Column-aligned: no separate output axis.
        const double* none = nullptr;
        int64_t rows = 0, cols = 0;
        CHECK(n4m_method_result_get_double_matrix(r, "axis", &none, &rows, &cols) != N4M_OK);
        auto back = reimported(ctx, est.get());
        same_coordinates(r, fitted_result(back.get()), false);
    }

    // Which transformers of the spectral axis family keep each axis position.
    current_ = "spectral_coordinates/column_aligned";
    for (const char* id : {"preprocessing.signal_conversion.splice_correction",
                           "preprocessing.alignment.xcorr_align",
                           "preprocessing.alignment.icoshift_align",
                           "preprocessing.alignment.dtw_align",
                           "preprocessing.alignment.cow_align"}) {
        CHECK(column_aligned(id));
    }
    // New coordinates (resampling, unit conversion), fewer columns (crop) or
    // bin codes instead of spectral values (discretizers).
    for (const char* id : {"preprocessing.resampling.resampler",
                           "preprocessing.resampling.resample_transformer",
                           "preprocessing.resampling.axis_unit_conversion",
                           "preprocessing.resampling.crop",
                           "preprocessing.resampling.kbins_discretizer",
                           "preprocessing.resampling.range_discretizer"}) {
        CHECK(!column_aligned(id));
    }
}

// Feature 0 has edges 1, 3, 5; feature 1 is constant: one bin, its value twice.
void test_bin_edges(n4m_context_t* ctx) {
    current_ = "kbins_discretizer/bin_edges";
    const char* id = "preprocessing.resampling.kbins_discretizer";
    std::vector<double> X{1, 7, 5, 7, 2, 7};
    auto params = method_params(ctx, id);
    CHECK(n4m_params_set_int(params.get(), "n_bins", 2) == N4M_OK);
    CHECK(n4m_params_set_bool(params.get(), "return_centers", 1) == N4M_OK);
    auto est = fit_with(ctx, id, params.get(), X, 3, 2);
    auto back = reimported(ctx, est.get());
    for (const auto* fitted : {est.get(), back.get()}) {
        const double* edges = nullptr;
        int64_t rows = 0, cols = 0;
        const auto* r = fitted_result(fitted);
        CHECK(n4m_method_result_get_double_matrix(r, "bin_edges", &edges, &rows, &cols) == N4M_OK);
        CHECK(rows == 5 && cols == 1);
        CHECK((std::vector<double>(edges, edges + rows) == std::vector<double>{1, 3, 5, 7, 7}));
        CHECK((result_index(r, "bin_offsets") == std::vector<int64_t>{0, 2, 3}));
    }
}

void test_simple_scale_zero_range(n4m_context_t* ctx) {
    current_ = "simple_scale/zero_calibration_range";
    const double tiny = std::ldexp(1.0, -54);
    std::vector<double> train{2, 1, 0, 2, 5, tiny};
    std::vector<double> query{1, 3, 2 * tiny, 3, 9, -tiny};
    std::vector<double> expected{-1, 0.5, 2 * tiny, 1, 2, -tiny};
    const char* method = "preprocessing.scaling.simple_scale";
    auto estimator = fit_with(ctx, method, nullptr, train, 2, 3);
    CHECK(transform_with(ctx, estimator.get(), query, 2, 3) == expected);

    auto bytes = export_bytes(ctx, estimator.get());
    n4m_estimator_t* restored = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, bytes.data(), bytes.size(), &restored) == N4M_OK);
    EstimatorPtr imported(restored, n4m_estimator_destroy);
    CHECK(transform_with(ctx, imported.get(), query, 2, 3) == expected);
    CHECK(export_bytes(ctx, imported.get()) == bytes);
}

void test_row_l2_normalize(n4m_context_t* ctx) {
    current_ = "row_l2_normalize/scientific_contract";
    using Estimator = std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>;
    n4m_estimator_t* raw = nullptr;
    CHECK(n4m_estimator_create(ctx, "preprocessing.scaling.row_l2_normalize", nullptr, &raw)
          == N4M_OK);
    Estimator est(raw, n4m_estimator_destroy);
    double train[] = {9.0, -12.0};
    auto T = view(train, 1, 2);
    n4m_fit_inputs_v1_t fit{};
    fit.struct_size = sizeof(fit);
    fit.X = &T;
    CHECK(n4m_estimator_fit(ctx, est.get(), &fit) == N4M_OK);
    const auto state = export_bytes(ctx, est.get());
    const double max = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    std::vector<double> values{
        3, 4, 0, 0, -3, 4, 3e300, 4e300, 3e-300, 4e-300, max, max, tiny, tiny};
    const double u = 1.0 / std::sqrt(2.0);
    const std::vector<double> expected{0.6, 0.8, 0, 0, -0.6, 0.8, 0.6, 0.8, 0.6, 0.8, u, u, u, u};
    constexpr int64_t rows = 7;
    auto X = view(values.data(), rows, 2);
    std::vector<double> actual(values.size());
    auto O = view(actual.data(), rows, 2);
    CHECK(n4m_estimator_transform(ctx, est.get(), &X, &O) == N4M_OK);
    for (size_t i = 0; i < actual.size(); ++i) {
        CHECK(std::isfinite(actual[i]));
        CHECK(std::abs(actual[i] - expected[i]) < 4e-15);
    }
    // A row transformed alone gives exactly the corresponding batch result.
    for (int64_t row = 0; row < rows; ++row) {
        double one[2]{};
        auto R = view(values.data() + row * 2, 1, 2);
        auto Q = view(one, 1, 2);
        CHECK(n4m_estimator_transform(ctx, est.get(), &R, &Q) == N4M_OK);
        CHECK(one[0] == actual[static_cast<size_t>(row * 2)]);
        CHECK(one[1] == actual[static_cast<size_t>(row * 2 + 1)]);
    }
    // Padded/column-strided input and column-major padded output, no host copy.
    std::vector<double> padded(static_cast<size_t>(rows * 6), 99.0);
    std::vector<double> strided_out(static_cast<size_t>((rows + 1) * 2), 99.0);
    for (int64_t row = 0; row < rows; ++row) {
        padded[static_cast<size_t>(row * 6)] = values[static_cast<size_t>(row * 2)];
        padded[static_cast<size_t>(row * 6 + 2)] = values[static_cast<size_t>(row * 2 + 1)];
    }
    auto S = X;
    S.data = padded.data();
    S.row_stride = 6;
    S.col_stride = 2;
    auto D = O;
    D.data = strided_out.data();
    D.row_stride = 1;
    D.col_stride = rows + 1;
    CHECK(n4m_estimator_transform(ctx, est.get(), &S, &D) == N4M_OK);
    for (int64_t row = 0; row < rows; ++row) {
        CHECK(strided_out[static_cast<size_t>(row)] == actual[static_cast<size_t>(row * 2)]);
        CHECK(strided_out[static_cast<size_t>(rows + 1 + row)]
              == actual[static_cast<size_t>(row * 2 + 1)]);
    }
    CHECK(strided_out[static_cast<size_t>(rows)] == 99.0);
    CHECK(strided_out.back() == 99.0);
    n4m_estimator_t* imported = nullptr;
    CHECK(n4m_estimator_import_from_buffer(ctx, state.data(), state.size(), &imported) == N4M_OK);
    Estimator replay(imported, n4m_estimator_destroy);
    std::vector<double> replayed(values.size());
    auto R = view(replayed.data(), rows, 2);
    CHECK(n4m_estimator_transform(ctx, replay.get(), &X, &R) == N4M_OK);
    CHECK(replayed == actual);
    CHECK(export_bytes(ctx, replay.get()) == state);
    fit.X = &X;
    CHECK(n4m_estimator_fit(ctx, est.get(), &fit) == N4M_OK);
    CHECK(export_bytes(ctx, est.get()) == state);  // Fit retains width only.
    int32_t retains_rows = -1;
    CHECK(n4m_estimator_contains_training_rows(est.get(), &retains_rows) == N4M_OK);
    CHECK(retains_rows == 0);
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        double bad[] = {invalid, 1};
        auto B = view(bad, 1, 2);
        double result[2]{};
        auto Q = view(result, 1, 2);
        CHECK(n4m_estimator_transform(ctx, est.get(), &B, &Q) == N4M_ERR_INVALID_ARGUMENT);
        fit.X = &B;
        CHECK(n4m_estimator_fit(ctx, est.get(), &fit) == N4M_ERR_INVALID_ARGUMENT);
    }
}

namespace {

// n4m_params_output_columns against real fits, for every method of the manifest:
// its test parameters, then each choice of an enum or a flag, and other values of
// each number. A choice and a number together are fitted when they declare
// something that the choice did not declare yet. The declaration never contradicts
// a fit, and it refuses only what the fit refuses.
struct ColumnCounts {
    int exact = 0, at_most = 0, unknown = 0, refused = 0, fits = 0;
};

using SetParams = std::function<n4m_status_t(n4m_params_t*)>;

std::vector<SetParams> parameter_values(int32_t index, bool numbers) {
    std::vector<SetParams> out{[](n4m_params_t*) { return N4M_OK; }};
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t pi{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
        const char* name = pi.name;
        if (!numbers && pi.type == N4M_METHOD_PARAM_ENUM) {
            for (int32_t c = 0; c < pi.n_choices; ++c) {
                const char* choice = pi.choices[c];
                out.push_back([=](n4m_params_t* q) { return n4m_params_set_enum(q, name, choice); });
            }
        } else if (!numbers && pi.type == N4M_METHOD_PARAM_BOOL) {
            for (int32_t v : {0, 1})
                out.push_back([=](n4m_params_t* q) { return n4m_params_set_bool(q, name, v); });
        } else if (numbers && pi.type == N4M_METHOD_PARAM_INT) {
            for (int64_t v : {int64_t{0}, int64_t{1}, int64_t{3}, int64_t{5}, kCols, kCols + 2})
                out.push_back([=](n4m_params_t* q) { return n4m_params_set_int(q, name, v); });
        } else if (numbers && pi.type == N4M_METHOD_PARAM_DOUBLE) {
            for (double v : {0.0, 0.5, 3.0, 40.0})
                out.push_back([=](n4m_params_t* q) { return n4m_params_set_double(q, name, v); });
        }
    }
    return out;
}

// Repeats and iterations with a large default do not change a width.
void shorten_repeats(n4m_context_t* ctx, int32_t index, n4m_params_t* params) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    for (int32_t p = 0; p < info.n_params; ++p) {
        n4m_param_info_v1_t pi{};
        pi.struct_size = sizeof(pi);
        CHECK(n4m_method_param_info_v1(index, p, &pi) == N4M_OK);
        int64_t value = 0, count = 0;
        if (pi.type == N4M_METHOD_PARAM_INT && pi.default_length == 1 &&
            n4m_params_get_int(params, pi.name, &value, 1, &count) == N4M_OK && value >= 100 &&
            (n4m_params_set_int(params, pi.name, 20) != N4M_OK || n4m_params_validate(ctx, params) != N4M_OK))
            CHECK(n4m_params_set_int(params, pi.name, value) == N4M_OK);  // inactive
    }
}

void test_output_columns(n4m_context_t* ctx, Inputs& in, int32_t index, ColumnCounts& counts) {
    n4m_method_info_v1_t info{};
    info.struct_size = sizeof(info);
    CHECK(n4m_method_info_v1(index, &info) == N4M_OK);
    current_ = std::string(info.method_id) + " output columns";
    const auto choices = parameter_values(index, false), numbers = parameter_values(index, true);
    std::set<std::pair<int32_t, int64_t>> seen;
    for (size_t c = 0; c < choices.size() * numbers.size(); ++c) {
        if (c % numbers.size() == 0) seen.clear();
        n4m_params_t* raw = nullptr;
        CHECK(n4m_params_create(ctx, index, &raw) == N4M_OK);
        std::unique_ptr<n4m_params_t, void (*)(n4m_params_t*)> params(raw, n4m_params_destroy);
        if (info.kind == N4M_METHOD_ESTIMATOR) fill_required(index, raw);
        if (choices[c / numbers.size()](raw) != N4M_OK || numbers[c % numbers.size()](raw) != N4M_OK ||
            n4m_params_validate(ctx, raw) != N4M_OK) {
            CHECK(c != 0 || info.kind != N4M_METHOD_ESTIMATOR);
            continue;
        }
        shorten_repeats(ctx, index, raw);
        int32_t form = -1;
        int64_t declared = -1;
        const auto told = n4m_params_output_columns(ctx, raw, kCols, &form, &declared);
        const std::string why = told == N4M_OK ? "" : n4m_context_last_error(ctx);
        if (c == 0) {
            CHECK(told == N4M_OK);
            ++(form == N4M_COLUMNS_EXACT     ? counts.exact
               : form == N4M_COLUMNS_AT_MOST ? counts.at_most
                                             : counts.unknown);
            const bool rows_only = (info.roles & (N4M_ROLE_AUGMENTER | N4M_ROLE_SPLITTER |
                                                  N4M_ROLE_SAMPLE_FILTER)) != 0;
            CHECK(!rows_only || (form == N4M_COLUMNS_EXACT && declared == kCols));
            CHECK((info.capabilities & N4M_CAP_COLUMN_ALIGNED) == 0 ||
                  (form == N4M_COLUMNS_EXACT && declared == kCols));
        }
        if ((told == N4M_OK && form == N4M_COLUMNS_UNKNOWN) || info.kind != N4M_METHOD_ESTIMATOR ||
            (info.roles & N4M_ROLE_SAMPLE_FILTER) != 0)
            continue;
        const bool is_new = seen.insert({told == N4M_OK ? form : -1, declared}).second;
        if (!is_new && c >= numbers.size() && c % numbers.size() != 0) continue;
        // The second fit has fewer rows than columns, the third one an X with few
        // distinct values, a constant column and a repeated one.
        for (int variant = 0; variant < 3; ++variant) {
            const int64_t rows = variant == 1 ? 8 : kTrain;
            n4m_fit_inputs_v1_t inputs = in.for_method(info);
            n4m_matrix_view_t X = *inputs.X, Y{}, target{};
            std::vector<double> coarse;
            if (variant == 2) {
                const auto* x = static_cast<const double*>(X.data);
                for (int64_t i = 0; i < rows; ++i)
                    for (int64_t j = 0; j < kCols; ++j)
                        coarse.push_back(j == 3 ? 1.0
                                                : std::round(x[i * X.row_stride + (j == 5 ? 0 : j) * X.col_stride]));
                X = view(coarse.data(), rows, kCols);
            }
            X.rows = rows;
            inputs.X = &X;
            if (inputs.Y != nullptr) {
                Y = *inputs.Y;
                Y.rows = rows;
                inputs.Y = &Y;
            }
            if (inputs.X_target != nullptr) {
                target = *inputs.X_target;
                target.rows = rows;
                inputs.X_target = &target;
            }
            if (inputs.labels != nullptr) inputs.n_labels = rows;
            n4m_estimator_t* fitted = nullptr;
            CHECK(n4m_estimator_create(ctx, info.method_id, raw, &fitted) == N4M_OK);
            std::unique_ptr<n4m_estimator_t, void (*)(n4m_estimator_t*)> est(fitted,
                                                                             n4m_estimator_destroy);
            ++counts.fits;
            const auto status = n4m_estimator_fit(ctx, fitted, &inputs);
            if (told != N4M_OK) {
                counts.refused += variant == 0 ? 1 : 0;
                if (status == N4M_OK) throw std::runtime_error("refuses a valid fit: " + why + " @" + current_);
            }
            if (status != N4M_OK || told != N4M_OK) continue;
            int64_t width = -1;
            CHECK(n4m_estimator_transform_cols(fitted, &width) == N4M_OK);
            if (form == N4M_COLUMNS_EXACT ? width != declared : width > declared) {
                throw std::runtime_error("declares " + std::to_string(declared) + ", gives " +
                                         std::to_string(width) + " @" + current_ + " case " +
                                         std::to_string(c));
            }
        }
    }
}

void test_output_columns_arguments(n4m_context_t* ctx) {
    current_ = "output columns arguments";
    int32_t index = -1, form = -1;
    int64_t n = -1;
    CHECK(n4m_method_find("models.pls.pls_regression", &index) == N4M_OK);
    n4m_params_t* params = nullptr;
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "n_components", 50) == N4M_OK);
    CHECK(n4m_params_output_columns(ctx, params, 80, &form, &n) == N4M_OK);
    CHECK(form == N4M_COLUMNS_EXACT && n == 50);
    CHECK(n4m_params_output_columns(ctx, params, 20, &form, &n) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(form == N4M_COLUMNS_UNKNOWN && n == 0);
    CHECK(std::string(n4m_context_last_error(ctx)) == "n_components upper bound is 20; got 50");
    CHECK(n4m_params_output_columns(ctx, params, 0, &form, &n) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_output_columns(nullptr, params, 80, &form, &n) == N4M_ERR_NULL_POINTER);
    CHECK(n4m_params_output_columns(ctx, nullptr, 80, &form, &n) == N4M_ERR_NULL_POINTER);
    CHECK(n4m_params_output_columns(ctx, params, 80, nullptr, &n) == N4M_ERR_NULL_POINTER);
    n4m_params_destroy(params);

    // The feature map of Koopman PLS gives the bound: three columns, or six powers of them.
    CHECK(n4m_method_find("models.specialized.koopman_pls", &index) == N4M_OK);
    CHECK(n4m_params_create(ctx, index, &params) == N4M_OK);
    CHECK(n4m_params_set_int(params, "n_components", 5) == N4M_OK);
    CHECK(n4m_params_set_enum(params, "feature_map", "identity") == N4M_OK);
    CHECK(n4m_params_output_columns(ctx, params, 3, &form, &n) == N4M_ERR_INVALID_ARGUMENT);
    CHECK(n4m_params_set_enum(params, "feature_map", "polynomial") == N4M_OK);
    CHECK(n4m_params_set_int(params, "degree", 2) == N4M_OK);
    CHECK(n4m_params_output_columns(ctx, params, 3, &form, &n) == N4M_OK);
    CHECK(form == N4M_COLUMNS_EXACT && n == 5);
    n4m_params_destroy(params);
}

}  // namespace

int main() {
    n4m_context_t* ctx = nullptr;
    if (n4m_context_create(&ctx) != N4M_OK) return 1;
    int failures = 0;
    int checked = 0;
    auto run = [&](auto&& fn) {
        try {
            fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL %s (%s)\n", e.what(), n4m_context_last_error(ctx));
            ++failures;
        }
    };
    Inputs in;
    run([&] { test_introspection_and_params(ctx); });
    run([&] { test_standard_scale_ddof(ctx); });
    run([&] {
        test_bin_edges(ctx);
        test_simple_scale_zero_range(ctx);
        test_row_l2_normalize(ctx);
        test_spectral_conversions(ctx);
        test_preset_n4me_round_trip(ctx);
        test_splice_correction(ctx);
        test_spectral_coordinates(ctx);
        test_declared_axis_unit(ctx);
    });
    run([&] {
        test_snv_parameter_domain(ctx);
    });
    run([&] { test_pls_fit_simple_equivalence(ctx, in); });
    run([&] { test_in_sample_equivalence(ctx, in); });
    run([&] { test_aom_in_sample(ctx, in); });
    run([&] { test_aom_fit_diagnostics(ctx, in); });
    run([&] { test_aom_pls_da(ctx, in); });
    run([&] { test_aom_ridge_classifier(ctx, in); });
    run([&] { test_koopman_pls(ctx); });
    run([&] { test_null_context_refused(ctx, in); });
    run([&] { test_refit_and_input_lengths(ctx, in); });
    run([&] { test_input_views(ctx, in); });
    run([&] { test_selectors_refuse_constant_inner_fold(ctx, in); });
    run([&] { test_param_descriptors(); });
    run([&] { test_exploration_distances(ctx); });
    run([&] { test_procedure_activity(ctx, in); });
    run([&] { test_resolved_params_round_trip(ctx, in); });
    run([&] { test_bounded_parameters(ctx, in); });
    run([&] { test_x_outlier_payload(ctx, in); });
    run([&] { test_mb_pls_role_is_canonical(ctx); });
    run([&] { test_mb_pls_roles_scale_the_responses(ctx); });
    run([&] { test_kernel_pls_saturated_sigmoid(ctx); });
    run([&] { test_kernel_pls_rosipal_trejo(ctx); });
    for (int64_t value :
         {int64_t{2147483648}, int64_t{4294967296}, std::numeric_limits<int64_t>::max()}) {
        run([&] {
            test_raw_i32_case(ctx, "preprocessing.scatter.snv", "ddof", value, false);
        });
        run([&] {
            test_raw_i32_case(ctx, "selection.vip_spa", "m_min", value, true);
        });
        run([&] {
            test_raw_i32_case(ctx, "models.regularized.robust_pls", "max_irls_iter", value, true);
        });
    }
    run([&] {
        test_raw_i32_public_upper_and_wide_seed(ctx);
    });
    for (int64_t value :
         {int64_t{-2147483649LL}, std::numeric_limits<int64_t>::min(), int64_t{2147483648}})
        run([&] {
            test_raw_i32_failed_refit(ctx, in, value);
        });

    int32_t count = 0;
    n4m_method_count(&count);
    for (int32_t i = 0; i < count; ++i) {
        run([&] { conformance(ctx, in, i); });
        ++checked;
    }
    run([&] { test_output_columns_arguments(ctx); });
    ColumnCounts columns;
    for (int32_t i = 0; i < count; ++i) run([&] { test_output_columns(ctx, in, i, columns); });
    std::printf("output columns: %d methods exact, %d at most, %d unknown; %d fits, %d settings refused\n",
                columns.exact, columns.at_most, columns.unknown, columns.fits, columns.refused);
    if (columns.refused == 0) ++failures;
    n4m_context_destroy(ctx);
    if (recorded_refusals == 0) ++failures;
    std::printf("n4m_estimator_tests: %d methods, %d recorded-parameter mutations refused, "
                "%d failures\n",
                checked, recorded_refusals, failures);
    return failures == 0 ? 0 : 1;
}
