// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// extern "C" wrappers for the live fitted-model implementation.

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "n4m/n4m.h"
#include "n4m/n4m_version.h"

#include "core/common/context.hpp"
#include "core/method_result.hpp"
#include "core/model.hpp"

namespace {

inline ::n4m::core::Context* as_core(n4m_context_t* ctx) noexcept {
    return static_cast<::n4m::core::Context*>(ctx);
}

inline const ::n4m::core::Model* as_core(const n4m_model_t* model) noexcept {
    return static_cast<const ::n4m::core::Model*>(model);
}

inline const ::n4m::core::Array* as_core(const n4m_array_t* arr) noexcept {
    return static_cast<const ::n4m::core::Array*>(arr);
}

void set_error(n4m_context_t* ctx, const char* message) noexcept {
    if (ctx != nullptr) {
        as_core(ctx)->set_error(message);
    }
}

[[nodiscard]] bool add_checked(std::size_t& total, std::size_t add) noexcept {
    if (add > std::numeric_limits<std::size_t>::max() - total) {
        return false;
    }
    total += add;
    return true;
}

[[nodiscard]] bool add_vector_size(std::size_t& total, const std::vector<double>& values) noexcept {
    if (!add_checked(total, sizeof(std::uint64_t))) {
        return false;
    }
    if (values.size() > (std::numeric_limits<std::size_t>::max() - total) / sizeof(double)) {
        return false;
    }
    total += values.size() * sizeof(double);
    return true;
}

constexpr std::size_t kPipelineV2Bytes =
    11U * sizeof(std::uint32_t) + 5U * sizeof(double);

[[nodiscard]] bool supported_model_format(std::uint32_t format) noexcept {
    return format == N4M_SERIALIZATION_FORMAT_VERSION_V1 ||
           format == N4M_SERIALIZATION_FORMAT_VERSION_V2 ||
           format == N4M_SERIALIZATION_FORMAT_VERSION_V3;
}

// Format 3 for a model that records its component resolution, else the
// byte-stable format 1 (no pipeline) or 2 (pipeline).
[[nodiscard]] std::uint32_t serialized_format(
    const ::n4m::core::Model& model) noexcept {
    if (!model.component_resolution.empty()) {
        return N4M_SERIALIZATION_FORMAT_VERSION_V3;
    }
    return model.has_snv_savgol_pipeline
        ? N4M_SERIALIZATION_FORMAT_VERSION_V2
        : N4M_SERIALIZATION_FORMAT_VERSION_V1;
}

[[nodiscard]] bool valid_savgol_smooth_config(
    std::int32_t window,
    std::int32_t poly_degree) noexcept {
    return window >= 3 && window <= 501 && (window % 2) == 1 &&
           poly_degree >= 0 && poly_degree < window;
}

[[nodiscard]] bool valid_pipeline_model_state(
    const ::n4m::core::Model& model) noexcept {
    return !model.has_snv_savgol_pipeline ||
           (model.algorithm == N4M_ALGO_PLS_REGRESSION &&
            model.pipeline.fitted() &&
            valid_savgol_smooth_config(
                model.pipeline_savgol_window,
                model.pipeline_savgol_poly_degree) &&
            model.pipeline_savgol_window <= model.n_features);
}

[[nodiscard]] bool checked_product(std::uint64_t a,
                                   std::uint64_t b,
                                   std::uint64_t& out) noexcept {
    if (a != 0U && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool output_element_count(std::int64_t rows,
                                        std::int64_t cols,
                                        std::size_t& out) noexcept {
    out = 0;
    if (rows < 0 || cols < 0) {
        return false;
    }
    const auto urows = static_cast<std::uint64_t>(rows);
    const auto ucols = static_cast<std::uint64_t>(cols);
    std::uint64_t product = 0;
    if (!checked_product(urows, ucols, product) ||
        product > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }
    out = static_cast<std::size_t>(product);
    return true;
}

[[nodiscard]] bool serialized_size(const ::n4m::core::Model& model,
                                   std::size_t& out) noexcept {
    if (!valid_pipeline_model_state(model)) return false;
    std::size_t total = 0;
    if (!add_checked(total, 4U)) return false;                         // magic
    if (!add_checked(total, 4U * sizeof(std::uint32_t))) return false;  // format + ABI triple
    if (!add_checked(total, 3U * sizeof(std::uint32_t))) return false;  // enums
    if (!add_checked(total, 4U * sizeof(std::uint64_t))) return false;  // dimensions
    if (!add_checked(total, 5U * sizeof(std::uint32_t))) return false;  // flags
    if (!add_checked(total, sizeof(double))) return false;              // tol
    if (!add_checked(total, sizeof(std::uint32_t))) return false;       // max_iter

    if (!add_vector_size(total, model.x_mean)) return false;
    if (!add_vector_size(total, model.x_scale)) return false;
    if (!add_vector_size(total, model.y_mean)) return false;
    if (!add_vector_size(total, model.y_scale)) return false;
    if (!add_vector_size(total, model.coefficients)) return false;
    if (!add_vector_size(total, model.weights_w)) return false;
    if (!add_vector_size(total, model.loadings_p)) return false;
    if (!add_vector_size(total, model.y_loadings_q)) return false;
    if (!add_vector_size(total, model.rotations_r)) return false;
    if (!add_vector_size(total, model.scores_t)) return false;
    if (!add_vector_size(total, model.y_scores_u)) return false;
    if (serialized_format(model) == N4M_SERIALIZATION_FORMAT_VERSION_V3) {
        if (model.component_resolution.size() != 1U ||
            model.unresolved_components.size() !=
                static_cast<std::size_t>(model.n_components)) return false;
        if (!add_vector_size(total, model.component_resolution)) return false;
        if (!add_vector_size(total, model.unresolved_components)) return false;
        if (!add_checked(total, sizeof(std::uint32_t))) return false;  // pipeline flag
    }
    if (model.has_snv_savgol_pipeline &&
        !add_checked(total, kPipelineV2Bytes)) return false;
    if (!add_checked(total, sizeof(std::uint64_t))) return false;       // checksum
    out = total;
    return true;
}

[[nodiscard]] std::uint64_t fnv1a64(const unsigned char* data, std::size_t size) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(data[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

struct Writer {
    unsigned char* data;
    std::size_t capacity;
    std::size_t pos{0};
    bool ok{true};

    void bytes(const void* src, std::size_t n) noexcept {
        if (!ok || n > capacity - pos) {
            ok = false;
            return;
        }
        std::memcpy(data + pos, src, n);
        pos += n;
    }

    void u32(std::uint32_t value) noexcept {
        unsigned char b[4] = {
            static_cast<unsigned char>(value & 0xffU),
            static_cast<unsigned char>((value >> 8U) & 0xffU),
            static_cast<unsigned char>((value >> 16U) & 0xffU),
            static_cast<unsigned char>((value >> 24U) & 0xffU),
        };
        bytes(b, sizeof(b));
    }

    void u64(std::uint64_t value) noexcept {
        unsigned char b[8] = {};
        for (std::size_t i = 0; i < sizeof(b); ++i) {
            b[i] = static_cast<unsigned char>((value >> (8U * i)) & 0xffU);
        }
        bytes(b, sizeof(b));
    }

    void f64(double value) noexcept {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        u64(bits);
    }
};

[[nodiscard]] std::uint64_t decode_u64_le(const unsigned char* data) noexcept {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(std::uint64_t); ++i) {
        value |= static_cast<std::uint64_t>(data[i]) << (8U * i);
    }
    return value;
}

struct Reader {
    const unsigned char* data;
    std::size_t size;
    std::size_t pos{0};

    [[nodiscard]] bool bytes(void* dst, std::size_t n) noexcept {
        if (n > size - pos) {
            return false;
        }
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    [[nodiscard]] bool u32(std::uint32_t& out) noexcept {
        unsigned char b[4] = {};
        if (!bytes(b, sizeof(b))) {
            return false;
        }
        out = static_cast<std::uint32_t>(b[0]) |
              (static_cast<std::uint32_t>(b[1]) << 8U) |
              (static_cast<std::uint32_t>(b[2]) << 16U) |
              (static_cast<std::uint32_t>(b[3]) << 24U);
        return true;
    }

    [[nodiscard]] bool u64(std::uint64_t& out) noexcept {
        unsigned char b[8] = {};
        if (!bytes(b, sizeof(b))) {
            return false;
        }
        out = decode_u64_le(b);
        return true;
    }

    [[nodiscard]] bool f64(double& out) noexcept {
        std::uint64_t bits = 0;
        if (!u64(bits)) {
            return false;
        }
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
};

void write_vector(Writer& w, const std::vector<double>& values) noexcept {
    w.u64(static_cast<std::uint64_t>(values.size()));
    for (double value : values) {
        w.f64(value);
    }
}

[[nodiscard]] bool read_vector(Reader& r,
                               std::uint64_t expected,
                               std::vector<double>& out) {
    std::uint64_t count = 0;
    if (!r.u64(count) || count != expected) {
        return false;
    }
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(count);
    // Bound allocation by the actual encoded bytes, not declared dimensions.
    if (n > (r.size - r.pos) / sizeof(double)) {
        return false;
    }
    out.clear();
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!r.f64(out[i])) {
            return false;
        }
    }
    return true;
}

// Format-3 component-resolution section: one finite resolution >= +0, then
// one flag (+0 or 1) per component, then the u32 pipeline-presence flag.
// With null outputs it only validates (allocation-free inspection).
[[nodiscard]] bool read_resolution_v3(Reader& r,
                                      std::uint64_t n_components,
                                      std::vector<double>* resolution,
                                      std::vector<double>* unresolved,
                                      bool& pipeline_present) {
    pipeline_present = false;
    std::uint64_t count = 0;
    double value = 0.0;
    if (!r.u64(count) || count != 1U || !r.f64(value) || !std::isfinite(value) ||
        !(value >= 0.0) || std::signbit(value)) {
        return false;
    }
    if (resolution != nullptr) {
        resolution->assign(1, value);
    }
    if (!r.u64(count) || count != n_components ||
        count > (r.size - r.pos) / sizeof(double)) {
        return false;
    }
    if (unresolved != nullptr) {
        unresolved->clear();
        unresolved->reserve(static_cast<std::size_t>(count));
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        if (!r.f64(value) || !(value == 1.0 || (value == 0.0 && !std::signbit(value)))) {
            return false;
        }
        if (unresolved != nullptr) {
            unresolved->push_back(value);
        }
    }
    std::uint32_t flag = 0;
    if (!r.u32(flag) || (flag != 0U && flag != 1U)) {
        return false;
    }
    pipeline_present = flag == 1U;
    return true;
}

struct PipelineV2 {
    bool present{false};
    std::uint32_t semantic_profile{0};
    std::int32_t snv_axis{0};
    bool snv_with_mean{false};
    bool snv_with_std{false};
    std::int32_t snv_ddof{0};
    std::int32_t window{0};
    std::int32_t poly_degree{0};
    std::int32_t derivative{0};
    double delta{0.0};
    n4m_pp_savgol_mode_t mode{N4M_PP_SAVGOL_MIRROR};
    double cval{0.0};
    std::uint64_t fingerprint{0};
};

void write_pipeline_v2(Writer& w, const ::n4m::core::Model& model) noexcept {
    w.u32(2U);  // exact operator count
    w.u32(static_cast<std::uint32_t>(N4M_OP_SNV));
    w.u32(0U);  // SNV has no parameters
    w.u32(static_cast<std::uint32_t>(N4M_OP_SAVGOL_SMOOTH));
    w.u32(4U);  // canonical window, polynomial, derivative, delta
    w.f64(static_cast<double>(model.pipeline_savgol_window));
    w.f64(static_cast<double>(model.pipeline_savgol_poly_degree));
    w.f64(0.0);
    w.f64(1.0);
    w.u32(N4M_PIPELINE_SEMANTIC_PROFILE_NIRS4ALL_SNV_SAVGOL_V1);
    w.u32(1U);  // SNV axis=1 (row-wise)
    w.u32(1U);  // SNV with_mean=true
    w.u32(1U);  // SNV with_std=true
    w.u32(0U);  // SNV ddof=0
    w.u32(static_cast<std::uint32_t>(N4M_PP_SAVGOL_INTERP));
    w.f64(0.0);  // canonical cval (inactive for interp)
}

[[nodiscard]] bool read_pipeline_v2(
    Reader& r,
    std::uint32_t algorithm,
    std::uint64_t n_features,
    PipelineV2& out) noexcept {
    out = {};
    std::uint32_t count = 0;
    std::uint32_t first_kind = 0;
    std::uint32_t first_params = 0;
    std::uint32_t second_kind = 0;
    std::uint32_t second_params = 0;
    double window = 0.0;
    double poly_degree = 0.0;
    double derivative = 0.0;
    double delta = 0.0;
    std::uint32_t semantic_profile = 0;
    std::uint32_t snv_axis = 0;
    std::uint32_t snv_with_mean = 0;
    std::uint32_t snv_with_std = 0;
    std::uint32_t snv_ddof = 0;
    std::uint32_t savgol_mode = 0;
    double savgol_cval = 0.0;
    const std::size_t canonical_begin = r.pos;
    if (!r.u32(count) || !r.u32(first_kind) || !r.u32(first_params) ||
        !r.u32(second_kind) || !r.u32(second_params) || !r.f64(window) ||
        !r.f64(poly_degree) || !r.f64(derivative) || !r.f64(delta) ||
        !r.u32(semantic_profile) || !r.u32(snv_axis) ||
        !r.u32(snv_with_mean) || !r.u32(snv_with_std) ||
        !r.u32(snv_ddof) || !r.u32(savgol_mode) || !r.f64(savgol_cval)) {
        return false;
    }
    if (count != 2U ||
        first_kind != static_cast<std::uint32_t>(N4M_OP_SNV) ||
        first_params != 0U ||
        second_kind != static_cast<std::uint32_t>(N4M_OP_SAVGOL_SMOOTH) ||
        second_params != 4U || algorithm != N4M_ALGO_PLS_REGRESSION ||
        !std::isfinite(window) || !std::isfinite(poly_degree) ||
        window != std::round(window) || poly_degree != std::round(poly_degree) ||
        std::signbit(window) || std::signbit(poly_degree) ||
        window < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
        window > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        poly_degree < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
        poly_degree > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        derivative != 0.0 || std::signbit(derivative) || delta != 1.0 ||
        semantic_profile != N4M_PIPELINE_SEMANTIC_PROFILE_NIRS4ALL_SNV_SAVGOL_V1 ||
        snv_axis != 1U || snv_with_mean != 1U || snv_with_std != 1U ||
        snv_ddof != 0U || savgol_mode != static_cast<std::uint32_t>(N4M_PP_SAVGOL_INTERP) ||
        savgol_cval != 0.0 || std::signbit(savgol_cval)) {
        return false;
    }
    const auto integer_window = static_cast<std::int32_t>(window);
    const auto integer_poly_degree = static_cast<std::int32_t>(poly_degree);
    if (!valid_savgol_smooth_config(integer_window, integer_poly_degree) ||
        static_cast<std::uint64_t>(integer_window) > n_features) {
        return false;
    }
    out.present = true;
    out.semantic_profile = semantic_profile;
    out.snv_axis = 1;
    out.snv_with_mean = true;
    out.snv_with_std = true;
    out.snv_ddof = 0;
    out.window = integer_window;
    out.poly_degree = integer_poly_degree;
    out.derivative = 0;
    out.delta = 1.0;
    out.mode = N4M_PP_SAVGOL_INTERP;
    out.cval = 0.0;
    out.fingerprint = fnv1a64(
        r.data + canonical_begin, r.pos - canonical_begin);
    return true;
}

[[nodiscard]] bool write_model_to_buffer(const ::n4m::core::Model& model,
                                         void* buffer,
                                         std::size_t buffer_size,
                                         std::size_t& written) noexcept {
    auto* out = static_cast<unsigned char*>(buffer);
    Writer w{out, buffer_size};
    w.bytes(N4M_SERIALIZATION_MAGIC, 4);
    const std::uint32_t format = serialized_format(model);
    w.u32(format);
    w.u32(N4M_ABI_VERSION_MAJOR);
    w.u32(N4M_ABI_VERSION_MINOR);
    w.u32(N4M_ABI_VERSION_PATCH);

    w.u32(static_cast<std::uint32_t>(model.algorithm));
    w.u32(static_cast<std::uint32_t>(model.solver));
    w.u32(static_cast<std::uint32_t>(model.deflation));
    w.u64(static_cast<std::uint64_t>(model.n_samples));
    w.u64(static_cast<std::uint64_t>(model.n_features));
    w.u64(static_cast<std::uint64_t>(model.n_targets));
    w.u64(static_cast<std::uint64_t>(model.n_components));
    w.u32(static_cast<std::uint32_t>(model.center_x));
    w.u32(static_cast<std::uint32_t>(model.scale_x));
    w.u32(static_cast<std::uint32_t>(model.center_y));
    w.u32(static_cast<std::uint32_t>(model.scale_y));
    w.u32(static_cast<std::uint32_t>(model.store_scores));
    w.f64(model.tol);
    w.u32(static_cast<std::uint32_t>(model.max_iter));

    write_vector(w, model.x_mean);
    write_vector(w, model.x_scale);
    write_vector(w, model.y_mean);
    write_vector(w, model.y_scale);
    write_vector(w, model.coefficients);
    write_vector(w, model.weights_w);
    write_vector(w, model.loadings_p);
    write_vector(w, model.y_loadings_q);
    write_vector(w, model.rotations_r);
    write_vector(w, model.scores_t);
    write_vector(w, model.y_scores_u);
    if (format == N4M_SERIALIZATION_FORMAT_VERSION_V3) {
        write_vector(w, model.component_resolution);
        write_vector(w, model.unresolved_components);
        w.u32(model.has_snv_savgol_pipeline ? 1U : 0U);
    }
    if (model.has_snv_savgol_pipeline) {
        write_pipeline_v2(w, model);
    }
    if (!w.ok || w.pos + sizeof(std::uint64_t) > buffer_size) {
        return false;
    }
    const std::uint64_t checksum = fnv1a64(out, w.pos);
    w.u64(checksum);
    if (!w.ok) {
        return false;
    }
    written = w.pos;
    return true;
}

[[nodiscard]] n4m_status_t inspect_header(const void* buffer,
                                          std::size_t buffer_size,
                                          std::uint32_t& format_version,
                                          std::uint32_t& abi_major,
                                          std::uint32_t& abi_minor,
                                          std::uint32_t& abi_patch) noexcept {
    format_version = 0;
    abi_major = 0;
    abi_minor = 0;
    abi_patch = 0;
    if (buffer == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    if (buffer_size < 20U) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    auto* data = static_cast<const unsigned char*>(buffer);
    if (std::memcmp(data, N4M_SERIALIZATION_MAGIC, 4U) != 0) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    Reader r{data + 4U, buffer_size - 4U};
    return (r.u32(format_version) &&
            r.u32(abi_major) &&
            r.u32(abi_minor) &&
            r.u32(abi_patch)) ? N4M_OK : N4M_ERR_CORRUPT_BUFFER;
}

[[nodiscard]] bool valid_flag(std::uint32_t value) noexcept {
    return value == 0U || value == 1U;
}

struct SerializedModelMetadata {
    std::uint32_t format_version{0};
    std::uint32_t writer_abi_major{0};
    std::uint32_t writer_abi_minor{0};
    std::uint32_t writer_abi_patch{0};
    std::uint32_t algorithm{0};
    std::uint32_t solver{0};
    std::uint32_t deflation{0};
    std::uint64_t training_samples{0};
    std::uint64_t n_features{0};
    std::uint64_t n_targets{0};
    std::uint64_t n_components{0};
    std::uint64_t capabilities{0};
    PipelineV2 pipeline{};
};

[[nodiscard]] n4m_status_t validate_serialized_recipe(
    std::uint32_t algorithm,
    std::uint32_t solver,
    std::uint32_t deflation,
    std::uint64_t& capabilities) noexcept {
    capabilities = 0;
    const bool imported_linear_predictor =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_IMPORTED_LINEAR_PREDICTOR);
    const bool regression_chassis_algorithm =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_PLS_REGRESSION) ||
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_PLS_DA);
    const bool supported_pls_regression =
        regression_chassis_algorithm &&
        (solver == static_cast<std::uint32_t>(N4M_SOLVER_NIPALS) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_ORTHOGONAL_SCORES) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_SIMPLS) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_KERNEL_ALGORITHM) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_WIDE_KERNEL) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_SVD) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_POWER) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_RANDOMIZED_SVD));
    const bool supported_pls_canonical =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_PLS_CANONICAL) &&
        (solver == static_cast<std::uint32_t>(N4M_SOLVER_NIPALS) ||
         solver == static_cast<std::uint32_t>(N4M_SOLVER_SVD));
    const bool supported_pls_svd =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_PLS_SVD) &&
        solver == static_cast<std::uint32_t>(N4M_SOLVER_SVD);
    const bool opls_chassis_algorithm =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_OPLS) ||
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_OPLS_DA);
    const bool supported_opls =
        opls_chassis_algorithm && solver == static_cast<std::uint32_t>(N4M_SOLVER_NIPALS);
    const bool supported_pcr =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_PCR) &&
        solver == static_cast<std::uint32_t>(N4M_SOLVER_SVD);
    const bool supported_sparse_pls =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_SPARSE_PLS) &&
        solver == static_cast<std::uint32_t>(N4M_SOLVER_SIMPLS);
    const bool supported_algorithm =
        supported_pls_regression || supported_pls_canonical || supported_pls_svd ||
        supported_opls || supported_pcr || supported_sparse_pls || imported_linear_predictor;
    if (!supported_algorithm) {
        return N4M_ERR_UNSUPPORTED;
    }
    const bool supported_deflation =
        ((supported_pls_regression || supported_pcr || supported_sparse_pls) &&
         deflation == static_cast<std::uint32_t>(N4M_DEFLATION_REGRESSION)) ||
        ((supported_pls_canonical || supported_pls_svd) &&
         deflation == static_cast<std::uint32_t>(N4M_DEFLATION_CANONICAL)) ||
        (supported_opls &&
         deflation == static_cast<std::uint32_t>(N4M_DEFLATION_ORTHOGONAL));
    const bool supported_imported_recipe =
        imported_linear_predictor &&
        solver == static_cast<std::uint32_t>(N4M_SOLVER_NIPALS) &&
        deflation == static_cast<std::uint32_t>(N4M_DEFLATION_REGRESSION);
    if (!supported_deflation && !supported_imported_recipe) {
        return N4M_ERR_UNSUPPORTED;
    }

    capabilities = N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT;
    if (imported_linear_predictor) {
        capabilities |= N4M_SERIALIZED_MODEL_CAPABILITY_AFFINE;
    } else if (!supported_sparse_pls) {
        capabilities |= N4M_SERIALIZED_MODEL_CAPABILITY_TRANSFORM;
    }
    return N4M_OK;
}

[[nodiscard]] bool skip_vector(Reader& r, std::uint64_t expected) noexcept {
    std::uint64_t count = 0;
    if (!r.u64(count) || count != expected ||
        count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(count);
    if (n > (r.size - r.pos) / sizeof(double)) {
        return false;
    }
    r.pos += n * sizeof(double);
    return true;
}

// Sparse PLS that refits on its active set stores no latent vectors: the next
// vector (weights_w) is then empty. Every other algorithm stores them.
[[nodiscard]] bool latent_vectors_present(std::uint32_t algorithm, Reader r) noexcept {
    std::uint64_t count = 0;
    return algorithm != static_cast<std::uint32_t>(N4M_ALGO_SPARSE_PLS) ||
           !r.u64(count) || count != 0U;
}

[[nodiscard]] n4m_status_t inspect_serialized_model_v1(
    const void* buffer,
    std::size_t buffer_size,
    SerializedModelMetadata& out) noexcept {
    out = {};
    std::uint32_t format = 0;
    std::uint32_t abi_major = 0;
    std::uint32_t abi_minor = 0;
    std::uint32_t abi_patch = 0;
    const n4m_status_t header_status = inspect_header(
        buffer, buffer_size, format, abi_major, abi_minor, abi_patch);
    if (header_status != N4M_OK) {
        return header_status;
    }
    if (!supported_model_format(format)) {
        return N4M_ERR_VERSION_INCOMPATIBLE;
    }
    if (buffer_size < 28U) {
        return N4M_ERR_CORRUPT_BUFFER;
    }

    const auto* data = static_cast<const unsigned char*>(buffer);
    const std::size_t payload_size = buffer_size - sizeof(std::uint64_t);
    const std::uint64_t stored_checksum = decode_u64_le(data + payload_size);
    if (stored_checksum != fnv1a64(data, payload_size)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }

    Reader r{data + 20U, payload_size - 20U};
    std::uint32_t algorithm = 0;
    std::uint32_t solver = 0;
    std::uint32_t deflation = 0;
    std::uint64_t n_samples = 0;
    std::uint64_t n_features = 0;
    std::uint64_t n_targets = 0;
    std::uint64_t n_components = 0;
    std::uint32_t center_x = 0;
    std::uint32_t scale_x = 0;
    std::uint32_t center_y = 0;
    std::uint32_t scale_y = 0;
    std::uint32_t store_scores = 0;
    double tol = 0.0;
    std::uint32_t max_iter = 0;
    if (!r.u32(algorithm) || !r.u32(solver) || !r.u32(deflation) ||
        !r.u64(n_samples) || !r.u64(n_features) || !r.u64(n_targets) ||
        !r.u64(n_components) || !r.u32(center_x) || !r.u32(scale_x) ||
        !r.u32(center_y) || !r.u32(scale_y) || !r.u32(store_scores) ||
        !r.f64(tol) || !r.u32(max_iter)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }

    std::uint64_t capabilities = 0;
    const n4m_status_t recipe_status =
        validate_serialized_recipe(algorithm, solver, deflation, capabilities);
    if (recipe_status != N4M_OK) {
        return recipe_status;
    }
    const bool imported_linear_predictor =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_IMPORTED_LINEAR_PREDICTOR);
    if ((!imported_linear_predictor && n_samples == 0U) || n_features == 0U ||
        n_targets == 0U || (!imported_linear_predictor && n_components == 0U) ||
        (imported_linear_predictor && n_components != 0U) ||
        n_samples > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
        n_features > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        n_targets > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        n_components > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        !valid_flag(center_x) || !valid_flag(scale_x) || !valid_flag(center_y) ||
        !valid_flag(scale_y) || !valid_flag(store_scores) || !(tol > 0.0) ||
        max_iter == 0U) {
        return N4M_ERR_CORRUPT_BUFFER;
    }

    std::uint64_t p_times_q = 0;
    std::uint64_t p_times_a = 0;
    std::uint64_t q_times_a = 0;
    std::uint64_t n_times_a = 0;
    if (!checked_product(n_features, n_targets, p_times_q) ||
        !checked_product(n_features, n_components, p_times_a) ||
        !checked_product(n_targets, n_components, q_times_a) ||
        !checked_product(n_samples, n_components, n_times_a)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    if (!skip_vector(r, n_features) || !skip_vector(r, n_features) ||
        !skip_vector(r, n_targets) || !skip_vector(r, n_targets) ||
        !skip_vector(r, p_times_q)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    if (!latent_vectors_present(algorithm, r)) {
        p_times_a = 0;
        q_times_a = 0;
        n_times_a = 0;
    } else if (algorithm == static_cast<std::uint32_t>(N4M_ALGO_SPARSE_PLS)) {
        capabilities |= N4M_SERIALIZED_MODEL_CAPABILITY_TRANSFORM;
    }
    const std::uint64_t expected_scores = store_scores == 0U ? 0U : n_times_a;
    if (!skip_vector(r, p_times_a) ||
        !skip_vector(r, p_times_a) || !skip_vector(r, q_times_a) ||
        !skip_vector(r, p_times_a) || !skip_vector(r, expected_scores) ||
        !skip_vector(r, expected_scores)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    bool has_pipeline = format == N4M_SERIALIZATION_FORMAT_VERSION_V2;
    if (format == N4M_SERIALIZATION_FORMAT_VERSION_V3 &&
        !read_resolution_v3(r, n_components, nullptr, nullptr, has_pipeline)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    PipelineV2 pipeline;
    if (has_pipeline && !read_pipeline_v2(r, algorithm, n_features, pipeline)) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    if (r.pos != r.size) {
        return N4M_ERR_CORRUPT_BUFFER;
    }
    if (pipeline.present) {
        capabilities |= N4M_SERIALIZED_MODEL_CAPABILITY_PIPELINE;
    }

    out.format_version = format;
    out.writer_abi_major = abi_major;
    out.writer_abi_minor = abi_minor;
    out.writer_abi_patch = abi_patch;
    out.algorithm = algorithm;
    out.solver = solver;
    out.deflation = deflation;
    out.training_samples = n_samples;
    out.n_features = n_features;
    out.n_targets = n_targets;
    out.n_components = n_components;
    out.capabilities = capabilities;
    out.pipeline = pipeline;
    return N4M_OK;
}

[[nodiscard]] bool import_model_from_buffer(const void* buffer,
                                            std::size_t buffer_size,
                                            std::unique_ptr<n4m_model_s>& out) {
    out.reset();
    if (buffer_size < 28U) {
        return false;
    }
    auto* data = static_cast<const unsigned char*>(buffer);
    const std::size_t payload_size = buffer_size - sizeof(std::uint64_t);
    const std::uint64_t stored_checksum = decode_u64_le(data + payload_size);
    if (stored_checksum != fnv1a64(data, payload_size)) {
        return false;
    }

    std::uint32_t format = 0;
    std::uint32_t abi_major = 0;
    std::uint32_t abi_minor = 0;
    std::uint32_t abi_patch = 0;
    if (inspect_header(buffer, buffer_size, format, abi_major, abi_minor, abi_patch) != N4M_OK) {
        return false;
    }
    if (!supported_model_format(format)) {
        return false;
    }

    Reader r{data + 20U, payload_size - 20U};
    std::uint32_t algorithm = 0;
    std::uint32_t solver = 0;
    std::uint32_t deflation = 0;
    std::uint64_t n_samples = 0;
    std::uint64_t n_features = 0;
    std::uint64_t n_targets = 0;
    std::uint64_t n_components = 0;
    std::uint32_t center_x = 0;
    std::uint32_t scale_x = 0;
    std::uint32_t center_y = 0;
    std::uint32_t scale_y = 0;
    std::uint32_t store_scores = 0;
    double tol = 0.0;
    std::uint32_t max_iter = 0;
    if (!r.u32(algorithm) || !r.u32(solver) || !r.u32(deflation) ||
        !r.u64(n_samples) || !r.u64(n_features) || !r.u64(n_targets) ||
        !r.u64(n_components) || !r.u32(center_x) || !r.u32(scale_x) ||
        !r.u32(center_y) || !r.u32(scale_y) || !r.u32(store_scores) ||
        !r.f64(tol) || !r.u32(max_iter)) {
        return false;
    }
    const bool imported_linear_predictor =
        algorithm == static_cast<std::uint32_t>(N4M_ALGO_IMPORTED_LINEAR_PREDICTOR);
    std::uint64_t ignored_capabilities = 0;
    if (validate_serialized_recipe(
            algorithm, solver, deflation, ignored_capabilities) != N4M_OK) {
        return false;
    }
    if ((!imported_linear_predictor && n_samples == 0U) ||
        n_features == 0U || n_targets == 0U ||
        (!imported_linear_predictor && n_components == 0U) ||
        (imported_linear_predictor && n_components != 0U) ||
        n_samples > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
        n_features > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        n_targets > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        n_components > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        !valid_flag(center_x) || !valid_flag(scale_x) ||
        !valid_flag(center_y) || !valid_flag(scale_y) ||
        !valid_flag(store_scores) || !(tol > 0.0) || max_iter == 0U) {
        return false;
    }
    std::uint64_t p_times_q = 0;
    std::uint64_t p_times_a = 0;
    std::uint64_t q_times_a = 0;
    std::uint64_t n_times_a = 0;
    if (!checked_product(n_features, n_targets, p_times_q) ||
        !checked_product(n_features, n_components, p_times_a) ||
        !checked_product(n_targets, n_components, q_times_a) ||
        !checked_product(n_samples, n_components, n_times_a)) {
        return false;
    }

    auto model = std::make_unique<n4m_model_s>();
    model->algorithm = static_cast<n4m_algorithm_t>(algorithm);
    model->solver = static_cast<n4m_solver_t>(solver);
    model->deflation = static_cast<n4m_deflation_t>(deflation);
    model->n_samples = static_cast<std::int64_t>(n_samples);
    model->n_features = static_cast<std::int32_t>(n_features);
    model->n_targets = static_cast<std::int32_t>(n_targets);
    model->n_components = static_cast<std::int32_t>(n_components);
    model->center_x = static_cast<std::int32_t>(center_x);
    model->scale_x = static_cast<std::int32_t>(scale_x);
    model->center_y = static_cast<std::int32_t>(center_y);
    model->scale_y = static_cast<std::int32_t>(scale_y);
    model->store_scores = static_cast<std::int32_t>(store_scores);
    model->tol = tol;
    model->max_iter = static_cast<std::int32_t>(max_iter);

    if (!read_vector(r, n_features, model->x_mean) ||
        !read_vector(r, n_features, model->x_scale) ||
        !read_vector(r, n_targets, model->y_mean) ||
        !read_vector(r, n_targets, model->y_scale) ||
        !read_vector(r, p_times_q, model->coefficients)) {
        return false;
    }
    if (!latent_vectors_present(algorithm, r)) {
        p_times_a = 0;
        q_times_a = 0;
        n_times_a = 0;
    }
    const std::uint64_t expected_scores = store_scores == 0U ? 0U : n_times_a;
    if (!read_vector(r, p_times_a, model->weights_w) ||
        !read_vector(r, p_times_a, model->loadings_p) ||
        !read_vector(r, q_times_a, model->y_loadings_q) ||
        !read_vector(r, p_times_a, model->rotations_r)) {
        return false;
    }
    if (!read_vector(r, expected_scores, model->scores_t) ||
        !read_vector(r, expected_scores, model->y_scores_u)) {
        return false;
    }

    bool has_pipeline = format == N4M_SERIALIZATION_FORMAT_VERSION_V2;
    if (format == N4M_SERIALIZATION_FORMAT_VERSION_V3 &&
        !read_resolution_v3(r, n_components, &model->component_resolution,
                            &model->unresolved_components, has_pipeline)) {
        return false;
    }
    PipelineV2 pipeline;
    if (has_pipeline && !read_pipeline_v2(r, algorithm, n_features, pipeline)) {
        return false;
    }
    if (r.pos != r.size) {
        return false;
    }
    if (pipeline.present) {
        ::n4m::core::Context restore_context;
        if (model->pipeline.restore_model_snv_savgol(
                restore_context,
                model->n_features,
                pipeline.window,
                pipeline.poly_degree) != N4M_OK) {
            return false;
        }
        model->has_snv_savgol_pipeline = true;
        model->pipeline_savgol_window = pipeline.window;
        model->pipeline_savgol_poly_degree = pipeline.poly_degree;
    }

    (void)abi_major;
    (void)abi_minor;
    (void)abi_patch;
    out = std::move(model);
    return true;
}

}  // namespace

extern "C" {

N4M_API n4m_status_t n4m_model_fit(
    n4m_context_t* ctx,
    const n4m_config_t* cfg,
    const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y,
    n4m_model_t** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    if (ctx == nullptr || cfg == nullptr || X == nullptr || Y == nullptr || out_model == nullptr) {
        set_error(ctx, "null pointer in n4m_model_fit");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        std::unique_ptr<::n4m::core::Model> fitted;
        const n4m_status_t status =
            ::n4m::core::fit_model(*as_core(ctx), *cfg, *X, *Y, fitted);
        if (status != N4M_OK) {
            return status;
        }
        auto raw = std::make_unique<n4m_model_s>();
        *static_cast<::n4m::core::Model*>(raw.get()) = std::move(*fitted);
        *out_model = raw.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_fit");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_fit");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_import_linear_predictor(
    n4m_context_t* ctx,
    const n4m_linear_predictor_spec_t* spec,
    n4m_model_t** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    if (ctx == nullptr || spec == nullptr || out_model == nullptr) {
        set_error(ctx, "null pointer in n4m_model_import_linear_predictor");
        return N4M_ERR_NULL_POINTER;
    }
    if (spec->source_training_samples < 0 || spec->n_features <= 0 ||
        spec->n_targets <= 0 || spec->coefficients == nullptr || spec->intercept == nullptr) {
        set_error(ctx, "invalid dimensions or buffers in n4m_model_import_linear_predictor");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const auto features = static_cast<std::size_t>(spec->n_features);
    const auto targets = static_cast<std::size_t>(spec->n_targets);
    if (features > std::numeric_limits<std::size_t>::max() / targets) {
        set_error(ctx, "linear predictor coefficient dimensions overflow");
        return N4M_ERR_INVALID_ARGUMENT;
    }
    const std::size_t coefficient_count = features * targets;
    for (std::size_t i = 0; i < coefficient_count; ++i) {
        if (!std::isfinite(spec->coefficients[i])) {
            set_error(ctx, "linear predictor coefficients must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    for (std::size_t i = 0; i < targets; ++i) {
        if (!std::isfinite(spec->intercept[i])) {
            set_error(ctx, "linear predictor intercept must be finite");
            return N4M_ERR_INVALID_ARGUMENT;
        }
    }
    try {
        auto model = std::make_unique<n4m_model_s>();
        model->algorithm = N4M_ALGO_IMPORTED_LINEAR_PREDICTOR;
        model->solver = N4M_SOLVER_NIPALS;
        model->deflation = N4M_DEFLATION_REGRESSION;
        model->n_samples = spec->source_training_samples;
        model->n_features = spec->n_features;
        model->n_targets = spec->n_targets;
        model->n_components = 0;
        model->center_x = 0;
        model->scale_x = 0;
        model->center_y = 0;
        model->scale_y = 0;
        model->store_scores = 0;
        model->tol = 1e-6;
        model->max_iter = 1;
        model->x_mean.assign(features, 0.0);
        model->x_scale.assign(features, 1.0);
        model->y_mean.assign(spec->intercept, spec->intercept + targets);
        model->y_scale.assign(targets, 1.0);
        model->coefficients.assign(spec->coefficients, spec->coefficients + coefficient_count);
        *out_model = model.release();
        as_core(ctx)->clear_error();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_import_linear_predictor");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_import_linear_predictor");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_from_method_result(
    n4m_context_t* ctx,
    const n4m_method_result_t* result,
    n4m_model_t** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    if (ctx == nullptr || result == nullptr || out_model == nullptr) {
        set_error(ctx, "null pointer in n4m_model_from_method_result");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        const auto capability_it = result->scalars.find("affine_predictor");
        if (capability_it == result->scalars.end() || capability_it->second != 1.0) {
            set_error(ctx, "MethodResult is not marked as an affine predictor");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto coef_it = result->double_arrays.find("coefficients");
        const auto coef_shape_it = result->double_shapes.find("coefficients");
        if (coef_it == result->double_arrays.end() ||
            coef_shape_it == result->double_shapes.end()) {
            set_error(ctx, "MethodResult lacks affine coefficients");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto [p, q] = coef_shape_it->second;
        if (p <= 0 || q <= 0 || p > std::numeric_limits<std::int32_t>::max() ||
            q > std::numeric_limits<std::int32_t>::max() ||
            static_cast<std::uint64_t>(p) >
                std::numeric_limits<std::size_t>::max() / static_cast<std::uint64_t>(q) ||
            coef_it->second.size() != static_cast<std::size_t>(p) * static_cast<std::size_t>(q)) {
            set_error(ctx, "MethodResult has incompatible affine matrix shapes");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        const auto& coefficients = coef_it->second;
        for (double value : coefficients) {
            if (!std::isfinite(value)) {
                set_error(ctx, "MethodResult coefficients must be finite");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        std::vector<double> intercept(static_cast<std::size_t>(q));
        const auto direct_it = result->double_arrays.find("intercept");
        const auto direct_shape_it = result->double_shapes.find("intercept");
        if (direct_it != result->double_arrays.end() ||
            direct_shape_it != result->double_shapes.end()) {
            if (direct_it == result->double_arrays.end() ||
                direct_shape_it == result->double_shapes.end() ||
                direct_shape_it->second != std::make_pair(std::int64_t{1}, q) ||
                direct_it->second.size() != static_cast<std::size_t>(q)) {
                set_error(ctx, "MethodResult intercept has incompatible shape");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            intercept = direct_it->second;
        } else {
            const auto x_mean_it = result->double_arrays.find("x_mean");
            const auto y_mean_it = result->double_arrays.find("y_mean");
            const auto x_shape_it = result->double_shapes.find("x_mean");
            const auto y_shape_it = result->double_shapes.find("y_mean");
            if (x_mean_it == result->double_arrays.end() ||
                y_mean_it == result->double_arrays.end() ||
                x_shape_it == result->double_shapes.end() ||
                y_shape_it == result->double_shapes.end() ||
                x_shape_it->second != std::make_pair(std::int64_t{1}, p) ||
                y_shape_it->second != std::make_pair(std::int64_t{1}, q) ||
                x_mean_it->second.size() != static_cast<std::size_t>(p) ||
                y_mean_it->second.size() != static_cast<std::size_t>(q)) {
                set_error(ctx, "MethodResult lacks compatible affine means");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            const auto& x_mean = x_mean_it->second;
            const auto& y_mean = y_mean_it->second;
            for (double value : x_mean) {
                if (!std::isfinite(value)) {
                    set_error(ctx, "MethodResult x_mean must be finite");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
            }
            for (std::int64_t target = 0; target < q; ++target) {
                double value = y_mean[static_cast<std::size_t>(target)];
                for (std::int64_t feature = 0; feature < p; ++feature) {
                    value -= x_mean[static_cast<std::size_t>(feature)] *
                             coefficients[static_cast<std::size_t>(feature * q + target)];
                }
                intercept[static_cast<std::size_t>(target)] = value;
            }
        }
        for (double value : intercept) {
            if (!std::isfinite(value)) {
                set_error(ctx, "MethodResult affine intercept must be finite");
                return N4M_ERR_INVALID_ARGUMENT;
            }
        }
        std::int64_t source_training_samples = 0;
        const auto predictions_it = result->double_arrays.find("predictions");
        const auto predictions_shape_it = result->double_shapes.find("predictions");
        if (predictions_it != result->double_arrays.end() ||
            predictions_shape_it != result->double_shapes.end()) {
            if (predictions_it == result->double_arrays.end() ||
                predictions_shape_it == result->double_shapes.end()) {
                set_error(ctx, "MethodResult predictions lack a matching shape");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            const auto [rows, targets] = predictions_shape_it->second;
            if (rows <= 0 || targets != q ||
                static_cast<std::uint64_t>(rows) >
                    std::numeric_limits<std::size_t>::max() / static_cast<std::uint64_t>(q) ||
                predictions_it->second.size() !=
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(q)) {
                set_error(ctx, "MethodResult predictions have incompatible shape");
                return N4M_ERR_INVALID_ARGUMENT;
            }
            for (double value : predictions_it->second) {
                if (!std::isfinite(value)) {
                    set_error(ctx, "MethodResult predictions must be finite");
                    return N4M_ERR_INVALID_ARGUMENT;
                }
            }
            source_training_samples = rows;
        }
        n4m_linear_predictor_spec_t spec{};
        spec.source_training_samples = source_training_samples;
        spec.n_features = static_cast<std::int32_t>(p);
        spec.n_targets = static_cast<std::int32_t>(q);
        spec.coefficients = coefficients.data();
        spec.intercept = intercept.data();
        if (result->preserve_affine_scales) {
            // Copy before allocating the model so exceptions cannot leave an owned handle.
            auto x_scale = result->double_arrays.at("x_scale");
            auto y_scale = result->double_arrays.at("y_scale");
            const auto status = n4m_model_import_linear_predictor(ctx, &spec, out_model);
            if (status == N4M_OK) {
                (*out_model)->x_scale = std::move(x_scale);
                (*out_model)->y_scale = std::move(y_scale);
            }
            return status;
        }
        return n4m_model_import_linear_predictor(ctx, &spec, out_model);
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_from_method_result");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_from_method_result");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API void n4m_model_destroy(n4m_model_t* model) {
    try {
        delete model;
    } catch (...) {
    }
}

N4M_API n4m_status_t n4m_model_predict(
    n4m_context_t* ctx, const n4m_model_t* model,
    const n4m_matrix_view_t* X, n4m_matrix_view_t* out) {
    if (ctx == nullptr || model == nullptr || X == nullptr || out == nullptr) {
        set_error(ctx, "null pointer in n4m_model_predict");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        return ::n4m::core::predict_into(*as_core(ctx), *as_core(model), *X, *out);
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_predict");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_predict");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_transform(
    n4m_context_t* ctx, const n4m_model_t* model,
    const n4m_matrix_view_t* X, n4m_matrix_view_t* out_scores) {
    if (ctx == nullptr || model == nullptr || X == nullptr || out_scores == nullptr) {
        set_error(ctx, "null pointer in n4m_model_transform");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        return ::n4m::core::transform_into(*as_core(ctx), *as_core(model), *X, *out_scores);
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_transform");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_transform");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_predict_alloc(
    n4m_context_t* ctx, const n4m_model_t* model,
    const n4m_matrix_view_t* X, n4m_array_t** out) {
    if (out != nullptr) {
        *out = nullptr;
    }
    if (ctx == nullptr || model == nullptr || X == nullptr || out == nullptr) {
        set_error(ctx, "null pointer in n4m_model_predict_alloc");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        auto arr = std::make_unique<n4m_array_s>();
        arr->dtype = N4M_DTYPE_F64;
        arr->rows = X->rows;
        arr->cols = as_core(model)->n_targets;
        std::size_t n_values = 0;
        if (!output_element_count(arr->rows, arr->cols, n_values)) {
            set_error(ctx, "predict output shape is invalid or too large");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        arr->values.clear();
        arr->values.resize(n_values);
        std::fill(arr->values.begin(), arr->values.end(), 0.0);
        n4m_matrix_view_t view{};
        view.data = arr->values.data();
        view.rows = arr->rows;
        view.cols = arr->cols;
        view.row_stride = arr->cols > 0 ? arr->cols : 1;
        view.col_stride = 1;
        view.dtype = N4M_DTYPE_F64;
        const n4m_status_t status = ::n4m::core::predict_into(
            *as_core(ctx), *as_core(model), *X, view);
        if (status != N4M_OK) {
            return status;
        }
        *out = arr.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_predict_alloc");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_predict_alloc");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_transform_alloc(
    n4m_context_t* ctx, const n4m_model_t* model,
    const n4m_matrix_view_t* X, n4m_array_t** out_scores) {
    if (out_scores != nullptr) {
        *out_scores = nullptr;
    }
    if (ctx == nullptr || model == nullptr || X == nullptr || out_scores == nullptr) {
        set_error(ctx, "null pointer in n4m_model_transform_alloc");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        auto arr = std::make_unique<n4m_array_s>();
        arr->dtype = N4M_DTYPE_F64;
        arr->rows = X->rows;
        arr->cols = as_core(model)->n_components;
        std::size_t n_values = 0;
        if (!output_element_count(arr->rows, arr->cols, n_values)) {
            set_error(ctx, "transform output shape is invalid or too large");
            return N4M_ERR_INVALID_ARGUMENT;
        }
        arr->values.clear();
        arr->values.resize(n_values);
        std::fill(arr->values.begin(), arr->values.end(), 0.0);
        n4m_matrix_view_t view{};
        view.data = arr->values.data();
        view.rows = arr->rows;
        view.cols = arr->cols;
        view.row_stride = arr->cols > 0 ? arr->cols : 1;
        view.col_stride = 1;
        view.dtype = N4M_DTYPE_F64;
        const n4m_status_t status = ::n4m::core::transform_into(
            *as_core(ctx), *as_core(model), *X, view);
        if (status != N4M_OK) {
            return status;
        }
        *out_scores = arr.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_transform_alloc");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_transform_alloc");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_get_array(
    n4m_context_t* ctx, const n4m_model_t* model,
    n4m_model_array_t which, n4m_array_t** out) {
    if (out != nullptr) {
        *out = nullptr;
    }
    if (ctx == nullptr || model == nullptr || out == nullptr) {
        set_error(ctx, "null pointer in n4m_model_get_array");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        std::unique_ptr<::n4m::core::Array> tmp;
        const n4m_status_t status = ::n4m::core::model_array(
            *as_core(ctx), *as_core(model), which, tmp);
        if (status != N4M_OK) {
            return status;
        }
        auto arr = std::make_unique<n4m_array_s>();
        *static_cast<::n4m::core::Array*>(arr.get()) = std::move(*tmp);
        *out = arr.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_get_array");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_get_array");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_get_n_components(const n4m_model_t* model,
                                                int32_t* out) {
    if (model == nullptr || out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *out = as_core(model)->n_components;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_get_n_features(const n4m_model_t* model,
                                              int32_t* out) {
    if (model == nullptr || out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *out = as_core(model)->n_features;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_get_n_targets(const n4m_model_t* model,
                                             int32_t* out) {
    if (model == nullptr || out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *out = as_core(model)->n_targets;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_export_size(const n4m_model_t* model,
                                           size_t* out_size) {
    if (model == nullptr || out_size == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        std::size_t size = 0;
        if (!serialized_size(*as_core(model), size)) {
            *out_size = 0;
            return N4M_ERR_INVALID_ARGUMENT;
        }
        *out_size = size;
        return N4M_OK;
    } catch (...) {
        *out_size = 0;
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_export_to_buffer(
    const n4m_model_t* model, void* buffer, size_t buffer_size,
    size_t* out_written) {
    if (out_written != nullptr) {
        *out_written = 0;
    }
    if (model == nullptr || buffer == nullptr || out_written == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        std::size_t required = 0;
        if (!serialized_size(*as_core(model), required)) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        if (buffer_size < required) {
            return N4M_ERR_INVALID_ARGUMENT;
        }
        std::size_t written = 0;
        if (!write_model_to_buffer(*as_core(model), buffer, buffer_size, written) ||
            written != required) {
            return N4M_ERR_INTERNAL;
        }
        *out_written = written;
        return N4M_OK;
    } catch (...) {
        if (out_written != nullptr) {
            *out_written = 0;
        }
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_model_import_from_buffer(
    n4m_context_t* ctx, const void* buffer, size_t buffer_size,
    n4m_model_t** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    if (ctx == nullptr || buffer == nullptr || out_model == nullptr) {
        set_error(ctx, "null pointer in n4m_model_import_from_buffer");
        return N4M_ERR_NULL_POINTER;
    }
    try {
        std::uint32_t format = 0;
        std::uint32_t abi_major = 0;
        std::uint32_t abi_minor = 0;
        std::uint32_t abi_patch = 0;
        n4m_status_t status = inspect_header(
            buffer, buffer_size, format, abi_major, abi_minor, abi_patch);
        if (status != N4M_OK) {
            set_error(ctx, "corrupt model buffer header");
            return status;
        }
        if (!supported_model_format(format)) {
            set_error(ctx, "model serialization format version is not supported");
            return N4M_ERR_VERSION_INCOMPATIBLE;
        }
        // Validate every vector and the complete payload without allocating.
        // The payload itself is the allocation budget: decoded double storage
        // cannot exceed its encoded vector bytes. Keep inspection and import
        // on the same contract before creating any owning model.
        SerializedModelMetadata metadata;
        status = inspect_serialized_model_v1(buffer, buffer_size, metadata);
        if (status != N4M_OK) {
            set_error(ctx, "invalid model buffer payload");
            return status;
        }
        std::unique_ptr<n4m_model_s> imported;
        if (!import_model_from_buffer(buffer, buffer_size, imported)) {
            set_error(ctx, "corrupt model buffer payload");
            return N4M_ERR_CORRUPT_BUFFER;
        }
        if (abi_major != N4M_ABI_VERSION_MAJOR ||
            abi_minor != N4M_ABI_VERSION_MINOR ||
            abi_patch != N4M_ABI_VERSION_PATCH) {
            as_core(ctx)->set_errorf(
                "model writer ABI was %u.%u.%u; current ABI is %u.%u.%u",
                abi_major, abi_minor, abi_patch,
                static_cast<unsigned>(N4M_ABI_VERSION_MAJOR),
                static_cast<unsigned>(N4M_ABI_VERSION_MINOR),
                static_cast<unsigned>(N4M_ABI_VERSION_PATCH));
        } else {
            as_core(ctx)->clear_error();
        }
        *out_model = imported.release();
        return N4M_OK;
    } catch (const std::bad_alloc&) {
        set_error(ctx, "out of memory in n4m_model_import_from_buffer");
        return N4M_ERR_OUT_OF_MEMORY;
    } catch (...) {
        set_error(ctx, "internal error in n4m_model_import_from_buffer");
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_serialization_inspect(
    const void* buffer, size_t buffer_size,
    uint32_t* out_format_version,
    uint32_t* out_writer_abi_major,
    uint32_t* out_writer_abi_minor,
    uint32_t* out_writer_abi_patch) {
    if (out_format_version != nullptr) *out_format_version = 0;
    if (out_writer_abi_major != nullptr) *out_writer_abi_major = 0;
    if (out_writer_abi_minor != nullptr) *out_writer_abi_minor = 0;
    if (out_writer_abi_patch != nullptr) *out_writer_abi_patch = 0;
    if (out_format_version == nullptr || out_writer_abi_major == nullptr ||
        out_writer_abi_minor == nullptr || out_writer_abi_patch == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    std::uint32_t format = 0;
    std::uint32_t abi_major = 0;
    std::uint32_t abi_minor = 0;
    std::uint32_t abi_patch = 0;
    const n4m_status_t status = inspect_header(
        buffer, buffer_size, format, abi_major, abi_minor, abi_patch);
    if (status != N4M_OK) {
        return status;
    }
    *out_format_version = format;
    *out_writer_abi_major = abi_major;
    *out_writer_abi_minor = abi_minor;
    *out_writer_abi_patch = abi_patch;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_serialization_inspect_model_v1(
    const void* buffer, size_t buffer_size,
    n4m_serialized_model_info_v1_t* out_info) {
    if (out_info != nullptr) {
        std::memset(out_info, 0, sizeof(*out_info));
    }
    if (buffer == nullptr || out_info == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }

    SerializedModelMetadata metadata{};
    const n4m_status_t status =
        inspect_serialized_model_v1(buffer, buffer_size, metadata);
    if (status != N4M_OK) {
        return status;
    }

    out_info->schema_version = N4M_SERIALIZED_MODEL_INFO_SCHEMA_V1;
    out_info->format_version = metadata.format_version;
    out_info->writer_abi_major = metadata.writer_abi_major;
    out_info->writer_abi_minor = metadata.writer_abi_minor;
    out_info->writer_abi_patch = metadata.writer_abi_patch;
    out_info->algorithm = static_cast<n4m_algorithm_t>(metadata.algorithm);
    out_info->solver = static_cast<n4m_solver_t>(metadata.solver);
    out_info->deflation = static_cast<n4m_deflation_t>(metadata.deflation);
    out_info->training_samples = static_cast<std::int64_t>(metadata.training_samples);
    out_info->n_features = static_cast<std::int32_t>(metadata.n_features);
    out_info->n_targets = static_cast<std::int32_t>(metadata.n_targets);
    out_info->n_components = static_cast<std::int32_t>(metadata.n_components);
    out_info->capabilities = metadata.capabilities;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_serialization_inspect_pipeline_v1(
    const void* buffer, size_t buffer_size,
    n4m_serialized_pipeline_info_v1_t* out_info, size_t out_info_size) {
    if (out_info != nullptr && out_info_size != 0U) {
        std::memset(
            out_info, 0,
            std::min(out_info_size, sizeof(*out_info)));
    }
    if (buffer == nullptr || out_info == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    if (out_info_size < sizeof(*out_info)) {
        return N4M_ERR_INVALID_ARGUMENT;
    }

    SerializedModelMetadata metadata{};
    const n4m_status_t status =
        inspect_serialized_model_v1(buffer, buffer_size, metadata);
    if (status != N4M_OK) {
        return status;
    }

    out_info->schema_version = N4M_SERIALIZED_PIPELINE_INFO_SCHEMA_V1;
    out_info->struct_size = static_cast<std::uint32_t>(sizeof(*out_info));
    if (!metadata.pipeline.present) {
        return N4M_OK;
    }

    out_info->present = 1U;
    out_info->operator_count = 2U;
    out_info->operators[0] = N4M_OP_SNV;
    out_info->operators[1] = N4M_OP_SAVGOL_SMOOTH;
    out_info->savgol_window = metadata.pipeline.window;
    out_info->savgol_poly_degree = metadata.pipeline.poly_degree;
    out_info->savgol_derivative = metadata.pipeline.derivative;
    out_info->semantic_profile = metadata.pipeline.semantic_profile;
    out_info->savgol_delta = metadata.pipeline.delta;
    out_info->raw_n_features = static_cast<std::int32_t>(metadata.n_features);
    out_info->model_n_features = static_cast<std::int32_t>(metadata.n_features);
    out_info->fingerprint_algorithm = N4M_PIPELINE_FINGERPRINT_FNV1A64_V1;
    out_info->snv_axis = metadata.pipeline.snv_axis;
    out_info->fingerprint = metadata.pipeline.fingerprint;
    out_info->snv_with_mean = metadata.pipeline.snv_with_mean ? 1U : 0U;
    out_info->snv_with_std = metadata.pipeline.snv_with_std ? 1U : 0U;
    out_info->snv_ddof = metadata.pipeline.snv_ddof;
    out_info->savgol_mode = metadata.pipeline.mode;
    out_info->savgol_cval = metadata.pipeline.cval;
    return N4M_OK;
}

N4M_API n4m_status_t n4m_array_dtype(const n4m_array_t* arr,
                                     n4m_dtype_t* out) {
    if (arr == nullptr || out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *out = as_core(arr)->dtype;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_array_shape(const n4m_array_t* arr,
                                     int64_t* rows, int64_t* cols) {
    if (arr == nullptr || rows == nullptr || cols == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        *rows = as_core(arr)->rows;
        *cols = as_core(arr)->cols;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API n4m_status_t n4m_array_view(const n4m_array_t* arr,
                                    n4m_matrix_view_t* out) {
    if (arr == nullptr || out == nullptr) {
        return N4M_ERR_NULL_POINTER;
    }
    try {
        const auto* core = as_core(arr);
        out->data = core->values.empty()
            ? nullptr
            : const_cast<double*>(core->values.data());
        out->rows = core->rows;
        out->cols = core->cols;
        out->row_stride = core->cols > 0 ? core->cols : 1;
        out->col_stride = 1;
        out->dtype = core->dtype;
        out->reserved0 = 0;
        return N4M_OK;
    } catch (...) {
        return N4M_ERR_INTERNAL;
    }
}

N4M_API void n4m_array_free(n4m_array_t* arr) {
    try {
        delete arr;
    } catch (...) {
    }
}

}  // extern "C"
