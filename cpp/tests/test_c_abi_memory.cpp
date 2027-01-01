// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Adversarial C-ABI boundary + memory-ownership tests.
//
// These exercise the public surface with hostile inputs — NULL handles, wrong
// dtypes, mis-shaped / mis-strided caller buffers, double frees, and use of the
// context error buffer across calls — and assert the documented n4m_status_t
// rather than letting the library crash. Each asserted behaviour is verified
// against the contract in cpp/include/n4m/n4m.h + pls.h and the c_api
// implementation, so the suite is intended to run clean under ASan/UBSan.
//
// What is intentionally NOT asserted: behaviours the ABI does not document
// (e.g. predict tolerating an F32 X view IS documented — validate_float_view
// accepts F64 or F32 — so we assert N4M_OK there, not an error).

#include "n4m/n4m.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "harness.hpp"

void register_c_abi_memory_tests(n4m_testing::Runner& r);

namespace {

// A small, well-conditioned PLS1 problem fit through the public ABI. Returns
// owning handles via out-params; caller destroys.
struct Fitted {
    n4m_context_t* ctx = nullptr;
    n4m_config_t*  cfg = nullptr;
    n4m_model_t*   model = nullptr;
    std::vector<double> X;   // 5 x 3 row-major
    std::vector<double> Y;   // 5 x 1
    std::int64_t rows = 5;
    std::int64_t features = 3;
    std::int64_t targets = 1;
};

void fit_small(Fitted& f) {
    f.X = {0.1, 0.2, 0.3,
           0.4, 0.1, 0.6,
           0.7, 0.8, 0.2,
           0.2, 0.5, 0.9,
           0.6, 0.3, 0.1};
    f.Y = {1.0, 2.0, 3.0, 2.5, 1.5};
    N4M_TEST_REQUIRE(n4m_context_create(&f.ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&f.cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(f.cfg, 2) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_solver(f.cfg, N4M_SOLVER_NIPALS) == N4M_OK);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, f.X.data(), f.rows, f.features, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, f.Y.data(), f.rows, f.targets, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_fit(f.ctx, f.cfg, &X, &Y, &f.model) == N4M_OK);
    N4M_TEST_REQUIRE(f.model != nullptr);
}

void destroy(Fitted& f) {
    n4m_model_destroy(f.model);
    n4m_config_destroy(f.cfg);
    n4m_context_destroy(f.ctx);
}

std::uint64_t fnv1a64_prefix(const std::vector<unsigned char>& bytes,
                             std::size_t size) {
    N4M_TEST_REQUIRE(size <= bytes.size());
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write_u32_le(std::vector<unsigned char>& bytes, std::size_t offset,
                  std::uint32_t value) {
    N4M_TEST_REQUIRE(offset <= bytes.size());
    N4M_TEST_REQUIRE(bytes.size() - offset >= sizeof(value));
    for (std::size_t i = 0; i < sizeof(value); ++i) {
        bytes[offset + i] = static_cast<unsigned char>((value >> (8U * i)) & 0xffU);
    }
}

void write_u64_le(std::vector<unsigned char>& bytes, std::size_t offset,
                  std::uint64_t value) {
    N4M_TEST_REQUIRE(offset <= bytes.size());
    N4M_TEST_REQUIRE(bytes.size() - offset >= sizeof(value));
    for (std::size_t i = 0; i < sizeof(value); ++i) {
        bytes[offset + i] = static_cast<unsigned char>((value >> (8U * i)) & 0xffU);
    }
}

bool serialized_info_is_zero(const n4m_serialized_model_info_v1_t& info) {
    const n4m_serialized_model_info_v1_t zero{};
    return std::memcmp(&info, &zero, sizeof(info)) == 0;
}

// --- NULL-pointer contracts on the fit/predict/array surface -----------------

void test_null_pointer_contracts() {
    n4m_context_t* ctx = nullptr;
    n4m_config_t*  cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);

    // fit with NULL X/Y must reject and leave out_model NULL.
    n4m_model_t* model = reinterpret_cast<n4m_model_t*>(0x1);
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, nullptr, nullptr, &model) == N4M_ERR_NULL_POINTER);

    // predict_alloc with NULL model must reject and zero the out handle.
    n4m_array_t* arr = reinterpret_cast<n4m_array_t*>(0x1);
    N4M_TEST_REQUIRE(n4m_model_predict_alloc(ctx, nullptr, nullptr, &arr) == N4M_ERR_NULL_POINTER);
    N4M_TEST_REQUIRE(arr == nullptr);

    // get_array with NULL model.
    arr = reinterpret_cast<n4m_array_t*>(0x1);
    N4M_TEST_REQUIRE(n4m_model_get_array(ctx, nullptr, N4M_MODEL_COEFFICIENTS, &arr) == N4M_ERR_NULL_POINTER);

    // array accessors on a NULL array.
    n4m_dtype_t dtype = N4M_DTYPE_UNKNOWN;
    N4M_TEST_REQUIRE(n4m_array_dtype(nullptr, &dtype) == N4M_ERR_NULL_POINTER);
    std::int64_t rows = 0, cols = 0;
    N4M_TEST_REQUIRE(n4m_array_shape(nullptr, &rows, &cols) == N4M_ERR_NULL_POINTER);
    n4m_matrix_view_t view{};
    N4M_TEST_REQUIRE(n4m_array_view(nullptr, &view) == N4M_ERR_NULL_POINTER);

    // Freeing / destroying NULL must be no-ops, not crashes.
    n4m_array_free(nullptr);
    n4m_model_destroy(nullptr);
    n4m_config_destroy(nullptr);
    n4m_context_destroy(nullptr);

    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

// --- Predict with a mis-shaped caller output buffer --------------------------

void test_predict_output_shape_mismatch() {
    Fitted f;
    fit_small(f);

    n4m_matrix_view_t X{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, f.X.data(), f.rows, f.features, N4M_DTYPE_F64) == N4M_OK);

    // Output with the wrong number of rows -> SHAPE_MISMATCH (documented).
    std::vector<double> too_few(static_cast<std::size_t>((f.rows - 1) * f.targets), 0.0);
    n4m_matrix_view_t out_bad_rows{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &out_bad_rows, too_few.data(), f.rows - 1, f.targets, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(f.ctx, f.model, &X, &out_bad_rows) == N4M_ERR_SHAPE_MISMATCH);

    // Output with the wrong number of cols -> SHAPE_MISMATCH.
    std::vector<double> too_wide(static_cast<std::size_t>(f.rows * (f.targets + 1)), 0.0);
    n4m_matrix_view_t out_bad_cols{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &out_bad_cols, too_wide.data(), f.rows, f.targets + 1, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(f.ctx, f.model, &X, &out_bad_cols) == N4M_ERR_SHAPE_MISMATCH);

    // X with the wrong feature count -> SHAPE_MISMATCH.
    std::vector<double> x_narrow(static_cast<std::size_t>(f.rows * (f.features - 1)), 0.1);
    n4m_matrix_view_t X_narrow{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &X_narrow, x_narrow.data(), f.rows, f.features - 1, N4M_DTYPE_F64) == N4M_OK);
    std::vector<double> out_ok(static_cast<std::size_t>(f.rows * f.targets), 0.0);
    n4m_matrix_view_t out{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(
        &out, out_ok.data(), f.rows, f.targets, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(f.ctx, f.model, &X_narrow, &out) == N4M_ERR_SHAPE_MISMATCH);

    destroy(f);
}

// --- Over-strided caller output buffer ---------------------------------------
// A column-major / strided output view of the correct (rows, cols) is accepted
// by the stride-aware boundary (write_value honours strides). Assert the
// strided write round-trips to the same values as the contiguous path.

void test_predict_strided_output_roundtrip() {
    Fitted f;
    fit_small(f);
    n4m_matrix_view_t X{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, f.X.data(), f.rows, f.features, N4M_DTYPE_F64) == N4M_OK);

    // Contiguous reference predictions.
    std::vector<double> ref(static_cast<std::size_t>(f.rows * f.targets), 0.0);
    n4m_matrix_view_t out_ref{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&out_ref, ref.data(), f.rows, f.targets, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(f.ctx, f.model, &X, &out_ref) == N4M_OK);

    // Over-strided output: a (rows x targets) view embedded in a wider buffer
    // with row_stride = 4 (targets == 1). Strides are in elements.
    const std::int64_t row_stride = 4;
    std::vector<double> wide(static_cast<std::size_t>(f.rows * row_stride), -999.0);
    n4m_matrix_view_t out_strided{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_strided(
        &out_strided, wide.data(), f.rows, f.targets, row_stride, 1, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(&out_strided) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(f.ctx, f.model, &X, &out_strided) == N4M_OK);
    for (std::int64_t i = 0; i < f.rows; ++i) {
        const double got = wide[static_cast<std::size_t>(i * row_stride)];
        N4M_TEST_REQUIRE(got == ref[static_cast<std::size_t>(i)]);
    }

    destroy(f);
}

// --- Negative stride on a view is rejected by validate -----------------------

void test_invalid_stride_rejected() {
    double buf[6] = {1, 2, 3, 4, 5, 6};
    n4m_matrix_view_t v{};
    v.data = buf;
    v.rows = 2;
    v.cols = 3;
    v.row_stride = -3;   // illegal
    v.col_stride = 1;
    v.dtype = N4M_DTYPE_F64;
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(&v) == N4M_ERR_STRIDE_INVALID);

    // Zero stride on a non-degenerate dimension is also invalid.
    v.row_stride = 0;
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(&v) == N4M_ERR_STRIDE_INVALID);

    // Validate of a NULL view pointer.
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(nullptr) == N4M_ERR_NULL_POINTER);

    // Non-NULL view with NULL data on a non-empty matrix.
    v.row_stride = 3;
    v.data = nullptr;
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(&v) == N4M_ERR_NULL_POINTER);
}

// --- dtype mismatch on fit (I32 X where a float is required) ------------------

void test_fit_dtype_mismatch() {
    n4m_context_t* ctx = nullptr;
    n4m_config_t*  cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 1) == N4M_OK);

    std::vector<std::int32_t> xi(15, 1);
    std::vector<double> y(5, 1.0);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, xi.data(), 5, 3, N4M_DTYPE_I32) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y.data(), 5, 1, N4M_DTYPE_F64) == N4M_OK);
    n4m_model_t* model = nullptr;
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, &X, &Y, &model) == N4M_ERR_DTYPE_MISMATCH);
    N4M_TEST_REQUIRE(model == nullptr);

    // NaN in X is a value error, not a dtype error.
    std::vector<double> xn(15, 0.1);
    xn[0] = std::nan("");
    n4m_matrix_view_t Xn{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Xn, xn.data(), 5, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, &Xn, &Y, &model) == N4M_ERR_INVALID_ARGUMENT);

    // Mismatched X/Y row counts -> SHAPE_MISMATCH.
    std::vector<double> xok(15, 0.1);
    n4m_matrix_view_t Xok{}, Yshort{};
    std::vector<double> y4(4, 1.0);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Xok, xok.data(), 5, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Yshort, y4.data(), 4, 1, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, &Xok, &Yshort, &model) == N4M_ERR_SHAPE_MISMATCH);

    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

// --- Degenerate / zero dims --------------------------------------------------

void test_zero_dims() {
    // A 0x0 empty view (NULL data permitted) validates OK per the §3 rules.
    n4m_matrix_view_t empty{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&empty, nullptr, 0, 0, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_validate(&empty) == N4M_OK);

    // Negative dims are rejected at init time.
    n4m_matrix_view_t neg{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&neg, nullptr, -1, 3, N4M_DTYPE_F64) == N4M_ERR_INVALID_ARGUMENT);

    // UNKNOWN dtype is rejected at init time.
    double d = 1.0;
    n4m_matrix_view_t bad_dtype{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&bad_dtype, &d, 1, 1, N4M_DTYPE_UNKNOWN) == N4M_ERR_INVALID_ARGUMENT);
}

// --- Double free / use-after-free-style ownership safety ----------------------

void test_double_free_is_safe() {
    Fitted f;
    fit_small(f);
    n4m_array_t* arr = nullptr;
    N4M_TEST_REQUIRE(n4m_model_get_array(f.ctx, f.model, N4M_MODEL_COEFFICIENTS, &arr) == N4M_OK);
    N4M_TEST_REQUIRE(arr != nullptr);
    n4m_array_free(arr);
    // A second free of the same pointer is documented as undefined for a
    // dangling pointer, so we only assert that freeing NULL (the safe idiom) is
    // a no-op. Re-freeing the now-dangling handle is intentionally NOT done.
    n4m_array_free(nullptr);
    destroy(f);
}

// --- Error buffer is invalidated by the next call ----------------------------

void test_error_buffer_lifecycle() {
    n4m_context_t* ctx = nullptr;
    n4m_config_t*  cfg = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_create(&cfg) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(cfg, 1) == N4M_OK);

    // Fresh context: last_error is the empty string.
    const char* fresh = n4m_context_last_error(ctx);
    N4M_TEST_REQUIRE(fresh != nullptr);
    N4M_TEST_REQUIRE(fresh[0] == '\0');

    // Trigger an error and capture a *copy* of the message.
    std::vector<std::int32_t> xi(15, 1);
    std::vector<double> y(5, 1.0);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, xi.data(), 5, 3, N4M_DTYPE_I32) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, y.data(), 5, 1, N4M_DTYPE_F64) == N4M_OK);
    n4m_model_t* model = nullptr;
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, &X, &Y, &model) == N4M_ERR_DTYPE_MISMATCH);
    const std::string after_error = n4m_context_last_error(ctx);
    N4M_TEST_REQUIRE(!after_error.empty());

    // A subsequent successful call clears the error: the documented contract is
    // that the pointer is invalidated by the next call. After a clean fit, the
    // error buffer reads empty again. Use genuinely varying X/Y so the fit is
    // numerically well-posed (constant data would itself raise an error).
    std::vector<double> xok = {0.1, 0.2, 0.3,
                               0.4, 0.1, 0.6,
                               0.7, 0.8, 0.2,
                               0.2, 0.5, 0.9,
                               0.6, 0.3, 0.1};
    std::vector<double> yok = {1.0, 2.0, 3.0, 2.5, 1.5};
    n4m_matrix_view_t Xok{}, Yok{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Xok, xok.data(), 5, 3, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Yok, yok.data(), 5, 1, N4M_DTYPE_F64) == N4M_OK);
    n4m_model_t* good = nullptr;
    N4M_TEST_REQUIRE(n4m_model_fit(ctx, cfg, &Xok, &Yok, &good) == N4M_OK);
    const char* after_ok = n4m_context_last_error(ctx);
    N4M_TEST_REQUIRE(after_ok != nullptr);
    N4M_TEST_REQUIRE(after_ok[0] == '\0');

    // Explicit clear is a no-op on an already-clear buffer and on NULL.
    n4m_context_clear_error(ctx);
    n4m_context_clear_error(nullptr);

    // last_error on a NULL context returns a static "" (never NULL).
    const char* null_err = n4m_context_last_error(nullptr);
    N4M_TEST_REQUIRE(null_err != nullptr);
    N4M_TEST_REQUIRE(null_err[0] == '\0');

    n4m_model_destroy(good);
    n4m_config_destroy(cfg);
    n4m_context_destroy(ctx);
}

// --- N4MM fitted-model serialization contract -------------------------------

void test_model_serialization_contract() {
    Fitted f;
    fit_small(f);

    std::size_t payload_size = 0;
    N4M_TEST_REQUIRE(n4m_model_export_size(f.model, &payload_size) == N4M_OK);
    N4M_TEST_REQUIRE(payload_size > 28U);  // 20-byte header plus checksum.

    std::vector<unsigned char> payload(payload_size, 0U);
    std::size_t written = 0;
    N4M_TEST_REQUIRE(n4m_model_export_to_buffer(
                         f.model, payload.data(), payload.size(), &written) == N4M_OK);
    N4M_TEST_REQUIRE(written == payload.size());
    N4M_TEST_REQUIRE(std::memcmp(payload.data(), N4M_SERIALIZATION_MAGIC, 4U) == 0);
    N4M_TEST_REQUIRE(std::memcmp(payload.data(), "N4MM", 4U) == 0);

    std::uint32_t format = 0;
    std::uint32_t writer_major = 0;
    std::uint32_t writer_minor = 0;
    std::uint32_t writer_patch = 0;
    N4M_TEST_REQUIRE(n4m_serialization_inspect(
                         payload.data(), payload.size(), &format, &writer_major,
                         &writer_minor, &writer_patch) == N4M_OK);
    // A PLS fit records its component resolution, hence format 3.
    N4M_TEST_REQUIRE(format == N4M_SERIALIZATION_FORMAT_VERSION_V3);
    N4M_TEST_REQUIRE(writer_major == n4m_get_abi_version_major());
    N4M_TEST_REQUIRE(writer_minor == n4m_get_abi_version_minor());
    N4M_TEST_REQUIRE(writer_patch == n4m_get_abi_version_patch());

    n4m_serialized_model_info_v1_t info{};
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         payload.data(), payload.size(), &info) == N4M_OK);
    N4M_TEST_REQUIRE(info.schema_version == N4M_SERIALIZED_MODEL_INFO_SCHEMA_V1);
    N4M_TEST_REQUIRE(info.format_version == N4M_SERIALIZATION_FORMAT_VERSION_V3);
    N4M_TEST_REQUIRE(info.writer_abi_major == n4m_get_abi_version_major());
    N4M_TEST_REQUIRE(info.writer_abi_minor == n4m_get_abi_version_minor());
    N4M_TEST_REQUIRE(info.writer_abi_patch == n4m_get_abi_version_patch());
    N4M_TEST_REQUIRE(info.algorithm == N4M_ALGO_PLS_REGRESSION);
    N4M_TEST_REQUIRE(info.solver == N4M_SOLVER_NIPALS);
    N4M_TEST_REQUIRE(info.deflation == N4M_DEFLATION_REGRESSION);
    N4M_TEST_REQUIRE(info.training_samples == 5);
    N4M_TEST_REQUIRE(info.n_features == 3);
    N4M_TEST_REQUIRE(info.n_targets == 1);
    N4M_TEST_REQUIRE(info.n_components == 2);
    N4M_TEST_REQUIRE(info.reserved0 == 0U);
    N4M_TEST_REQUIRE(info.capabilities ==
                     (N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT |
                      N4M_SERIALIZED_MODEL_CAPABILITY_TRANSFORM));

    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         nullptr, payload.size(), &info) == N4M_ERR_NULL_POINTER);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         payload.data(), payload.size(), nullptr) == N4M_ERR_NULL_POINTER);

    // Magic corruption is rejected before any model allocation.
    std::vector<unsigned char> corrupt_magic = payload;
    corrupt_magic[0] = static_cast<unsigned char>(corrupt_magic[0] ^ 0xffU);
    n4m_model_t* imported = nullptr;
    N4M_TEST_REQUIRE(n4m_model_import_from_buffer(
                         f.ctx, corrupt_magic.data(), corrupt_magic.size(),
                         &imported) == N4M_ERR_CORRUPT_BUFFER);
    N4M_TEST_REQUIRE(imported == nullptr);
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         corrupt_magic.data(), corrupt_magic.size(), &info) ==
                     N4M_ERR_CORRUPT_BUFFER);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    std::vector<unsigned char> flipped = payload;
    flipped[80] = static_cast<unsigned char>(flipped[80] ^ 0x01U);
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         flipped.data(), flipped.size(), &info) ==
                     N4M_ERR_CORRUPT_BUFFER);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         payload.data(), payload.size() - 1U, &info) ==
                     N4M_ERR_CORRUPT_BUFFER);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    // A future wire-format version is rejected independently of its checksum.
    std::vector<unsigned char> future_format = payload;
    write_u32_le(future_format, 4U, N4M_SERIALIZATION_FORMAT_VERSION + 1U);
    N4M_TEST_REQUIRE(n4m_model_import_from_buffer(
                         f.ctx, future_format.data(), future_format.size(),
                         &imported) == N4M_ERR_VERSION_INCOMPATIBLE);
    N4M_TEST_REQUIRE(imported == nullptr);
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         future_format.data(), future_format.size(), &info) ==
                     N4M_ERR_VERSION_INCOMPATIBLE);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    // An unknown, checksummed recipe is not allowed to claim capabilities.
    std::vector<unsigned char> unknown_algorithm = payload;
    write_u32_le(unknown_algorithm, 20U, 0xffffffffU);
    const std::size_t unknown_checksum_offset =
        unknown_algorithm.size() - sizeof(std::uint64_t);
    write_u64_le(unknown_algorithm, unknown_checksum_offset,
                 fnv1a64_prefix(unknown_algorithm, unknown_checksum_offset));
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         unknown_algorithm.data(), unknown_algorithm.size(), &info) ==
                     N4M_ERR_UNSUPPORTED);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    std::vector<unsigned char> unknown_solver = payload;
    write_u32_le(unknown_solver, 24U, 0xffffffffU);
    const std::size_t unknown_solver_checksum_offset =
        unknown_solver.size() - sizeof(std::uint64_t);
    write_u64_le(unknown_solver, unknown_solver_checksum_offset,
                 fnv1a64_prefix(unknown_solver, unknown_solver_checksum_offset));
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         unknown_solver.data(), unknown_solver.size(), &info) ==
                     N4M_ERR_UNSUPPORTED);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    std::vector<unsigned char> unknown_deflation = payload;
    write_u32_le(unknown_deflation, 28U, 0xffffffffU);
    const std::size_t unknown_deflation_checksum_offset =
        unknown_deflation.size() - sizeof(std::uint64_t);
    write_u64_le(unknown_deflation, unknown_deflation_checksum_offset,
                 fnv1a64_prefix(unknown_deflation, unknown_deflation_checksum_offset));
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         unknown_deflation.data(), unknown_deflation.size(), &info) ==
                     N4M_ERR_UNSUPPORTED);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    // A valid checksum cannot hide an inconsistent length-delimited section.
    std::vector<unsigned char> invalid_shape = payload;
    write_u64_le(invalid_shape, 96U, 4U);  // x_mean must contain n_features (=3).
    const std::size_t invalid_shape_checksum_offset =
        invalid_shape.size() - sizeof(std::uint64_t);
    write_u64_le(invalid_shape, invalid_shape_checksum_offset,
                 fnv1a64_prefix(invalid_shape, invalid_shape_checksum_offset));
    std::memset(&info, 0xa5, sizeof(info));
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         invalid_shape.data(), invalid_shape.size(), &info) ==
                     N4M_ERR_CORRUPT_BUFFER);
    N4M_TEST_REQUIRE(serialized_info_is_zero(info));

    // Format 3 ends with [u64 1][f64 resolution][u64 a][a f64 flags]
    // [u32 pipeline flag] before the checksum (a = 2 here). A valid checksum
    // cannot hide an invalid resolution, flag or pipeline marker.
    {
        const std::size_t checksum_at = payload.size() - sizeof(std::uint64_t);
        const std::size_t pipeline_flag_at = checksum_at - sizeof(std::uint32_t);
        const std::size_t flags_at = pipeline_flag_at - 2U * sizeof(double);
        const std::size_t resolution_at = flags_at - sizeof(std::uint64_t) - sizeof(double);
        const auto f64_bits = [](double value) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        };
        const std::pair<std::size_t, std::uint64_t> tampers[] = {
            {resolution_at, f64_bits(-1.0)},
            {resolution_at, f64_bits(std::numeric_limits<double>::infinity())},
            {resolution_at, f64_bits(-0.0)},
            {flags_at, f64_bits(0.5)},
            {flags_at + sizeof(double), f64_bits(-0.0)},
            {resolution_at - sizeof(std::uint64_t), 2U},
            {flags_at - sizeof(std::uint64_t), 3U},
        };
        for (const auto& [offset, value] : tampers) {
            std::vector<unsigned char> tampered = payload;
            write_u64_le(tampered, offset, value);
            write_u64_le(tampered, checksum_at, fnv1a64_prefix(tampered, checksum_at));
            std::memset(&info, 0xa5, sizeof(info));
            N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                                 tampered.data(), tampered.size(), &info) ==
                             N4M_ERR_CORRUPT_BUFFER);
            N4M_TEST_REQUIRE(serialized_info_is_zero(info));
            N4M_TEST_REQUIRE(n4m_model_import_from_buffer(
                                 f.ctx, tampered.data(), tampered.size(), &imported) ==
                             N4M_ERR_CORRUPT_BUFFER);
            N4M_TEST_REQUIRE(imported == nullptr);
        }
        std::vector<unsigned char> bad_pipeline_flag = payload;
        write_u32_le(bad_pipeline_flag, pipeline_flag_at, 2U);
        write_u64_le(bad_pipeline_flag, checksum_at,
                     fnv1a64_prefix(bad_pipeline_flag, checksum_at));
        N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                             bad_pipeline_flag.data(), bad_pipeline_flag.size(), &info) ==
                         N4M_ERR_CORRUPT_BUFFER);
        // A pipeline flag of 1 without the pipeline block is truncated.
        write_u32_le(bad_pipeline_flag, pipeline_flag_at, 1U);
        write_u64_le(bad_pipeline_flag, checksum_at,
                     fnv1a64_prefix(bad_pipeline_flag, checksum_at));
        N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                             bad_pipeline_flag.data(), bad_pipeline_flag.size(), &info) ==
                         N4M_ERR_CORRUPT_BUFFER);
    }

    // Inspection exposes the writer ABI even when import refuses the model.
    for (const auto minor : {writer_minor - 1U, writer_minor + 1U}) {
        auto skew = payload;
        write_u32_le(skew, 12U, minor);
        const auto end = skew.size() - sizeof(std::uint64_t);
        write_u64_le(skew, end, fnv1a64_prefix(skew, end));
        N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(skew.data(), skew.size(), &info) ==
                         N4M_OK);
        N4M_TEST_REQUIRE(info.writer_abi_minor == minor);
        N4M_TEST_REQUIRE(n4m_model_import_from_buffer(f.ctx, skew.data(), skew.size(), &imported) ==
                         N4M_ERR_VERSION_INCOMPATIBLE);
        N4M_TEST_REQUIRE(imported == nullptr);
        if (minor < writer_minor)
            N4M_TEST_REQUIRE(std::string(n4m_context_last_error(f.ctx)) ==
                             "the model was saved by an earlier release of Methods: fit it again");
    }
    destroy(f);
}

// --- Verified affine-import contract ----------------------------------------

void test_imported_linear_predictor_contract() {
    n4m_context_t* ctx = nullptr;
    N4M_TEST_REQUIRE(n4m_context_create(&ctx) == N4M_OK);

    // y_0 = 1.5 + 2*x_0 - x_1; y_1 = -2 + .5*x_0 + 3*x_1.
    const std::vector<double> coefficients{2.0, 0.5, -1.0, 3.0};
    const std::vector<double> intercept{1.5, -2.0};
    n4m_linear_predictor_spec_t spec{};
    spec.source_training_samples = 17;
    spec.n_features = 2;
    spec.n_targets = 2;
    spec.coefficients = coefficients.data();
    spec.intercept = intercept.data();

    n4m_model_t* model = nullptr;
    N4M_TEST_REQUIRE(n4m_model_import_linear_predictor(ctx, &spec, &model) == N4M_OK);
    N4M_TEST_REQUIRE(model != nullptr);
    int32_t components = -1;
    N4M_TEST_REQUIRE(n4m_model_get_n_components(model, &components) == N4M_OK);
    N4M_TEST_REQUIRE(components == 0);

    std::vector<double> input{1.0, 4.0, -2.0, 3.0};
    std::vector<double> output(4, 0.0);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, input.data(), 2, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, output.data(), 2, 2, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_predict(ctx, model, &X, &Y) == N4M_OK);
    N4M_TEST_REQUIRE(std::fabs(output[0] - (-0.5)) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(output[1] - 10.5) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(output[2] - (-5.5)) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(output[3] - 6.0) < 1e-15);

    // There is no latent decomposition to reconstruct or expose.
    std::vector<double> scores(2, 0.0);
    n4m_matrix_view_t T{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&T, scores.data(), 2, 1, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_model_transform(ctx, model, &X, &T) == N4M_ERR_UNSUPPORTED);

    std::size_t bytes = 0;
    N4M_TEST_REQUIRE(n4m_model_export_size(model, &bytes) == N4M_OK);
    std::vector<unsigned char> payload(bytes, 0U);
    std::size_t written = 0;
    N4M_TEST_REQUIRE(n4m_model_export_to_buffer(model, payload.data(), payload.size(), &written) == N4M_OK);
    N4M_TEST_REQUIRE(written == bytes);
    n4m_serialized_model_info_v1_t info{};
    N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(
                         payload.data(), payload.size(), &info) == N4M_OK);
    N4M_TEST_REQUIRE(info.schema_version == N4M_SERIALIZED_MODEL_INFO_SCHEMA_V1);
    N4M_TEST_REQUIRE(info.algorithm == N4M_ALGO_IMPORTED_LINEAR_PREDICTOR);
    N4M_TEST_REQUIRE(info.solver == N4M_SOLVER_NIPALS);
    N4M_TEST_REQUIRE(info.deflation == N4M_DEFLATION_REGRESSION);
    N4M_TEST_REQUIRE(info.training_samples == 17);
    N4M_TEST_REQUIRE(info.n_features == 2);
    N4M_TEST_REQUIRE(info.n_targets == 2);
    N4M_TEST_REQUIRE(info.n_components == 0);
    N4M_TEST_REQUIRE(info.capabilities ==
                     (N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT |
                      N4M_SERIALIZED_MODEL_CAPABILITY_AFFINE));
    n4m_model_t* restored = nullptr;
    N4M_TEST_REQUIRE(n4m_model_import_from_buffer(ctx, payload.data(), payload.size(), &restored) == N4M_OK);
    std::fill(output.begin(), output.end(), 0.0);
    N4M_TEST_REQUIRE(n4m_model_predict(ctx, restored, &X, &Y) == N4M_OK);
    N4M_TEST_REQUIRE(std::fabs(output[0] - (-0.5)) < 1e-15);
    N4M_TEST_REQUIRE(std::fabs(output[3] - 6.0) < 1e-15);

    std::vector<double> non_finite = coefficients;
    non_finite[0] = std::numeric_limits<double>::quiet_NaN();
    spec.coefficients = non_finite.data();
    n4m_model_t* rejected = reinterpret_cast<n4m_model_t*>(0x1);
    N4M_TEST_REQUIRE(n4m_model_import_linear_predictor(ctx, &spec, &rejected) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(rejected == nullptr);

    n4m_model_destroy(restored);
    n4m_model_destroy(model);

    // Source formats that omit the training-row count remain representable;
    // prediction semantics do not depend on a fabricated provenance value.
    spec.source_training_samples = 0;
    spec.coefficients = coefficients.data();
    n4m_model_t* unknown_count = nullptr;
    N4M_TEST_REQUIRE(n4m_model_import_linear_predictor(ctx, &spec, &unknown_count) == N4M_OK);
    n4m_model_destroy(unknown_count);
    n4m_context_destroy(ctx);
}

// The threshold has a public setter, and a sparse PLS model reloads from its
// N4MM bytes with its predictions and its latent vectors.
void test_sparse_model_threshold_and_serialization() {
    Fitted f;
    fit_small(f);
    N4M_TEST_REQUIRE(n4m_config_set_sparsity_lambda(f.cfg, -0.1) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_config_set_sparsity_lambda(
                         f.cfg, std::numeric_limits<double>::quiet_NaN()) == N4M_ERR_INVALID_ARGUMENT);
    N4M_TEST_REQUIRE(n4m_config_set_sparsity_lambda(f.cfg, 0.9) == N4M_OK);
    double lambda = 0.0;
    N4M_TEST_REQUIRE(n4m_config_get_sparsity_lambda(f.cfg, &lambda) == N4M_OK && lambda == 0.9);
    N4M_TEST_REQUIRE(n4m_config_set_algorithm(f.cfg, N4M_ALGO_SPARSE_PLS) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_solver(f.cfg, N4M_SOLVER_SIMPLS) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_config_set_n_components(f.cfg, 1) == N4M_OK);
    n4m_matrix_view_t X{}, Y{};
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&X, f.X.data(), f.rows, f.features, N4M_DTYPE_F64) == N4M_OK);
    N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&Y, f.Y.data(), f.rows, f.targets, N4M_DTYPE_F64) == N4M_OK);
    for (const int32_t legacy : {0, 1}) {
        N4M_TEST_REQUIRE(n4m_config_set_sparse_simpls_legacy(f.cfg, legacy) == N4M_OK);
        N4M_TEST_REQUIRE(n4m_config_set_sparsity_lambda(f.cfg, legacy != 0 ? 0.05 : 0.9) == N4M_OK);
        n4m_model_t* sparse = nullptr;
        N4M_TEST_REQUIRE(n4m_model_fit(f.ctx, f.cfg, &X, &Y, &sparse) == N4M_OK);
        std::size_t size = 0, written = 0;
        N4M_TEST_REQUIRE(n4m_model_export_size(sparse, &size) == N4M_OK);
        std::vector<unsigned char> payload(size);
        N4M_TEST_REQUIRE(n4m_model_export_to_buffer(sparse, payload.data(), size, &written) == N4M_OK);
        n4m_serialized_model_info_v1_t info{};
        N4M_TEST_REQUIRE(n4m_serialization_inspect_model_v1(payload.data(), size, &info) == N4M_OK);
        N4M_TEST_REQUIRE(info.capabilities == (N4M_SERIALIZED_MODEL_CAPABILITY_PREDICT |
                                              N4M_SERIALIZED_MODEL_CAPABILITY_TRANSFORM));
        n4m_model_t* restored = nullptr;
        N4M_TEST_REQUIRE(n4m_model_import_from_buffer(f.ctx, payload.data(), size, &restored) == N4M_OK);

        const std::size_t rows = static_cast<std::size_t>(f.rows);
        std::vector<double> expected(rows), observed(rows), scores(rows);
        n4m_matrix_view_t out{};
        const auto apply = [&](const n4m_model_t* model, bool predict, std::vector<double>& to) {
            N4M_TEST_REQUIRE(n4m_matrix_view_init_rowmajor(&out, to.data(), f.rows, 1, N4M_DTYPE_F64) == N4M_OK);
            N4M_TEST_REQUIRE((predict ? n4m_model_predict : n4m_model_transform)(f.ctx, model, &X, &out) == N4M_OK);
        };
        apply(sparse, false, expected);
        apply(restored, false, scores);
        N4M_TEST_REQUIRE(expected == scores);
        apply(sparse, true, expected);
        apply(restored, true, observed);
        N4M_TEST_REQUIRE(expected == observed);

        if (legacy == 0) {
            // One component: the predictions are the response mean plus the
            // least-squares slope of the response on the score.
            double y_mean = 0.0, ty = 0.0, tt = 0.0;
            for (std::size_t i = 0; i < rows; ++i) y_mean += f.Y[i] / static_cast<double>(rows);
            for (std::size_t i = 0; i < rows; ++i) { ty += scores[i] * f.Y[i]; tt += scores[i] * scores[i]; }
            for (std::size_t i = 0; i < rows; ++i)
                N4M_TEST_REQUIRE(std::fabs(y_mean + scores[i] * ty / tt - expected[i]) < 1e-10);
            // A dropped feature has a zero coefficient and a zero rotation.
            n4m_array_t *coefficients = nullptr, *rotations = nullptr;
            N4M_TEST_REQUIRE(n4m_model_get_array(f.ctx, sparse, N4M_MODEL_COEFFICIENTS, &coefficients) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_model_get_array(f.ctx, sparse, N4M_MODEL_ROTATIONS_R, &rotations) == N4M_OK);
            n4m_matrix_view_t beta{}, r{};
            N4M_TEST_REQUIRE(n4m_array_view(coefficients, &beta) == N4M_OK);
            N4M_TEST_REQUIRE(n4m_array_view(rotations, &r) == N4M_OK);
            int zeros = 0;
            for (std::int64_t j = 0; j < f.features; ++j) {
                const bool dropped = static_cast<const double*>(beta.data)[j] == 0.0;
                N4M_TEST_REQUIRE(dropped == (static_cast<const double*>(r.data)[j] == 0.0));
                zeros += dropped ? 1 : 0;
            }
            N4M_TEST_REQUIRE(zeros > 0);
            n4m_array_free(coefficients);
            n4m_array_free(rotations);
        }
        n4m_model_destroy(sparse);
        n4m_model_destroy(restored);
    }
    destroy(f);
}

}  // namespace

void register_c_abi_memory_tests(n4m_testing::Runner& r) {
    r.run("c_abi_memory/null_pointer_contracts",       test_null_pointer_contracts);
    r.run("c_abi_memory/predict_output_shape_mismatch", test_predict_output_shape_mismatch);
    r.run("c_abi_memory/predict_strided_output",        test_predict_strided_output_roundtrip);
    r.run("c_abi_memory/invalid_stride_rejected",       test_invalid_stride_rejected);
    r.run("c_abi_memory/fit_dtype_mismatch",            test_fit_dtype_mismatch);
    r.run("c_abi_memory/zero_dims",                     test_zero_dims);
    r.run("c_abi_memory/double_free_is_safe",           test_double_free_is_safe);
    r.run("c_abi_memory/error_buffer_lifecycle",        test_error_buffer_lifecycle);
    r.run("c_abi_memory/model_serialization_contract",  test_model_serialization_contract);
    r.run("c_abi_memory/sparse_model_threshold",        test_sparse_model_threshold_and_serialization);
    r.run("c_abi_memory/imported_linear_predictor_contract", test_imported_linear_predictor_contract);
}
