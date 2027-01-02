/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* cpp/include/n4m/transform/wavelet.h — transform.wavelet methods (ABI 2.0). */
#ifndef N4M_TRANSFORM_WAVELET_H
#define N4M_TRANSFORM_WAVELET_H
#include "n4m/n4m.h"   /* shared infra: status, matrix view, context, N4M_API */

#ifdef __cplusplus
extern "C" {
#endif

typedef enum n4m_pp_wavelet_family_t {
    N4M_PP_WAVELET_HAAR  = 0,
    N4M_PP_WAVELET_DB4   = 1,
    N4M_PP_WAVELET_SYM4  = 2,
    N4M_PP_WAVELET_COIF1 = 3,
    N4M_PP_WAVELET_DB2   = 4,
    N4M_PP_WAVELET_BIOR1_1 = 5,
    N4M_PP_WAVELET_BIOR1_3 = 6,
    N4M_PP_WAVELET_BIOR1_5 = 7,
    N4M_PP_WAVELET_BIOR2_2 = 8,
    N4M_PP_WAVELET_BIOR2_4 = 9,
    N4M_PP_WAVELET_BIOR2_6 = 10,
    N4M_PP_WAVELET_BIOR2_8 = 11,
    N4M_PP_WAVELET_BIOR3_1 = 12,
    N4M_PP_WAVELET_BIOR3_3 = 13,
    N4M_PP_WAVELET_BIOR3_5 = 14,
    N4M_PP_WAVELET_BIOR3_7 = 15,
    N4M_PP_WAVELET_BIOR3_9 = 16,
    N4M_PP_WAVELET_BIOR4_4 = 17,
    N4M_PP_WAVELET_BIOR5_5 = 18,
    N4M_PP_WAVELET_BIOR6_8 = 19,
    N4M_PP_WAVELET_COIF2 = 20,
    N4M_PP_WAVELET_COIF3 = 21,
    N4M_PP_WAVELET_COIF4 = 22,
    N4M_PP_WAVELET_COIF5 = 23,
    N4M_PP_WAVELET_COIF6 = 24,
    N4M_PP_WAVELET_COIF7 = 25,
    N4M_PP_WAVELET_COIF8 = 26,
    N4M_PP_WAVELET_COIF9 = 27,
    N4M_PP_WAVELET_COIF10 = 28,
    N4M_PP_WAVELET_COIF11 = 29,
    N4M_PP_WAVELET_COIF12 = 30,
    N4M_PP_WAVELET_COIF13 = 31,
    N4M_PP_WAVELET_COIF14 = 32,
    N4M_PP_WAVELET_COIF15 = 33,
    N4M_PP_WAVELET_COIF16 = 34,
    N4M_PP_WAVELET_COIF17 = 35,
    N4M_PP_WAVELET_DB1 = 36,
    N4M_PP_WAVELET_DB3 = 37,
    N4M_PP_WAVELET_DB5 = 38,
    N4M_PP_WAVELET_DB6 = 39,
    N4M_PP_WAVELET_DB7 = 40,
    N4M_PP_WAVELET_DB8 = 41,
    N4M_PP_WAVELET_DB9 = 42,
    N4M_PP_WAVELET_DB10 = 43,
    N4M_PP_WAVELET_DB11 = 44,
    N4M_PP_WAVELET_DB12 = 45,
    N4M_PP_WAVELET_DB13 = 46,
    N4M_PP_WAVELET_DB14 = 47,
    N4M_PP_WAVELET_DB15 = 48,
    N4M_PP_WAVELET_DB16 = 49,
    N4M_PP_WAVELET_DB17 = 50,
    N4M_PP_WAVELET_DB18 = 51,
    N4M_PP_WAVELET_DB19 = 52,
    N4M_PP_WAVELET_DB20 = 53,
    N4M_PP_WAVELET_DB21 = 54,
    N4M_PP_WAVELET_DB22 = 55,
    N4M_PP_WAVELET_DB23 = 56,
    N4M_PP_WAVELET_DB24 = 57,
    N4M_PP_WAVELET_DB25 = 58,
    N4M_PP_WAVELET_DB26 = 59,
    N4M_PP_WAVELET_DB27 = 60,
    N4M_PP_WAVELET_DB28 = 61,
    N4M_PP_WAVELET_DB29 = 62,
    N4M_PP_WAVELET_DB30 = 63,
    N4M_PP_WAVELET_DB31 = 64,
    N4M_PP_WAVELET_DB32 = 65,
    N4M_PP_WAVELET_DB33 = 66,
    N4M_PP_WAVELET_DB34 = 67,
    N4M_PP_WAVELET_DB35 = 68,
    N4M_PP_WAVELET_DB36 = 69,
    N4M_PP_WAVELET_DB37 = 70,
    N4M_PP_WAVELET_DB38 = 71,
    N4M_PP_WAVELET_DMEY = 72,
    N4M_PP_WAVELET_RBIO1_1 = 73,
    N4M_PP_WAVELET_RBIO1_3 = 74,
    N4M_PP_WAVELET_RBIO1_5 = 75,
    N4M_PP_WAVELET_RBIO2_2 = 76,
    N4M_PP_WAVELET_RBIO2_4 = 77,
    N4M_PP_WAVELET_RBIO2_6 = 78,
    N4M_PP_WAVELET_RBIO2_8 = 79,
    N4M_PP_WAVELET_RBIO3_1 = 80,
    N4M_PP_WAVELET_RBIO3_3 = 81,
    N4M_PP_WAVELET_RBIO3_5 = 82,
    N4M_PP_WAVELET_RBIO3_7 = 83,
    N4M_PP_WAVELET_RBIO3_9 = 84,
    N4M_PP_WAVELET_RBIO4_4 = 85,
    N4M_PP_WAVELET_RBIO5_5 = 86,
    N4M_PP_WAVELET_RBIO6_8 = 87,
    N4M_PP_WAVELET_SYM2 = 88,
    N4M_PP_WAVELET_SYM3 = 89,
    N4M_PP_WAVELET_SYM5 = 90,
    N4M_PP_WAVELET_SYM6 = 91,
    N4M_PP_WAVELET_SYM7 = 92,
    N4M_PP_WAVELET_SYM8 = 93,
    N4M_PP_WAVELET_SYM9 = 94,
    N4M_PP_WAVELET_SYM10 = 95,
    N4M_PP_WAVELET_SYM11 = 96,
    N4M_PP_WAVELET_SYM12 = 97,
    N4M_PP_WAVELET_SYM13 = 98,
    N4M_PP_WAVELET_SYM14 = 99,
    N4M_PP_WAVELET_SYM15 = 100,
    N4M_PP_WAVELET_SYM16 = 101,
    N4M_PP_WAVELET_SYM17 = 102,
    N4M_PP_WAVELET_SYM18 = 103,
    N4M_PP_WAVELET_SYM19 = 104,
    N4M_PP_WAVELET_SYM20 = 105
} n4m_pp_wavelet_family_t;

typedef enum n4m_pp_wavelet_boundary_t {
    N4M_PP_WAVELET_BOUNDARY_PERIODIZATION = 0,
    N4M_PP_WAVELET_BOUNDARY_SYMMETRIC     = 1,
    N4M_PP_WAVELET_BOUNDARY_ZERO          = 2,
    N4M_PP_WAVELET_BOUNDARY_REFLECT       = 3
} n4m_pp_wavelet_boundary_t;

typedef enum n4m_pp_wavelet_threshold_t {
    N4M_PP_WAVELET_THRESHOLD_SOFT = 0,
    N4M_PP_WAVELET_THRESHOLD_HARD = 1
} n4m_pp_wavelet_threshold_t;

typedef enum n4m_pp_wavelet_noise_t {
    N4M_PP_WAVELET_NOISE_MEDIAN = 0,
    N4M_PP_WAVELET_NOISE_STD    = 1
} n4m_pp_wavelet_noise_t;

typedef enum n4m_pp_wavelet_features_entropy_t {
    N4M_PP_WAVELET_FEATURES_ENTROPY_ENERGY    = 0,
    N4M_PP_WAVELET_FEATURES_ENTROPY_HISTOGRAM = 1
} n4m_pp_wavelet_features_entropy_t;

typedef struct n4m_pp_wavelet_handle_t          n4m_pp_wavelet_handle_t;
typedef struct n4m_pp_haar_handle_t             n4m_pp_haar_handle_t;
typedef struct n4m_pp_wavelet_denoise_handle_t  n4m_pp_wavelet_denoise_handle_t;
typedef struct n4m_pp_wavelet_features_handle_t n4m_pp_wavelet_features_handle_t;
typedef struct n4m_pp_wavelet_pca_handle_t      n4m_pp_wavelet_pca_handle_t;
typedef struct n4m_pp_wavelet_svd_handle_t      n4m_pp_wavelet_svd_handle_t;

N4M_API n4m_status_t n4m_transform_wavelet_create(n4m_pp_wavelet_handle_t** out,
                                            n4m_pp_wavelet_family_t   family,
                                            n4m_pp_wavelet_boundary_t mode);
N4M_API void         n4m_transform_wavelet_destroy(n4m_pp_wavelet_handle_t* handle);
N4M_API n4m_status_t n4m_transform_wavelet_output_cols(
    const n4m_pp_wavelet_handle_t* handle,
    int64_t input_cols, int64_t* out_cols);
N4M_API n4m_status_t n4m_transform_wavelet_transform(
    const n4m_pp_wavelet_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);

N4M_API n4m_status_t n4m_transform_haar_create(n4m_pp_haar_handle_t** out);
N4M_API void         n4m_transform_haar_destroy(n4m_pp_haar_handle_t* handle);
N4M_API n4m_status_t n4m_transform_haar_output_cols(int64_t input_cols,
                                              int64_t* out_cols);
N4M_API n4m_status_t n4m_transform_haar_transform(const n4m_pp_haar_handle_t* handle,
                                            n4m_matrix_view_t X,
                                            n4m_matrix_view_t out);

N4M_API n4m_status_t n4m_transform_wavelet_denoise_create(
    n4m_pp_wavelet_denoise_handle_t** out,
    n4m_pp_wavelet_family_t    family,
    n4m_pp_wavelet_boundary_t  mode,
    int32_t                    level,
    n4m_pp_wavelet_threshold_t threshold_mode,
    n4m_pp_wavelet_noise_t     noise_estimator);
N4M_API void         n4m_transform_wavelet_denoise_destroy(
    n4m_pp_wavelet_denoise_handle_t* handle);
N4M_API n4m_status_t n4m_transform_wavelet_denoise_transform(
    const n4m_pp_wavelet_denoise_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);

N4M_API n4m_status_t n4m_transform_wavelet_features_create(
    n4m_pp_wavelet_features_handle_t** out,
    n4m_pp_wavelet_family_t   family,
    n4m_pp_wavelet_boundary_t mode,
    int32_t                   max_level);
N4M_API n4m_status_t n4m_transform_wavelet_features_create_ex(
    n4m_pp_wavelet_features_handle_t** out,
    n4m_pp_wavelet_family_t            family,
    n4m_pp_wavelet_boundary_t          mode,
    int32_t                            max_level,
    n4m_pp_wavelet_features_entropy_t  entropy_mode);
N4M_API void         n4m_transform_wavelet_features_destroy(
    n4m_pp_wavelet_features_handle_t* handle);
N4M_API n4m_status_t n4m_transform_wavelet_features_output_cols(
    const n4m_pp_wavelet_features_handle_t* handle,
    int64_t input_cols, int64_t* out_cols);
N4M_API n4m_status_t n4m_transform_wavelet_features_transform(
    const n4m_pp_wavelet_features_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);

N4M_API n4m_status_t n4m_transform_wavelet_pca_create(
    n4m_pp_wavelet_pca_handle_t** out,
    n4m_pp_wavelet_family_t   family,
    n4m_pp_wavelet_boundary_t mode,
    int32_t                   max_level,
    double                    n_components);
N4M_API void         n4m_transform_wavelet_pca_destroy(
    n4m_pp_wavelet_pca_handle_t* handle);
N4M_API n4m_status_t n4m_transform_wavelet_pca_fit(
    n4m_pp_wavelet_pca_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_wavelet_pca_transform(
    const n4m_pp_wavelet_pca_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_wavelet_pca_is_fitted(
    const n4m_pp_wavelet_pca_handle_t* handle, int* out_fitted);
N4M_API n4m_status_t n4m_transform_wavelet_pca_output_cols(
    const n4m_pp_wavelet_pca_handle_t* handle, int64_t* out_cols);

N4M_API n4m_status_t n4m_transform_wavelet_svd_create(
    n4m_pp_wavelet_svd_handle_t** out,
    n4m_pp_wavelet_family_t   family,
    n4m_pp_wavelet_boundary_t mode,
    int32_t                   max_level,
    double                    n_components);
N4M_API void         n4m_transform_wavelet_svd_destroy(
    n4m_pp_wavelet_svd_handle_t* handle);
N4M_API n4m_status_t n4m_transform_wavelet_svd_fit(
    n4m_pp_wavelet_svd_handle_t* handle, n4m_matrix_view_t X);
N4M_API n4m_status_t n4m_transform_wavelet_svd_transform(
    const n4m_pp_wavelet_svd_handle_t* handle,
    n4m_matrix_view_t X, n4m_matrix_view_t out);
N4M_API n4m_status_t n4m_transform_wavelet_svd_is_fitted(
    const n4m_pp_wavelet_svd_handle_t* handle, int* out_fitted);
N4M_API n4m_status_t n4m_transform_wavelet_svd_output_cols(
    const n4m_pp_wavelet_svd_handle_t* handle, int64_t* out_cols);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif /* N4M_TRANSFORM_WAVELET_H */
