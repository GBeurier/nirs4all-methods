# cpp/tests/CMakeLists.txt — Phase 0 test runner.
#
# Hand-rolled zero-dependency harness in harness.hpp + main.cpp.
# Each subsequent phase appends its test files to the source list.

add_executable(n4m_tests
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/preprocessing/scatter/snv.c
    main.cpp
    test_augmenters_noise_drift.cpp
    test_augmenters_phase17.cpp
    test_augmenters_edge_splines_random.cpp
    test_augmenters_wavelength_spectral.cpp
    test_aom_operator_pls_stack.cpp
    test_aom_ridge_blender.cpp
    test_aom_robust_hpo.cpp
    test_aom_selection.cpp
    test_aom_sweep.cpp
    test_fck.cpp
    test_filter_x_outlier.cpp
    test_filters_meta.cpp
    test_filters_y.cpp
    test_metrics.cpp
    test_models_pls.cpp
    test_models_extra.cpp
    test_pls_null_components.cpp
    test_moments.cpp
    test_ridge.cpp
    test_sweep.cpp
    test_c_abi_memory.cpp
    test_threading.cpp
    test_preprocessing_baselines.cpp
    test_preprocessing_feature_selection.cpp
    test_spectral_encoding.cpp
    test_preprocessing_orthogonalization.cpp
    test_preprocessing_resampling.cpp
    test_preprocessing_signal_conversion.cpp
    test_preprocessing_smoothing.cpp
    test_preprocessing_stateful.cpp
    test_preprocessing_stateless.cpp
    test_preprocessing_wavelets.cpp
    test_rng_pcg64.cpp
    test_rng_mt_r.cpp
    test_rng_engine.cpp
    # The RNG engines are internal core modules (hidden visibility in libn4m),
    # so the parity/golden tests compile them directly rather than linking
    # through n4m_c. rng_engine pulls pcg64 + ziggurat (its PCG64 dispatch arm).
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/common/rng_mt_r.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/common/rng_numpy_mt.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/common/rng_engine.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/common/rng_pcg64.c
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/common/ziggurat.c
    test_signal_type.cpp
    test_splitters.cpp
    test_optimization.cpp
    include_check_optimization.cpp
    include_check_optimization.c
    test_transfer_metrics.cpp)
target_link_libraries(n4m_tests PRIVATE n4m_c)
target_include_directories(n4m_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cpp/src
    ${PROJECT_BINARY_DIR}/generated)
# Pass the parity fixture directory so test_rng_pcg64.cpp can load the JSON
# without relying on a working directory. Quote-wrapping survives the CMake
# generator and ends up as a stringised C++ token at compile time.
target_compile_definitions(n4m_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures"
    $<$<BOOL:${N4M_ENABLE_UBSAN}>:N4M_UBSAN_BUILD=1>)
n4m_add_warnings(n4m_tests)

if(WIN32)
    add_custom_command(TARGET n4m_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:n4m_tests>
            $<TARGET_FILE_DIR:n4m_tests>
        COMMAND_EXPAND_LISTS)
endif()

add_test(NAME n4m_tests COMMAND n4m_tests)
add_executable(n4m_preflight_tests test_preflight.cpp)
target_link_libraries(n4m_preflight_tests PRIVATE n4m_c)
target_include_directories(n4m_preflight_tests PRIVATE ${CMAKE_SOURCE_DIR}/cpp/src)
add_test(NAME n4m_preflight_tests COMMAND n4m_preflight_tests)
add_executable(n4m_preflight_pca_scores_tests test_preflight_pca_scores.cpp)
target_link_libraries(n4m_preflight_pca_scores_tests PRIVATE n4m_c)
target_compile_definitions(n4m_preflight_pca_scores_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures")
add_test(NAME n4m_preflight_pca_scores_tests COMMAND n4m_preflight_pca_scores_tests)
add_executable(n4m_distributions_tests test_distributions.cpp
               ${PROJECT_SOURCE_DIR}/cpp/src/core/common/distributions.cpp)
target_include_directories(n4m_distributions_tests PRIVATE ${PROJECT_SOURCE_DIR}/cpp/src)
add_test(NAME n4m_distributions_tests COMMAND n4m_distributions_tests)
add_executable(n4m_variance_components_tests test_variance_components.cpp)
target_link_libraries(n4m_variance_components_tests PRIVATE n4m_c)
add_test(NAME n4m_variance_components_tests COMMAND n4m_variance_components_tests)
add_executable(n4m_preflight_robustness_tests test_preflight_robustness.cpp)
target_link_libraries(n4m_preflight_robustness_tests PRIVATE n4m_c)
add_test(NAME n4m_preflight_robustness_tests COMMAND n4m_preflight_robustness_tests)
add_executable(n4m_hdbscan_tests test_hdbscan.cpp)
target_link_libraries(n4m_hdbscan_tests PRIVATE n4m_c)
target_include_directories(n4m_hdbscan_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(n4m_hdbscan_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures")
add_test(NAME n4m_hdbscan_tests COMMAND n4m_hdbscan_tests)
add_executable(n4m_group_means_tests test_group_means.cpp)
target_link_libraries(n4m_group_means_tests PRIVATE n4m_c)
add_test(NAME n4m_group_means_tests COMMAND n4m_group_means_tests)

add_executable(n4m_permanova_tests test_permanova.cpp)
target_link_libraries(n4m_permanova_tests PRIVATE n4m_c)
target_include_directories(n4m_permanova_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(n4m_permanova_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures")
add_test(NAME n4m_permanova_tests COMMAND n4m_permanova_tests)
add_executable(n4m_domain_shift_tests test_domain_shift.cpp)
target_link_libraries(n4m_domain_shift_tests PRIVATE n4m_c)
target_include_directories(n4m_domain_shift_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(n4m_domain_shift_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures")
add_test(NAME n4m_domain_shift_tests COMMAND n4m_domain_shift_tests)
add_executable(n4m_cluster_matching_null_tests test_cluster_matching_null.cpp)
target_link_libraries(n4m_cluster_matching_null_tests PRIVATE n4m_c)
target_include_directories(n4m_cluster_matching_null_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(n4m_cluster_matching_null_tests PRIVATE
    N4M_PARITY_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/parity/fixtures")
add_test(NAME n4m_cluster_matching_null_tests COMMAND n4m_cluster_matching_null_tests)
add_executable(n4m_cluster_robustness_tests test_cluster_robustness.cpp)
target_link_libraries(n4m_cluster_robustness_tests PRIVATE n4m_c)
add_test(NAME n4m_cluster_robustness_tests COMMAND n4m_cluster_robustness_tests)
add_executable(n4m_vsn_tests test_vsn.cpp)
target_link_libraries(n4m_vsn_tests PRIVATE n4m_c)
add_test(NAME n4m_vsn_tests COMMAND n4m_vsn_tests)
add_executable(n4m_estimator_tests test_estimator.cpp)
target_link_libraries(n4m_estimator_tests PRIVATE n4m_c)
add_test(NAME n4m_estimator_tests COMMAND n4m_estimator_tests)
add_executable(n4m_interval_select_role_tests test_interval_select_role.cpp)
target_link_libraries(n4m_interval_select_role_tests PRIVATE n4m_c)
add_test(NAME n4m_interval_select_role_tests COMMAND n4m_interval_select_role_tests)
add_executable(n4m_role_pipeline_tests test_role_pipeline.cpp)
target_link_libraries(n4m_role_pipeline_tests PRIVATE n4m_c)
add_test(NAME n4m_role_pipeline_tests COMMAND n4m_role_pipeline_tests)
add_executable(n4m_multimodal_pipeline_tests test_multimodal_pipeline.cpp)
target_link_libraries(n4m_multimodal_pipeline_tests PRIVATE n4m_c)
n4m_add_warnings(n4m_multimodal_pipeline_tests)
add_test(NAME n4m_multimodal_pipeline_tests COMMAND n4m_multimodal_pipeline_tests)
set_tests_properties(n4m_multimodal_pipeline_tests PROPERTIES LABELS "abi;parity" TIMEOUT 30)
add_executable(n4m_multimodal_classifier_tests test_multimodal_classifier.cpp)
target_link_libraries(n4m_multimodal_classifier_tests PRIVATE n4m_c)
target_include_directories(n4m_multimodal_classifier_tests PRIVATE ${CMAKE_SOURCE_DIR}/cpp/src)
n4m_add_warnings(n4m_multimodal_classifier_tests)
add_test(NAME n4m_multimodal_classifier_tests COMMAND n4m_multimodal_classifier_tests)
set_tests_properties(n4m_multimodal_classifier_tests PROPERTIES LABELS "abi;parity;classification" TIMEOUT 60)
# Procedure results are compared field by field through the internal
# MethodResult layout.
add_executable(n4m_procedure_tests test_procedure.cpp)
target_link_libraries(n4m_procedure_tests PRIVATE n4m_c)
target_include_directories(n4m_procedure_tests PRIVATE ${CMAKE_SOURCE_DIR}/cpp/src)
add_test(NAME n4m_procedure_tests COMMAND n4m_procedure_tests)
# Diagnostic procedure roles over the dedicated statistics/clustering kernels:
# bitwise parity with the direct C entry points, plus refusals.
add_executable(n4m_statistics_procedure_tests test_statistics_procedures.cpp)
target_link_libraries(n4m_statistics_procedure_tests PRIVATE n4m_c)
target_include_directories(n4m_statistics_procedure_tests PRIVATE ${CMAKE_SOURCE_DIR}/cpp/src)
add_test(NAME n4m_statistics_procedure_tests COMMAND n4m_statistics_procedure_tests)
add_executable(n4m_finite_column_quantiles_tests test_finite_column_quantiles.c)
target_link_libraries(n4m_finite_column_quantiles_tests PRIVATE n4m_c)
# Keep the source C11, but link with the C++ driver: the instrumented C++
# library needs Clang's C++-only UBSan handlers (vptr/function checks), which
# the C driver does not link.
if(N4M_ENABLE_UBSAN)
    set_property(TARGET n4m_finite_column_quantiles_tests PROPERTY LINKER_LANGUAGE CXX)
endif()
if(NOT MSVC)
    target_link_libraries(n4m_finite_column_quantiles_tests PRIVATE m)
endif()
add_test(NAME n4m_finite_column_quantiles_tests COMMAND n4m_finite_column_quantiles_tests)
# ThreadSanitizer slows the complete native suite several-fold: its Debug run
# takes about 180 s on hosted runners, so the plain Debug bound timed it out
# intermittently (main included). Keep the hang guard, scaled for TSan.
if(N4M_ENABLE_TSAN)
    set(_n4m_tests_timeout 600)
else()
    set(_n4m_tests_timeout "$<IF:$<CONFIG:Debug>,180,60>")
endif()
set_tests_properties(n4m_tests PROPERTIES
    LABELS "smoke;abi;parity"
    TIMEOUT "${_n4m_tests_timeout}")

# Focused N4MM v2 model-pipeline contract. Kept separate so format changes can
# be gated without rerunning the complete native suite.
add_executable(n4m_model_pipeline_tests test_model_pipeline.cpp)
target_link_libraries(n4m_model_pipeline_tests PRIVATE n4m_c)
target_include_directories(n4m_model_pipeline_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cpp/src
    ${PROJECT_BINARY_DIR}/generated)
n4m_add_warnings(n4m_model_pipeline_tests)
add_test(NAME n4m_model_pipeline_tests COMMAND n4m_model_pipeline_tests)
set_tests_properties(n4m_model_pipeline_tests PROPERTIES
    LABELS "abi;parity"
    TIMEOUT 30)

# Standalone fitted N4MP preprocessing wire; distinct from model N4MM.
add_executable(n4m_preprocess_wire_tests test_preprocess_wire.cpp)
target_link_libraries(n4m_preprocess_wire_tests PRIVATE n4m_c)
target_include_directories(n4m_preprocess_wire_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cpp/src
    ${PROJECT_BINARY_DIR}/generated)
n4m_add_warnings(n4m_preprocess_wire_tests)
add_test(NAME n4m_preprocess_wire_tests COMMAND n4m_preprocess_wire_tests)
set_tests_properties(n4m_preprocess_wire_tests PROPERTIES LABELS "abi;parity" TIMEOUT 30)

# Focused additive ABI inspector contract. It constructs minimal canonical
# N4MM bytes directly, so this gate does not rerun model pipeline parity.
add_executable(n4m_serialized_pipeline_inspect_tests
    test_serialized_pipeline_inspect.cpp)
target_link_libraries(n4m_serialized_pipeline_inspect_tests PRIVATE n4m_c)
target_include_directories(n4m_serialized_pipeline_inspect_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cpp/src
    ${PROJECT_BINARY_DIR}/generated)
n4m_add_warnings(n4m_serialized_pipeline_inspect_tests)
add_test(NAME n4m_serialized_pipeline_inspect_tests
    COMMAND n4m_serialized_pipeline_inspect_tests)
set_tests_properties(n4m_serialized_pipeline_inspect_tests PROPERTIES
    LABELS "abi"
    TIMEOUT 30)

# Internal-primitive tests. The PCG64 bounded-integer + choice-without-
# replacement primitives are hidden in libn4m, so they are unreachable from
# n4m_tests (which links the shared lib). Link the static archive instead — a
# static link resolves hidden symbols and (per n4m_targets.cmake) already
# carries the optional OpenMP/BLAS/CUDA deps.
if(TARGET n4m_c_static)
    add_executable(n4m_approximate_core_tests test_approximate_core.cpp)
    target_link_libraries(n4m_approximate_core_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_approximate_core_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_approximate_core_tests)
    add_test(NAME n4m_approximate_core_tests COMMAND n4m_approximate_core_tests)
    set_tests_properties(n4m_approximate_core_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_genomic_core_tests test_genomic_core.cpp)
    target_link_libraries(n4m_genomic_core_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_genomic_core_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_genomic_core_tests)
    add_test(NAME n4m_genomic_core_tests COMMAND n4m_genomic_core_tests)
    set_tests_properties(n4m_genomic_core_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_mixed_inference_tests test_mixed_inference.cpp)
    target_link_libraries(n4m_mixed_inference_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_mixed_inference_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_mixed_inference_tests)
    add_test(NAME n4m_mixed_inference_tests COMMAND n4m_mixed_inference_tests)
    set_tests_properties(n4m_mixed_inference_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_mixed_core_tests test_mixed_core.cpp)
    target_link_libraries(n4m_mixed_core_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_mixed_core_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_mixed_core_tests)
    add_test(NAME n4m_mixed_core_tests COMMAND n4m_mixed_core_tests)
    set_tests_properties(n4m_mixed_core_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_sparse_tests test_sparse.cpp)
    target_link_libraries(n4m_sparse_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_sparse_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_sparse_tests)
    add_test(NAME n4m_sparse_tests COMMAND n4m_sparse_tests)
    set_tests_properties(n4m_sparse_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_mixed_equations_tests test_mixed_equations.cpp)
    target_link_libraries(n4m_mixed_equations_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_mixed_equations_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_mixed_equations_tests)
    add_test(NAME n4m_mixed_equations_tests COMMAND n4m_mixed_equations_tests)
    set_tests_properties(n4m_mixed_equations_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_mixed_field_tests test_mixed_field.cpp)
    target_link_libraries(n4m_mixed_field_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_mixed_field_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_mixed_field_tests)
    add_test(NAME n4m_mixed_field_tests COMMAND n4m_mixed_field_tests)
    set_tests_properties(n4m_mixed_field_tests PROPERTIES LABELS "parity" TIMEOUT 45)

    add_executable(n4m_internal_tests
        test_internal_rng_choice.cpp
        test_wavelet_banks.cpp
        test_banded_solver_penalty.cpp
        test_internal_draws.cpp
        test_uve_monte_carlo.cpp
        test_internal_cv.cpp
        test_internal_optimization.cpp
        test_internal_sweep.cpp
        test_internal_linalg.cpp
        test_internal_svd_degenerate.cpp
        test_internal_beta_quantile.cpp
        test_internal_method_result.cpp
        test_internal_presets.cpp)
    target_link_libraries(n4m_internal_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_internal_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    target_compile_definitions(n4m_internal_tests PRIVATE
        $<$<BOOL:${N4M_WITH_CUDA}>:N4M_USE_CUDA=1>)
    n4m_add_warnings(n4m_internal_tests)
    add_test(NAME n4m_internal_tests COMMAND n4m_internal_tests)
    set_tests_properties(n4m_internal_tests PROPERTIES
        LABELS "parity"
        TIMEOUT 60)
endif()

# Multibranch neural regressor probe: finite-difference gradients, learned
# weights, N4ME replay and strided inputs. The network kernel is internal
# (hidden in libn4m), so the probe links the static archive.
if(TARGET n4m_c_static)
    add_executable(n4m_multibranch_regressor_tests test_multibranch_regressor.cpp)
    target_link_libraries(n4m_multibranch_regressor_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_multibranch_regressor_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_multibranch_regressor_tests)
    add_test(NAME n4m_multibranch_regressor_tests COMMAND n4m_multibranch_regressor_tests)
    set_tests_properties(n4m_multibranch_regressor_tests PROPERTIES
        LABELS "parity"
        TIMEOUT 120)
endif()

# Existing public build-info ABI must report the numerical core's actual flags.
add_executable(n4m_build_capabilities_tests test_build_capabilities.cpp)
target_link_libraries(n4m_build_capabilities_tests PRIVATE n4m_c)
target_include_directories(n4m_build_capabilities_tests PRIVATE ${CMAKE_SOURCE_DIR}/cpp/src)
target_compile_definitions(n4m_build_capabilities_tests PRIVATE
    $<TARGET_PROPERTY:n4m_core,COMPILE_DEFINITIONS>)
n4m_add_warnings(n4m_build_capabilities_tests)
add_test(NAME n4m_build_capabilities_tests COMMAND n4m_build_capabilities_tests)
set_tests_properties(n4m_build_capabilities_tests PROPERTIES LABELS "abi" TIMEOUT 30)

# Compile only the metadata TU for every backend combination. This proves
# compiled CUDA is reported even on hosts without a toolkit or visible GPU;
# these executables neither link nor run numerical acceleration libraries.
foreach(_profile RANGE 0 7)
    set(_target n4m_build_profile_${_profile}_tests)
    add_executable(${_target} test_build_capabilities.cpp ../src/core/common/version.cpp)
    target_include_directories(${_target} PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/include ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    target_compile_definitions(${_target} PRIVATE
        N4M_TEST_BUILD_INFO_CORE=1 N4M_BUILD_INFO="profile matrix descriptive text")
    math(EXPR _blas "${_profile} & 1")
    math(EXPR _openmp "${_profile} & 2")
    math(EXPR _cuda "${_profile} & 4")
    if(_blas)
        target_compile_definitions(${_target} PRIVATE N4M_USE_BLAS=1)
    endif()
    if(_openmp)
        target_compile_definitions(${_target} PRIVATE N4M_USE_OPENMP=1)
    endif()
    if(_cuda)
        target_compile_definitions(${_target} PRIVATE N4M_USE_CUDA=1)
    endif()
    n4m_add_warnings(${_target})
    add_test(NAME ${_target} COMMAND ${_target})
    set_tests_properties(${_target} PROPERTIES LABELS "abi" TIMEOUT 30)
endforeach()

# A real externally supplied compiler flag enables _OPENMP even when the
# configured N4M OpenMP backend is disabled. Compile the metadata TU only:
# no numerical acceleration is linked or executed by this witness.
include(CheckCXXCompilerFlag)
if(MSVC)
    set(_external_openmp_flag "/openmp")
else()
    set(_external_openmp_flag "-fopenmp")
endif()
check_cxx_compiler_flag("${_external_openmp_flag}" N4M_TEST_HAS_EXTERNAL_OPENMP_FLAG)
if(N4M_TEST_HAS_EXTERNAL_OPENMP_FLAG)
    add_executable(n4m_build_external_openmp_tests
        test_build_capabilities.cpp ../src/core/common/version.cpp)
    target_include_directories(n4m_build_external_openmp_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/include ${CMAKE_SOURCE_DIR}/cpp/src
        ${PROJECT_BINARY_DIR}/generated)
    target_compile_definitions(n4m_build_external_openmp_tests PRIVATE
        N4M_TEST_BUILD_INFO_CORE=1 N4M_TEST_REQUIRE_EXTERNAL_OPENMP=1)
    target_compile_options(n4m_build_external_openmp_tests PRIVATE "${_external_openmp_flag}")
    n4m_add_warnings(n4m_build_external_openmp_tests)
    add_test(NAME n4m_build_external_openmp_tests COMMAND n4m_build_external_openmp_tests)
    set_tests_properties(n4m_build_external_openmp_tests PROPERTIES LABELS "abi" TIMEOUT 30)
else()
    message(STATUS "External compiler OpenMP capability witness unavailable on this toolchain")
endif()

# Explicit test instrumentation only. Product libn4m sources/exports are untouched.
# ctypes releases the GIL across each CDLL probe and the real linked native FIT.
add_library(n4m_fit_witness SHARED test_native_fit_witness.cpp)
target_link_libraries(n4m_fit_witness PRIVATE n4m_c)
target_compile_features(n4m_fit_witness PRIVATE cxx_std_17)
set_target_properties(n4m_fit_witness PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
n4m_add_warnings(n4m_fit_witness)

# Ranking tests exercise the public ABI, with a C11-compatible header guard.
add_executable(n4m_ranking_tests test_ranking.cpp include_check_ranking.c)
target_link_libraries(n4m_ranking_tests PRIVATE n4m_c)
target_include_directories(n4m_ranking_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
n4m_add_warnings(n4m_ranking_tests)
add_test(NAME n4m_ranking_tests COMMAND n4m_ranking_tests)

# Explanation kernels (SHAP family, LIME, occlusion) over the public ABI.
add_executable(n4m_explain_tests test_explain.cpp include_check_explain.c)
target_link_libraries(n4m_explain_tests PRIVATE n4m_c)
target_include_directories(n4m_explain_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
n4m_add_warnings(n4m_explain_tests)
add_test(NAME n4m_explain_tests COMMAND n4m_explain_tests)

# Model-intrinsic importances, affine pipelines and the gradient explainer (ABI 2.24).
add_executable(n4m_importance_tests test_importance.cpp)
target_link_libraries(n4m_importance_tests PRIVATE n4m_c)
target_include_directories(n4m_importance_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
n4m_add_warnings(n4m_importance_tests)
add_test(NAME n4m_importance_tests COMMAND n4m_importance_tests)

add_executable(n4m_fanova_tests test_fanova.cpp include_check_fanova.c)
target_link_libraries(n4m_fanova_tests PRIVATE n4m_c)
target_include_directories(n4m_fanova_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
n4m_add_warnings(n4m_fanova_tests)
add_test(NAME n4m_fanova_tests COMMAND n4m_fanova_tests)

# Fast qualification of the same production sources without unrelated engines.
add_executable(n4m_fanova_kernel_tests test_fanova.cpp include_check_fanova.c
    ../src/core/component_analysis/fanova.cpp ../src/c_api/c_api_fanova.cpp
    ../src/core/common/matrix_view.cpp)
target_include_directories(n4m_fanova_kernel_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/cpp/include
    ${CMAKE_SOURCE_DIR}/cpp/src ${PROJECT_BINARY_DIR}/generated)
target_include_directories(n4m_fanova_kernel_tests SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/cpp/backends/rfr/include)
target_compile_definitions(n4m_fanova_kernel_tests PRIVATE
    N4M_STATIC=1
    N4M_WITH_RFR=$<BOOL:${N4M_WITH_RFR}>
    CEREAL_RAPIDJSON_NOMEMBERITERATORCLASS)
n4m_add_warnings(n4m_fanova_kernel_tests)
add_test(NAME n4m_fanova_kernel_tests COMMAND n4m_fanova_kernel_tests)

add_executable(n4m_mixed_effects_tests test_mixed_effects.cpp include_check_mixed_effects.c)
target_link_libraries(n4m_mixed_effects_tests PRIVATE n4m_c)
target_include_directories(n4m_mixed_effects_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
n4m_add_warnings(n4m_mixed_effects_tests)
add_test(NAME mixed_effects COMMAND n4m_mixed_effects_tests)

# Independent central finite-difference verification of the production CNN kernel.
if(TARGET n4m_c_static)
    add_executable(n4m_multibranch_gradient_tests test_multibranch_gradients.cpp)
    target_link_libraries(n4m_multibranch_gradient_tests PRIVATE n4m_c_static)
    target_include_directories(n4m_multibranch_gradient_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/src ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_multibranch_gradient_tests)
    add_test(NAME n4m_multibranch_gradient_tests COMMAND n4m_multibranch_gradient_tests)
    set_tests_properties(n4m_multibranch_gradient_tests PROPERTIES LABELS "parity" TIMEOUT 60)
endif()

# Windows has no rpath: a test executable linked to the shared n4m_c only
# starts when n4m.dll sits beside it. n4m_tests copies its runtime DLLs above,
# but a build of selected targets (for example the component-analysis CI job,
# which does not build n4m_tests) left the other executables without n4m.dll.
# Their launch then blocked ctest on the loader's missing-DLL error until the
# job was cancelled. Give every test executable linked to n4m_c its own copy.
if(WIN32)
    get_property(_n4m_test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_n4m_test_target IN LISTS _n4m_test_targets)
        get_target_property(_n4m_test_type ${_n4m_test_target} TYPE)
        get_target_property(_n4m_test_links ${_n4m_test_target} LINK_LIBRARIES)
        if(_n4m_test_type STREQUAL "EXECUTABLE"
           AND NOT _n4m_test_target STREQUAL "n4m_tests"
           AND "n4m_c" IN_LIST _n4m_test_links)
            add_custom_command(TARGET ${_n4m_test_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:${_n4m_test_target}>
                    $<TARGET_FILE_DIR:${_n4m_test_target}>
                COMMAND_EXPAND_LISTS)
        endif()
    endforeach()
endif()
