# cpp/src/CMakeLists.txt — n4m_core (internal OBJECT) + n4m_c (C ABI
# shared) + n4m_c_static (C ABI static, for embedders).
#
# At PR 2 (cmake-skeleton) both targets compile from placeholder TUs only;
# PRs 3–7 replace the placeholders with the real version / status / context /
# config / matrix-view / error-buffer / pipeline / operator-bank / gating /
# model-stub implementations.

# ---------------------------------------------------------------------------
# Generated visibility macro header
# ---------------------------------------------------------------------------
configure_file(
    ${PROJECT_SOURCE_DIR}/cpp/include/n4m/n4m_export.h.in
    ${PROJECT_BINARY_DIR}/generated/n4m/n4m_export.h
    @ONLY)

# Stamp only the version translation unit used by native and Wasm libraries.
set_property(SOURCE core/common/version.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    "N4M_BUILD_GIT_REVISION=\"${N4M_BUILD_GIT_REVISION}\"")

# ---------------------------------------------------------------------------
# n4m_core — internal OBJECT library. Embedded inside n4m_c and
# n4m_c_static via $<TARGET_OBJECTS:n4m_core>. Never installed.
# Object libraries solve the "static lib that depends on an internal static
# lib" install-set problem by simply not being archive files in their own
# right.
# ---------------------------------------------------------------------------
add_library(n4m_core OBJECT
    core/common/spd.cpp
    core/common/sparse.cpp
    core/common/rank_qr.cpp
    core/mixed/design.cpp
    core/mixed/formula.cpp
    core/mixed/inference.cpp
    core/mixed/constraints.cpp
    core/mixed/equations.cpp
    core/mixed/field.cpp
    core/mixed/reduce.cpp
    core/mixed/reml.cpp
    core/mixed/structured.cpp
    core/mixed/spline.cpp
    core/mixed/system.cpp
    core/mixed/approximate.cpp
    core/genomic/calls.cpp
    core/genomic/qc.cpp
    core/genomic/relationship.cpp
    core/genomic/prune.cpp
    core/genomic/prediction.cpp
    core/genomic/marker_solve.cpp
    core/genomic/parentage.cpp
    core/genomic/parents.cpp
    core/genomic/pedigree.cpp
    core/genomic/crosses.cpp
    core/genomic/stages.cpp
    core/genomic/stability.cpp
    core/genomic/rank.cpp
    core/clustering/_vendored/hdbscan.cpp
    core/optimization/_vendored/rectangular_lsap.cpp
    core/aom_operators.cpp
  core/aom_preprocessing.cpp
  core/aom_operator_pls_stack.cpp
  core/aom_ridge_blender.cpp
  core/common/nonnegative_qp.cpp
  core/aom_robust_hpo.cpp
    core/aom_sweep.cpp
    core/aom_selection.cpp
    core/aom_calibration.cpp
    core/aom_superblock.cpp
    core/spectral_encoding.cpp
    core/linear_stack.cpp
    core/bipls_selection.cpp
    core/segment_pls.cpp
    core/bve_selection.cpp
    core/emcuve_selection.cpp
    core/enpls_selection.cpp
    core/sipls_selection.cpp
    core/t2_selection.cpp
    core/swpa_selection.cpp
    core/wvc_selection.cpp
    core/cars_selection.cpp
    core/classification_metrics.cpp
    core/component_coefficients.cpp
    core/ecr.cpp
    core/ga_selection.cpp
    core/binary_ga_selection.cpp
    core/gpr_pls.cpp
    core/ipw_selection.cpp
    core/irf_selection.cpp
    core/iriv_selection.cpp
    core/variable_importance.cpp
    core/variable_selection.cpp
    core/ranking/ranking.cpp
    core/component_analysis/fanova.cpp
    core/explain/explain_common.cpp
    core/explain/explain_session.cpp
    core/explain/explain_inputs.cpp
    core/explain/grouping.cpp
    core/explain/linear_shap.cpp
    core/explain/profiles.cpp
    core/explain/tree_shap.cpp
    core/config.cpp
    core/estimator/registry.cpp
    core/estimator/linear_adapters.cpp
    core/estimator/n4me.cpp
    core/estimator/selector_adapters.cpp
    core/estimator/genomic_adapters.cpp
    core/estimator/pedigree_adapters.cpp
    core/estimator/breeding_adapters.cpp
    core/estimator/mixed_adapter.cpp
    core/estimator/transform_adapters.cpp
    core/estimator/block_rms_adapter.cpp
    core/preprocessing/scaling/row_l2_normalize.cpp
    core/preprocessing/signal_conversion/reference_conversions.cpp
    core/preprocessing/signal_conversion/component_mixture.cpp
    core/preprocessing/signal_conversion/attenuated_total_reflection.cpp
    core/preprocessing/signal_conversion/splice_correction.cpp
    core/preprocessing/resampling/axis_unit_conversion.cpp
    core/estimator/axis_adapters.cpp
    core/neural/multibranch_network.cpp
    core/estimator/neural_adapters.cpp
    core/estimator/state_io.cpp
    core/estimator/fitted_scatter.cpp
    core/estimator/vsn_adapter.cpp
    core/preprocessing/scatter/vsn.cpp
    core/estimator/classifier_adapters.cpp
    core/estimator/fitted_advanced.cpp
    core/estimator/fitted_core.cpp
    core/estimator/filter_adapters.cpp
    core/estimator/procedures.cpp
    core/estimator/ranking_procedures.cpp
    core/estimator/synthesis_procedures.cpp
    core/augmentation/noise/detector_noise.cpp
    core/utilities/concentration_sampler.cpp
    core/utilities/target_sampler.cpp
    core/utilities/transfer_choice.cpp
    core/paired_bootstrap.cpp
    core/model_comparison.cpp
    core/estimator/intrinsic_diagnostics.cpp
    core/estimator/row_distances.cpp
    core/estimator/spectral_descriptors.cpp
    core/estimator/umap.cpp
core/estimator/statistics_procedures.cpp
    core/estimator/aom_adapters.cpp
    core/estimator/model_adapters.cpp
    core/estimator/role_pipeline.cpp
    core/estimator/intrinsic_importance.cpp
    core/estimator/multimodal_pipeline.cpp
    core/cross_validation.cpp
    core/mb_pls.cpp
    core/metrics.cpp
    core/model.cpp
    core/model_selection.cpp
    core/moments.cpp
    core/optimization/optimizer.cpp
    core/optimization/checkpoint.cpp
    core/optimization/sobol.cpp
    core/optimization/ternary.cpp
    core/optimization/lhs.cpp
    core/optimization/ga.cpp
    core/optimization/pso.cpp
    core/optimization/cma.cpp
    core/optimization/tpe.cpp
    core/optimization/gp.cpp
    core/optimization/pruners.cpp
    core/operator_bank.cpp
    core/gating_strategy.cpp
    core/componentwise_boosting.cpp
    core/extra_pls.cpp
    core/kernel_pls.cpp
    core/koopman_pls.cpp
    core/multiblock_extensions.cpp
    core/pls_diagnostics.cpp
    core/pls_monitoring.cpp
    core/recursive_pls.cpp
    core/ridge.cpp
    core/tensor_pls.cpp
    core/interval_selection.cpp
    core/lw_pls.cpp
    core/pls_lda.cpp
    core/pls_logistic.cpp
    core/pipeline.cpp
    core/pso_selection.cpp
    core/randomization_selection.cpp
    core/random_frog_selection.cpp
    core/rep_selection.cpp
    core/scars_selection.cpp
    core/shaving_selection.cpp
    core/mse_cv_selection.cpp
    core/spa_selection.cpp
    core/stability_selection.cpp
    core/st_selection.cpp
    core/sweep.cpp
    core/uve_selection.cpp
    core/validation.cpp
    core/vip_spa_selection.cpp
    core/vissa_selection.cpp
    core/variance_components.cpp
    core/common/distributions.cpp
    core/common/draws.cpp
    core/selection_pls.cpp)
if(N4M_WITH_CUDA)
    target_sources(n4m_core PRIVATE
        core/cuda_dispatch.cpp
        core/cuda_kernels.cu)
endif()
target_include_directories(n4m_core
    PUBLIC  ${PROJECT_SOURCE_DIR}/cpp/include
            ${PROJECT_BINARY_DIR}/generated
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(n4m_core PUBLIC cxx_std_17)
target_compile_definitions(n4m_core PRIVATE N4M_BUILDING_CORE=1)
set_target_properties(n4m_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(N4M_ENABLE_FAULT_INJECTION)
    target_compile_definitions(n4m_core PUBLIC N4M_ENABLE_FAULT_INJECTION=1)
endif()
set(_n4m_sanitizer_build OFF)
if(N4M_ENABLE_ASAN OR N4M_ENABLE_UBSAN OR N4M_ENABLE_TSAN)
    set(_n4m_sanitizer_build ON)
endif()
# Dead-code stripping in non-Debug configs (multi-config-safe).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(n4m_core PRIVATE
        $<$<AND:$<NOT:$<COMPILE_LANGUAGE:CUDA>>,$<NOT:$<CONFIG:Debug>>>:-ffunction-sections>
        $<$<AND:$<NOT:$<COMPILE_LANGUAGE:CUDA>>,$<NOT:$<CONFIG:Debug>>>:-fdata-sections>)
endif()
n4m_add_warnings(n4m_core)

# ---------------------------------------------------------------------------
# Optional BLAS backend (Phase 43). Default OFF — when ON we route the hot
# linear-algebra kernels in cpp/src/core/model.cpp through CBLAS via the
# n4m::linalg dispatch layer in cpp/src/core/linalg.hpp. The reference
# scalar loops stay as the !N4M_USE_BLAS path so the default build is
# bit-identical to pre-Phase-43.
# ---------------------------------------------------------------------------
if(N4M_WITH_BLAS)
    find_package(BLAS)
    if(NOT BLAS_FOUND)
        message(FATAL_ERROR
            "N4M_WITH_BLAS=ON but no BLAS implementation was found.\n"
            "Install OpenBLAS (libopenblas-dev), MKL, or Apple Accelerate, "
            "then reconfigure.\n"
            "Alternatively set N4M_WITH_BLAS=OFF to keep the reference "
            "scalar loops.")
    endif()
    # Verify CBLAS header reachability. find_package(BLAS) locates the
    # Fortran/C link libraries but does not always know where cblas.h
    # lives; on Apple it's <Accelerate/cblas.h>, on conda-forge / Debian
    # it's <cblas.h> under the BLAS include dir.
    include(CheckIncludeFileCXX)
    set(CMAKE_REQUIRED_INCLUDES_BACKUP ${CMAKE_REQUIRED_INCLUDES})
    if(BLAS_INCLUDE_DIRS)
        list(APPEND CMAKE_REQUIRED_INCLUDES ${BLAS_INCLUDE_DIRS})
    endif()
    check_include_file_cxx(cblas.h N4M_HAS_CBLAS_HEADER)
    set(CMAKE_REQUIRED_INCLUDES ${CMAKE_REQUIRED_INCLUDES_BACKUP})
    if(NOT N4M_HAS_CBLAS_HEADER)
        message(FATAL_ERROR
            "N4M_WITH_BLAS=ON but <cblas.h> was not found in the "
            "compiler's include path. Install the CBLAS dev package "
            "(e.g. libopenblas-dev on Debian/Ubuntu, "
            "openblas-devel on RHEL/Fedora, or Apple Accelerate on macOS) "
            "or pass -DBLAS_INCLUDE_DIRS=/path/to/include.")
    endif()
    target_compile_definitions(n4m_core PRIVATE N4M_USE_BLAS=1)
    if(BLAS_LINKER_FLAGS)
        target_link_options(n4m_core PRIVATE ${BLAS_LINKER_FLAGS})
    endif()
    if(BLAS_INCLUDE_DIRS)
        target_include_directories(n4m_core PRIVATE ${BLAS_INCLUDE_DIRS})
    endif()
    # The actual link to ${BLAS_LIBRARIES} happens inside
    # n4m_apply_c_target() for n4m_c and n4m_c_static.
    # Linking it here on the OBJECT library is inert because PRIVATE
    # link deps do not propagate through $<TARGET_OBJECTS:>.
    message(STATUS "  BLAS backend      : ON  (${BLAS_LIBRARIES})")
    if(N4M_AOM_WITH_LAPACKE)
        include(CheckCXXSourceCompiles)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_INCLUDES ${BLAS_INCLUDE_DIRS})
        set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
        # OpenBLAS can supply LAPACKE itself or leave it to a separate system library.
        set(_lapacke_probe "#include <lapacke.h>
            int main() { double a[1] = {1.0}, w[1];
            return LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', 1, a, 1, w); }")
        unset(N4M_HAS_AOM_LAPACKE CACHE)
        check_cxx_source_compiles("${_lapacke_probe}" N4M_HAS_AOM_LAPACKE)
        if(NOT N4M_HAS_AOM_LAPACKE)
            find_path(N4M_LAPACKE_INCLUDE_DIR lapacke.h)
            find_library(N4M_LAPACKE_LIBRARY lapacke)
            if(N4M_LAPACKE_INCLUDE_DIR AND N4M_LAPACKE_LIBRARY)
                list(APPEND CMAKE_REQUIRED_INCLUDES ${N4M_LAPACKE_INCLUDE_DIR})
                list(PREPEND CMAKE_REQUIRED_LIBRARIES ${N4M_LAPACKE_LIBRARY})
                unset(N4M_HAS_AOM_LAPACKE CACHE)
                check_cxx_source_compiles("${_lapacke_probe}" N4M_HAS_AOM_LAPACKE)
                if(N4M_HAS_AOM_LAPACKE)
                    set(N4M_LAPACKE_LINK_LIBRARIES ${N4M_LAPACKE_LIBRARY})
                    target_include_directories(n4m_core PRIVATE ${N4M_LAPACKE_INCLUDE_DIR})
                endif()
            endif()
        endif()
        if(N4M_HAS_AOM_LAPACKE)
            unset(N4M_HAS_SPD_LAPACKE CACHE)
            check_cxx_source_compiles("#include <lapacke.h>
                int main() {
                    double a[1] = {1.0}, w[1], v[1];
                    lapack_int found, support[2];
                    return LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'U', 1, a, 1)
                         + LAPACKE_dpotri_work(LAPACK_COL_MAJOR, 'U', 1, a, 1)
                         + LAPACKE_dsyevr(LAPACK_COL_MAJOR, 'V', 'A', 'U', 1, a, 1,
                             0, 0, 0, 0, 0, &found, w, v, 1, support);
                }" N4M_HAS_SPD_LAPACKE)
            if(N4M_HAS_SPD_LAPACKE)
                set_property(SOURCE core/common/spd.cpp APPEND PROPERTY
                    COMPILE_DEFINITIONS N4M_SPD_USE_LAPACKE=1)
            endif()
        endif()
        cmake_pop_check_state()
        if(N4M_HAS_AOM_LAPACKE)
            set_property(SOURCE core/aom_calibration.cpp APPEND PROPERTY
                COMPILE_DEFINITIONS N4M_AOM_USE_LAPACKE=1)
            set_property(SOURCE core/spectral_encoding.cpp APPEND PROPERTY
                COMPILE_DEFINITIONS N4M_SPECTRAL_USE_LAPACKE=1)
            message(STATUS "  AOM Ridge eigenpath: LAPACKE dsyevd")
        else()
            message(STATUS "  AOM Ridge eigenpath: portable (LAPACKE unavailable)")
        endif()
    endif()
else()
    message(STATUS "  BLAS backend      : OFF (reference scalar loops)")
endif()

# ---------------------------------------------------------------------------
# Optional OpenMP backend (Phase 44). Default OFF — when ON we annotate
# the hot inner loops in model.cpp/sweep.cpp with #pragma omp parallel for via the
# N4M_PARALLEL_FOR_STATIC macro in cpp/src/core/parallel.hpp. The OFF
# build is bit-identical to pre-Phase-44.
#
# Coexistence note: when both N4M_WITH_BLAS=ON and
# N4M_WITH_OPENMP=ON, OpenBLAS will spawn its own pthread pool
# inside cblas_* calls AND OpenMP will fork threads for the annotated
# outer loops. To avoid oversubscription, users should set
# OPENBLAS_NUM_THREADS=1 (or the MKL equivalent) before running.
# ---------------------------------------------------------------------------
if(N4M_WITH_OPENMP)
    # OpenMP::OpenMP_CXX is created by find_package(OpenMP) in the
    # top-level CMakeLists.txt so both cpp/src/ and cpp/tests/ see it.
    target_compile_definitions(n4m_core PRIVATE N4M_USE_OPENMP=1)
    target_link_libraries(n4m_core PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "  OpenMP backend    : ON  (${OpenMP_CXX_FLAGS})")
    if(N4M_WITH_BLAS)
        message(WARNING
            "N4M_WITH_BLAS=ON together with N4M_WITH_OPENMP=ON: "
            "OpenBLAS distributions built with USE_OPENMP=1 share the same "
            "libgomp runtime as our pragmas, which can deadlock or "
            "oversubscribe cores. Set OPENBLAS_NUM_THREADS=1 (or the MKL "
            "equivalent) in the consumer environment before running.")
    endif()
    if(N4M_ENABLE_TSAN)
        message(WARNING
            "N4M_WITH_OPENMP=ON together with N4M_ENABLE_TSAN=ON: "
            "libgomp is not TSAN-instrumented and will produce false "
            "positives. Use a separate non-TSAN build for OpenMP testing.")
    endif()
else()
    message(STATUS "  OpenMP backend    : OFF (serial inner loops)")
endif()

# ---------------------------------------------------------------------------
# Optional CUDA backend (Phase 45). Default OFF — when ON we route the
# linalg dispatch through cuBLAS via cpp/src/core/cuda_dispatch.cpp and compile
# a small native CUDA helper in cpp/src/core/cuda_kernels.cu for the PLS
# many-batched sign-normalization path. CUDA::cudart and CUDA::cublas carry
# the link dependencies.
#
# Runtime safety: a build with N4M_WITH_CUDA=ON still loads cleanly
# on a machine without a GPU. cuda_dispatch::cuda_runtime_available()
# returns false in that case, and n4m_backend_is_available + set_backend
# both report unavailability cleanly (verified: --abi-info/--selfcheck pass
# under CUDA_VISIBLE_DEVICES="").
#
# Caveat: linalg dispatch is COMPILE-TIME (#if N4M_USE_CUDA in linalg.hpp),
# not runtime backend-selected. So a cuda-on build is GPU-TARGETED: any method
# that computes a GEMM/GEMV raises at runtime on a GPU-less machine (it does not
# silently fall back to the CPU reference). Loading + metadata queries are safe;
# compute is not. Build cuda-on only where a GPU is present.
# ---------------------------------------------------------------------------
if(N4M_WITH_CUDA)
    target_compile_definitions(n4m_core PRIVATE N4M_USE_CUDA=1)
    target_include_directories(n4m_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    # NB: cuda_dispatch.cpp's CUDA runtime + cuBLAS link deps are re-linked on the
    # consuming shared lib (n4m_c) in n4m_targets.cmake — OBJECT-library link deps
    # do not propagate through $<TARGET_OBJECTS>.
    message(STATUS "  CUDA backend      : ON  (toolkit ${CUDAToolkit_VERSION})")
    if(N4M_WITH_BLAS)
        message(WARNING
            "N4M_WITH_CUDA=ON together with N4M_WITH_BLAS=ON: "
            "linalg dispatch prefers CUDA when both are present. The "
            "BLAS link is kept but the BLAS code paths in linalg.hpp "
            "are not compiled (guarded by #elif on N4M_USE_CUDA).")
    endif()
else()
    message(STATUS "  CUDA backend      : OFF (no GPU dispatch)")
endif()

# ---------------------------------------------------------------------------
# n4m_c — public C ABI shared library (libn4m.{so,dll,dylib}).
# n4m_c_static is the same surface, statically linked.
#
# Both targets are defined in n4m_targets.cmake from a single c_api/ source
# glob — there is no longer a separate libpls4all.so / libn4m.so split.
# ---------------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/n4m_targets.cmake)

if(N4M_BUILD_STATIC)
    # Static counterpart — same surface, same sources, statically linked.
    # Intended for Android predict-only embedders that ship a single AAR.
    file(GLOB _N4M_C_API_STATIC_CPP
        CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/cpp/src/c_api/*.cpp"
    )
    add_library(n4m_c_static STATIC
        ${_N4M_C_API_STATIC_CPP}
        $<TARGET_OBJECTS:n4m_core>)
    target_include_directories(n4m_c_static
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/cpp/include>
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_SOURCE_DIR}/cpp/src
    )
    target_compile_features(n4m_c_static PUBLIC cxx_std_17)
    target_compile_definitions(n4m_c_static PUBLIC N4M_STATIC=1)
    set_target_properties(n4m_c_static PROPERTIES
        OUTPUT_NAME "n4m_static"
        POSITION_INDEPENDENT_CODE ON
    )
    # Re-link + re-define the N4M_USE_* backend macros, same rationale as n4m_c
    # in n4m_targets.cmake: c_api_version.cpp compiles into this target too, and
    # OBJECT-library deps/defines don't propagate through $<TARGET_OBJECTS:n4m_core>.
    if(N4M_WITH_OPENMP AND TARGET OpenMP::OpenMP_CXX)
        target_compile_definitions(n4m_c_static PRIVATE N4M_USE_OPENMP=1)
        target_link_libraries(n4m_c_static PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(N4M_WITH_BLAS AND DEFINED BLAS_LIBRARIES)
        target_compile_definitions(n4m_c_static PRIVATE N4M_USE_BLAS=1)
        target_link_libraries(n4m_c_static PRIVATE ${N4M_LAPACKE_LINK_LIBRARIES} ${BLAS_LIBRARIES})
    endif()
    # CUDA-on-static is unusual (Android has no cuBLAS) but if built it must
    # resolve cudaMalloc/cublas* like the shared lib.
    if(N4M_WITH_CUDA)
        target_compile_definitions(n4m_c_static PRIVATE N4M_USE_CUDA=1)
        set(_N4M_CUDA_STATIC_LINK_LIBS CUDA::cudart CUDA::cublas CUDA::cusolver)
        if(TARGET CUDA::cusparse)
            list(APPEND _N4M_CUDA_STATIC_LINK_LIBS CUDA::cusparse)
        endif()
        if(TARGET CUDA::nvJitLink)
            list(APPEND _N4M_CUDA_STATIC_LINK_LIBS CUDA::nvJitLink)
        endif()
        target_link_libraries(n4m_c_static PRIVATE ${_N4M_CUDA_STATIC_LINK_LIBS})
    endif()
    n4m_add_warnings(n4m_c_static)
endif()

# C ABI guards translate C++ exceptions to statuses in every Emscripten consumer.
# The default (no Rust backend) stays JavaScript EH. N4M_WITH_MIXEFF builds link the
# Rust panic-unwind archive, which forces native Wasm EH for every C++ object, so the
# analysis package requires browser Wasm exception-handling support. N4M_WASM_EH_MODEL
# stays the private qualification selector; neither choice changes the C ABI,
# numerical profiles or owner state.
set(N4M_WASM_EH_MODEL "javascript" CACHE STRING
    "Wasm exception model: javascript (default; native Wasm EH is forced by N4M_WITH_MIXEFF) or private native-experimental")
set_property(CACHE N4M_WASM_EH_MODEL PROPERTY STRINGS javascript native-experimental)
if(NOT N4M_WASM_EH_MODEL STREQUAL "javascript" AND
   NOT N4M_WASM_EH_MODEL STREQUAL "native-experimental")
    message(FATAL_ERROR "Unknown N4M_WASM_EH_MODEL: ${N4M_WASM_EH_MODEL}")
endif()
if(N4M_WASM_EH_MODEL STREQUAL "native-experimental" AND NOT EMSCRIPTEN)
    message(FATAL_ERROR "N4M_WASM_EH_MODEL=native-experimental requires Emscripten")
endif()

# OBJECT sources and C API sources are compiled separately; link-only enabling
# cannot restore omitted catches. Native targets keep their existing profile.
if(EMSCRIPTEN)
    set(_n4m_eh_flag -fexceptions)
    if(N4M_WITH_MIXEFF OR N4M_WASM_EH_MODEL STREQUAL "native-experimental")
        set(_n4m_eh_flag -fwasm-exceptions)
    endif()
    message(STATUS "n4m Wasm EH flag: ${_n4m_eh_flag} "
            "(N4M_WASM_EH_MODEL=${N4M_WASM_EH_MODEL}, N4M_WITH_MIXEFF=${N4M_WITH_MIXEFF})")
    foreach(_n4m_eh_target IN ITEMS n4m_core n4m_c n4m_c_static)
        if(TARGET ${_n4m_eh_target})
            target_compile_options(${_n4m_eh_target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:${_n4m_eh_flag}>")
        endif()
    endforeach()
    target_link_options(n4m_c PUBLIC ${_n4m_eh_flag})
    if(TARGET n4m_c_static)
        target_link_options(n4m_c_static INTERFACE ${_n4m_eh_flag})
    endif()
endif()

include(${PROJECT_SOURCE_DIR}/cmake/ComponentBackends.cmake)
