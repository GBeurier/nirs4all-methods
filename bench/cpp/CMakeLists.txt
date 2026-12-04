# bench/cpp/CMakeLists.txt — n4m_donor_bench executable.
#
# Times the donor operators (augmentation / preprocessing / filters /
# splitters) through the public C ABI (`n4m_c`), with no high-level binding
# in between. Emits one adaptive-timing JSON line per (method, size) cell —
# the same adaptive-v1 schema the cross-binding orchestrator's Python bench
# scripts produce — so the donor pipeline can feed it straight into the
# dashboard CSV. Links the public shared ABI (not n4m_core) so it exercises
# exactly what every other binding sees and never affects the ABI snapshot.
#
# Enabled via -DN4M_BUILD_BENCH=ON (declared in cmake/N4mOptions.cmake).
add_executable(n4m_donor_bench n4m_donor_bench.cpp)
target_link_libraries(n4m_donor_bench PRIVATE n4m_c)
target_include_directories(n4m_donor_bench PRIVATE ${PROJECT_BINARY_DIR}/generated)
n4m_add_warnings(n4m_donor_bench)
set_target_properties(n4m_donor_bench PROPERTIES OUTPUT_NAME n4m_donor_bench)

# Standalone public C ABI endpoint for the holdout qualification suite.
add_executable(n4m_qualify_predict n4m_qualify_predict.cpp)
target_link_libraries(n4m_qualify_predict PRIVATE n4m_c)
target_include_directories(n4m_qualify_predict PRIVATE ${PROJECT_BINARY_DIR}/generated)
n4m_add_warnings(n4m_qualify_predict)

# Direct C ABI estimator measurements share the library's compiler and linker.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(n4m_spectral_estimator_probe
                   ${PROJECT_SOURCE_DIR}/benchmarks/cross_binding/spectral_estimator_probe.cpp)
    target_link_libraries(n4m_spectral_estimator_probe PRIVATE n4m_c ${CMAKE_DL_LIBS})
    target_include_directories(n4m_spectral_estimator_probe PRIVATE ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_spectral_estimator_probe)

    # Method-agnostic JSON role runner for standalone qualification receipts
    # (benchmarks/cross_binding/run_standalone_originals.py). Opt-in target.
    add_executable(n4m_standalone_role_runner EXCLUDE_FROM_ALL
                   ${PROJECT_SOURCE_DIR}/benchmarks/cross_binding/standalone_role_runner.cpp)
    target_link_libraries(n4m_standalone_role_runner PRIVATE n4m_c ${CMAKE_DL_LIBS})
    target_include_directories(n4m_standalone_role_runner PRIVATE ${PROJECT_BINARY_DIR}/generated)
    target_include_directories(n4m_standalone_role_runner SYSTEM PRIVATE
                               ${PROJECT_SOURCE_DIR}/cpp/backends/rfr/include)
    n4m_add_warnings(n4m_standalone_role_runner)
endif()

# A successful LAPACKE call in the real AOM Ridge route is witnessed separately
# from performance measurement. This interposer is never part of libn4m.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND N4M_WITH_BLAS AND N4M_HAS_AOM_LAPACKE)
    add_library(n4m_lapacke_witness SHARED n4m_lapacke_witness.cpp)
    target_link_libraries(n4m_lapacke_witness PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(n4m_lapacke_witness PROPERTIES CXX_VISIBILITY_PRESET default)
    target_include_directories(n4m_lapacke_witness PRIVATE ${BLAS_INCLUDE_DIRS})
    if(N4M_LAPACKE_INCLUDE_DIR)
        target_include_directories(n4m_lapacke_witness PRIVATE ${N4M_LAPACKE_INCLUDE_DIR})
    endif()
    target_compile_features(n4m_lapacke_witness PRIVATE cxx_std_17)
    n4m_add_warnings(n4m_lapacke_witness)
    add_dependencies(n4m_qualify_predict n4m_lapacke_witness)
endif()

# Standalone diagnostics and optional analysis against live references.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(n4m_diagnostics_live_native
                   ${PROJECT_SOURCE_DIR}/benchmarks/cross_binding/qualification_drivers/diagnostics_live_native.cpp)
    target_link_libraries(n4m_diagnostics_live_native PRIVATE n4m_c)
    target_include_directories(n4m_diagnostics_live_native PRIVATE ${PROJECT_BINARY_DIR}/generated)
    n4m_add_warnings(n4m_diagnostics_live_native)
endif()
