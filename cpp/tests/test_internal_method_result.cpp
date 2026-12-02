// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

#include "core/method_result.hpp"

#include <cstdio>
#include <cstring>

int run_internal_method_result_tests();

int run_internal_method_result_tests() {
    n4m_method_result_t result;
    result.set_string_vector("values", {"", u8"Gaussian \u03c32"});
    result.set_string_vector("empty", {});
    result.set_scalar("other", 0.0);

    int64_t size = -1;
    const char* value = nullptr;
    int32_t count = 0, kind = -1;
    const char* name = nullptr;
    const bool ok =
        n4m_method_result_entry_count(&result, &count) == N4M_OK && count == 3 &&
        n4m_method_result_entry(&result, 2, &name, &kind) == N4M_OK &&
        std::strcmp(name, "values") == 0 && kind == N4M_RESULT_STRING_VECTOR &&
        n4m_method_result_get_string_vector_size(&result, "empty", &size) == N4M_OK &&
        size == 0 &&
        n4m_method_result_get_string_vector_size(&result, "other", &size) ==
            N4M_ERR_INVALID_ARGUMENT &&
        n4m_method_result_get_string_vector_size(&result, "values", &size) == N4M_OK &&
        size == 2 &&
        n4m_method_result_get_string_vector_size(nullptr, "values", &size) ==
            N4M_ERR_NULL_POINTER &&
        n4m_method_result_get_string_vector_entry(&result, "values", 0, &value, &size) ==
            N4M_OK &&
        value != nullptr && value[0] == '\0' && size == 0 &&
        n4m_method_result_get_string_vector_entry(&result, "values", 1, &value, &size) ==
            N4M_OK &&
        size == 12 && std::strcmp(value, u8"Gaussian \u03c32") == 0 &&
        n4m_method_result_get_string_vector_entry(&result, "values", -1, &value, &size) ==
            N4M_ERR_INVALID_ARGUMENT &&
        n4m_method_result_get_string_vector_entry(&result, "values", 2, &value, &size) ==
            N4M_ERR_INVALID_ARGUMENT &&
        n4m_method_result_get_string_vector_entry(&result, "absent", 0, &value, &size) ==
            N4M_ERR_INVALID_ARGUMENT &&
        n4m_method_result_get_string_vector_entry(&result, "empty", 0, &value, &size) ==
            N4M_ERR_INVALID_ARGUMENT &&
        n4m_method_result_get_string_vector_entry(&result, "values", 0, nullptr, &size) ==
            N4M_ERR_NULL_POINTER &&
        size == 12 && std::strcmp(value, u8"Gaussian \u03c32") == 0;
    std::printf("[internal] borrowed UTF-8 method result ... %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
