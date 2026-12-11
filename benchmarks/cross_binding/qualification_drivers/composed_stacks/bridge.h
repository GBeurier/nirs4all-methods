// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include <stddef.h>

typedef struct {
    const double* data;
    size_t rows;
    size_t columns;
} StackMatrix;

typedef struct {
    const unsigned char* bytes;
    size_t length;
} StackReply;

typedef int (*StackCallback)(
    void* user, int operation, const unsigned char* recipe, size_t recipe_len,
    StackMatrix x, StackMatrix y, StackMatrix q, double* output, size_t output_len
);

StackReply n4a_stack_run(
    const unsigned char* input, size_t input_len, StackCallback callback, void* user, int sdk
);
void n4a_stack_reply_free(StackReply reply);
