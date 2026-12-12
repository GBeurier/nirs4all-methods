/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * The draw facade of n4m's stochastic methods (C view; internal, never
 * installed). C++ code uses core::DrawSource (draws.hpp), which wraps this
 * struct, so C and C++ kernels share one implementation and one set of
 * refusal rules.
 *
 * Every random call site of a method asks the facade for ONE record of a
 * declared semantic kind and length. The record is served either
 *   - by the method's internal seeded stream, reproducing exactly the values
 *     the method drew before the facade existed (the stream is chosen by the
 *     method: SplitMix64, numpy-compatible PCG64, or a custom engine), or
 *   - by the external `draws` fit input (ABI 2.29): record k of the sequence
 *     holds the values the reference implementation's k-th random call
 *     returned, in call order.
 *
 * Record kinds (`site` names the call site in refusal messages):
 *   n4m_draws_uniform(low, high, n)   n values in [min(low,high), max(low,high)]
 *                                     (numpy Generator.uniform)
 *   n4m_draws_normal(loc, scale, n)   n finite values (Generator.normal)
 *   n4m_draws_integers(low, high, n)  n integers in [low, high) (Generator.integers)
 *   n4m_draws_permutation(n)          a permutation of 0..n-1 (Generator.permutation)
 *   n4m_draws_choice(pop, k, replace) k indices in [0, pop), distinct unless
 *                                     replace (Generator.choice)
 *   n4m_draws_beta(a, b, n)           n values in [0, 1] (Generator.beta)
 * An external record of the wrong length, outside its domain, a missing
 * record (exhaustion) and a record left unconsumed at n4m_draws_finish are
 * refused with N4M_ERR_INVALID_ARGUMENT or N4M_ERR_SHAPE_MISMATCH, naming the
 * call site and the record index. Each method documents its record order in
 * its core header (one line per call site).
 *
 * Internal streams:
 *   SPLITMIX64  n4m's selector stream: uniform u = (w >> 11) 2^-53, normal by
 *               Box-Muller, integers w mod n, permutation by Fisher-Yates.
 *   PCG64       numpy.random.default_rng(seed) semantics through the
 *               bit-exact primitives of aug_rng_utils.h / rng_pcg64.h (owned
 *               engine, or a borrowed one for the public augmenter handles).
 *   CUSTOM      a method's own engine given as unit/normal/bounded callbacks
 *               (for example std::mt19937_64 with the portable bounded draw).
 */
#ifndef N4M_CORE_COMMON_DRAWS_H
#define N4M_CORE_COMMON_DRAWS_H

#include <stddef.h>
#include <stdint.h>

#include "n4m/n4m.h"
#include "core/common/rng_pcg64.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum n4m_draws_kind {
    N4M_DRAWS_EXTERNAL = 0,
    N4M_DRAWS_SPLITMIX64 = 1,
    N4M_DRAWS_PCG64 = 2,
    N4M_DRAWS_PCG64_BORROWED = 3,
    N4M_DRAWS_CUSTOM = 4
} n4m_draws_kind;

/* A custom internal engine. `normal` may be NULL when the method never asks
 * for normals; `unit` and `bounded` are required. */
typedef struct n4m_draws_engine {
    double (*unit)(void* state);                  /* uniform in [0, 1) */
    double (*normal)(void* state);                /* standard normal */
    uint64_t (*bounded)(void* state, uint64_t n); /* integer in [0, n), n >= 1 */
} n4m_draws_engine;

/* Plain C struct so C kernels can hold one on the stack. Initialise it with
 * one n4m_draws_init_* call; the fields are private to draws.cpp. */
typedef struct n4m_draws {
    n4m_draws_kind kind;
    uint64_t sm_state;
    n4m_rng_pcg64 pcg;
    n4m_rng_pcg64* borrowed;
    const n4m_draws_engine* engine;
    void* engine_state;
    const double* values;
    int64_t n_values;
    const int64_t* lengths;
    int64_t n_records;
    int64_t offset;
    int64_t calls;
    void* error_context; /* core::Context* receiving refusal messages, or NULL */
} n4m_draws;

void n4m_draws_init_splitmix64(n4m_draws* d, uint64_t seed);
void n4m_draws_init_pcg64(n4m_draws* d, uint64_t seed);
void n4m_draws_init_pcg64_borrowed(n4m_draws* d, n4m_rng_pcg64* engine);
void n4m_draws_init_custom(n4m_draws* d, const n4m_draws_engine* engine, void* state);
/* External records: lengths[k] values of record k, concatenated in `values`
 * (n_values = sum of lengths). Shapes are checked by n4m_draws_validate. */
void n4m_draws_init_external(n4m_draws* d, const double* values, int64_t n_values,
                             const int64_t* lengths, int64_t n_records);
/* Refusal messages go to `ctx` (an n4m_context_t*), or nowhere when NULL. */
void n4m_draws_set_context(n4m_draws* d, n4m_context_t* ctx);

int n4m_draws_is_external(const n4m_draws* d);
/* Total recorded calls for external draws, zero for an internal stream. */
int64_t n4m_draws_record_count(const n4m_draws* d);
/* External sequences only: lengths are >= 0 and add up to n_values. */
n4m_status_t n4m_draws_validate(n4m_draws* d);
/* Refuses an external sequence with unconsumed records. */
n4m_status_t n4m_draws_finish(const n4m_draws* d);

n4m_status_t n4m_draws_uniform(n4m_draws* d, const char* site, double low, double high,
                               double* out, size_t n);
n4m_status_t n4m_draws_normal(n4m_draws* d, const char* site, double loc, double scale,
                              double* out, size_t n);
n4m_status_t n4m_draws_integers(n4m_draws* d, const char* site, int64_t low, int64_t high,
                                int64_t* out, size_t n);
n4m_status_t n4m_draws_permutation(n4m_draws* d, const char* site, int64_t n, int64_t* out);
n4m_status_t n4m_draws_choice(n4m_draws* d, const char* site, int64_t pop, int64_t k,
                              int replace, int64_t* out);
n4m_status_t n4m_draws_beta(n4m_draws* d, const char* site, double a, double b, double* out,
                            size_t n);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* N4M_CORE_COMMON_DRAWS_H */
