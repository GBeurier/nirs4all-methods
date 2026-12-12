/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/* C entry to the chi-square quantile of core/common/distributions.hpp for the
 * C kernels (internal, not exported). `tail` is the probability of the lower
 * (upper == 0) or upper (upper != 0) tail; NaN outside the documented domain. */
#ifndef N4M_CORE_COMMON_DISTRIBUTIONS_H
#define N4M_CORE_COMMON_DISTRIBUTIONS_H

#ifdef __cplusplus
extern "C" {
#endif

double n4m_chi2_quantile_c(double tail, double df, int upper);
double n4m_chi2_cdf_c(double value, double df);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_COMMON_DISTRIBUTIONS_H */
