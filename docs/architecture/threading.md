# Reproducible CPU timing

The native context accepts a thread count through `n4m_context_set_num_threads`.
Read back the effective setting with `n4m_context_get_num_threads`. A build can
enable additional BLAS or OpenMP paths. `n4m_get_build_info` reports compiled
capabilities. Consult the executed profile to see which configuration and
libraries produced an observation.

The qualification protocol records the context setting as well as the OpenMP
and BLAS limits for its controlled CPU builds. Compare a timing at the same
input shape, operation and measurement scope. The AOM accelerated profile
records an actual LAPACKE call in a separate, untimed run.
[Benchmark methodology](../benchmarks/methodology.md) · [Comparison data](../dashboard_contract.md)
