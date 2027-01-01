# Reproducible CPU timing

The native context accepts a thread count through `n4m_context_set_num_threads`.
Read back the configured value with `n4m_context_get_num_threads`. A build can
enable additional BLAS or OpenMP paths. `n4m_get_build_info` reports compiled
capabilities. Consult the executed profile to see which configuration and
libraries produced an observation.

Runtime libraries can use fewer threads than requested or maintain
separate thread pools. Record the OpenMP and BLAS limits alongside the
context setting. Compare times for the same inputs, operation and scope.

[Benchmark methodology](../benchmarks/protocol.md) · [Comparison data](../dashboard_contract.md)
