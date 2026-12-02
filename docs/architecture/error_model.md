# Native errors

A status-returning C function reports success as `N4M_OK`. On failure, read
`n4m_status_to_string(status)` for the status label and
`n4m_context_last_error(ctx)` for the context diagnostic when the operation
has a context. Read or copy the diagnostic before the next operation changes
it. Release owned handles along the error path. C++ exceptions are translated
at the ABI boundary.

A binding should surface the failed operation along with its native status.
The parity runner records a typed, expected refusal separately from a missing
runtime, a failed execution, or a numerical divergence. Each of those outcomes
has a different meaning when reviewing a scientific claim.
[C ABI reference](../abi/reference.md) · [Comparison data](../dashboard_contract.md)
