# Matrix views and ownership

A matrix view describes the caller's storage, element type, dimensions and
strides. Keep the underlying storage alive during a call. Bindings must
preserve the row/feature orientation and account for non-contiguous views
when preparing native inputs. Output functions document whether they write
into a caller-supplied buffer or return an owned handle.

Pair each owned handle with its public destroy function. Copy borrowed values
before destroying their owner if the host needs them afterwards. For example,
the UTF-8 bytes returned by `n4m_method_result_get_string_vector_entry` remain
valid for the lifetime of the method result. For serialized estimator state,
query the export size and allocate the output buffer in the caller.
[C ABI reference](../abi/reference.md) · [Estimator roles](../abi/estimator_roles.md)
