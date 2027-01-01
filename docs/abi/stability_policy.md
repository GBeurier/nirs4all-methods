# ABI — Stability Policy

The installed headers under `cpp/include/n4m/` and the exported-symbol
snapshots under `cpp/abi/` are the normative `libn4m` C ABI. The current ABI is
**{{ n4m_abi_version }}**. It is versioned independently from the Methods project and Rust crate.

## Compatibility rules

- A major ABI change may rename/remove symbols or change layouts and changes
  the SONAME. ABI 2 therefore uses `libn4m.so.2` and the `N4M_2` version node.
- A minor ABI change is additive. Existing symbols, enum values and structure
  prefixes keep their meaning and layout.
- A patch ABI change fixes behavior without changing the public surface.
- Callers zero-initialize public structures, set their `struct_size` when the
  type defines one, and call
  `n4m_check_abi_compatibility(header_major, header_minor)` before any other
  ABI operation. The major versions must match and the runtime minor
  version must be at least the requested minor version. This check ignores
  the patch number. Serialized models have separate compatibility checks.
- Handles and core-allocated arrays are released only by their matching
  `n4m_*_destroy` or `n4m_array_free` function. Memory is never freed across a
  different language/runtime allocator boundary.
- Bindings translate host data and calls to the C ABI. The library owns
  the numerical implementation.

An intentional public change must update the affected platform symbol snapshots,
the public declaration snapshot when signatures change, and the
[ABI changes log](changes_log.md) in the same change. Header/runtime skew,
missing symbols and unsupported serialized formats fail closed. The full
surface and current version are documented in the [ABI reference](reference.md).
