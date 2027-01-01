# Architecture

The C++17 implementation exposes a versioned C interface. Language
bindings translate host objects into calls to that interface.

## The four load-bearing decisions

### 1. C++ internal, stable C ABI public

Opaque handles keep C++ types and their compiler-dependent layouts
inside the library. Callers use the installed C headers.

### 2. Zero mandatory external dependencies

The CPU build requires a C++17 compiler, a C compiler, CMake 3.21 or
later and the standard libraries. Basic linear algebra is implemented
in `cpp/src/core/common/linalg.c` and `linalg.hpp` in the same directory.
BLAS and OpenMP are build options. CUDA also requires a compatible device.

### 3. CMake as the only build system

CMake builds the native library and provides targets for downstream
`find_package(N4m)` users. See the [build guide](dev/build.md) for presets.

### 4. Bindings are translators, not reimplementations

Every binding's job is exactly:

1. Accept native objects (NumPy array, R matrix, MATLAB `mxArray`, `TypedArray`).
2. Construct a `n4m_matrix_view_t` (stride-aware — no layout-imposed copies).
3. Call `n4m_*` functions.
4. Translate the result back to the native object.

Bindings delegate numerical work to the owner library. Cross-language qualification runs the advertised operations on actual binding builds and publishes the measured agreement for each profile.

## Build-time targets

| CMake target           | Type    | Linked into                                | Purpose                                                    |
| ---------------------- | ------- | ------------------------------------------ | ---------------------------------------------------------- |
| `n4m_core`             | OBJECT  | `n4m_c` and `n4m_c_static`                     | Internal C++17 implementation. Never installed.            |
| `n4m_c`                | SHARED  | binding glue, CLI, examples                | Public C ABI shared library `libn4m.{so,dll,dylib}`.       |
| `n4m_c_static`         | STATIC  | native applications        | Same surface as `n4m_c`, statically linked.                |
| `n4m_tests`            | EXE     | —                                          | doctest binary, links `n4m_c`.                |
| `n4m_cli`              | EXE     | —                                          | `--version`, `--abi-info`, `--selfcheck`.                   |

Visibility is hidden by default (`-fvisibility=hidden`, `__declspec(dllimport/export)` on Windows). Only `N4M_API`-decorated declarations escape; MSVC uses these export attributes, not an additional `.def` file.

## Memory model

Three load-bearing rules:

1. **Never free across the language boundary.** The wrapper never frees a buffer the core allocated; the core never frees a buffer the wrapper allocated. Concrete consequence: we do **not** have a `n4m_free_string`. Error messages live in a context-owned buffer, with single-threaded access; its content is invalidated by the next call on the same context.
2. **Two output APIs.** For high-performance paths, the caller pre-allocates and passes a buffer (`n4m_model_predict(ctx, model, X, out)`). `n4m_model_predict_alloc` returns an array to release with `n4m_array_free(arr)`.
3. **Stride-aware everything.** `n4m_matrix_view_t` has explicit `row_stride` and `col_stride` (in element counts). This accepts NumPy row-major, R / MATLAB / Fortran column-major, transposed views, slice views, sub-matrix views — without copying. Core canonicalises internally only when an algorithm needs it.

## Error model

- For calls returning `n4m_status_t`, `N4M_OK` is zero.
- Functions that take a context write a human-readable message into the context's 4 KiB error buffer on failure. `n4m_context_last_error(ctx)` returns the latest message; its content is invalidated by the next call on the same context. Contexts are not thread-safe: allocate one per thread and do not share mutable handles across concurrent calls.
- No exception ever crosses the C ABI. Internal C++ may throw; the `extern "C"` wrappers in `cpp/src/c_api/` catch and translate.

### Python ownership and import validation

Both Python Context classes are non-copyable owning handles. Use `with Context()`
or call `close()` (idempotent); context operations after closing raise
`RuntimeError`. The `handle` property is borrowed, becomes null on close, and
must never be destroyed independently. Owning model/optimizer objects must also
be closed before their caller-owned context. Python ctypes calls release the GIL;
this does not make native contexts thread-safe.

N4MM import first runs the same allocation-free payload validation as model
inspection. Each vector's allocation is bounded by its actual encoded bytes;
the total decoded vector storage cannot exceed the input payload size. Truncated
vectors are rejected before any model allocation. Applications should additionally
bound file/download size to their own workload budget before reading the payload.

## Versioning

- **ABI version** (`N4M_ABI_VERSION_{MAJOR,MINOR,PATCH}`) is independent of the **project version** (`N4M_PROJECT_VERSION_*`). A change of ABI major version requires a compatible client.
- `n4m_check_abi_compatibility(header_major, header_minor)` lets bindings detect mismatched headers vs runtime library.
- `cpp/abi/expected_symbols_{linux,macos,windows}.txt` are checked-in golden lists. CI diffs them on every PR; any drift fails the build until the snapshots are regenerated *and* `docs/abi/changes_log.md` is updated.

## Parity model

Each comparison identifies the method, parameter settings, output and
reference implementation. Binding tests compare against the native result.

- **Fixture format**: see [`parity/schema/fixture_schema_v1.json`](../parity/schema/fixture_schema_v1.json). Use `parity/python_generator/` for deterministic fixtures and the {doc}`qualification methodology <parity/methodology>` for live reference runs.
- **Tolerances** are defined for each comparison and output field. See the {doc}`comparison tolerances <parity/tolerances>` and the {doc}`qualification methodology <parity/methodology>`.

## Development workflow

See the [development workflow](dev/workflow.md) for reproduction, verification
and review, and the [ABI stability policy](abi/stability_policy.md) before
changing a public interface.
