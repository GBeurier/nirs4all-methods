# Contributing to nirs4all-methods (`n4m`)

Thanks for considering a contribution. `nirs4all-methods` is a
research-grade library going to production, so the bar is intentionally
high — but the rules are simple and the test infrastructure does most
of the enforcement automatically.

## The extensibility model (read this first)

`n4m` is a **closed library** in the sense that **methods, references,
bindings, and packaging subsets are extensible only via Pull Request**
to this repository. There is no plugin API, no user-side method
registration, no runtime injection of custom operators. This is a
deliberate choice — see [developer documentation](docs/dev/documentation.md)
§1.1bis.

User-driven requests go through structured GitHub issue templates so
the maintainer can triage cleanly. Pick the form that matches your
change:

| Want to … | File this issue | Then submit this PR |
|-----------|-----------------|---------------------|
| Add a new method | `method-request.yml` | `method-add.md` |
| Update an existing method's behaviour | `method-update.yml` | `method-update.md` |
| Add / pin an external reference | `external-reference-request.yml` | `external-reference.md` |
| Add a new language binding | `binding-request.yml` | `binding-add.md` |
| Add a new idiomatic profile to an existing binding | `binding-update.yml` | `binding-update.md` |
| Add a new packaging subset (`pls4all`, `nirs4all-selection`, ...) | `subset-request.yml` | `subset.md` |
| Report a numerical parity discrepancy | `parity-discrepancy.yml` | `parity-fix.md` |
| Report a regular bug | `bug-report.yml` | (the generic PR template) |

Each issue template links its matching PR template via a
`?template=…` URL so the request → PR flow lands you on the right
form automatically. Each PR template ends with the §2.10 invariants
checklist for the reviewer.

## Ground rules

1. **The canonical specs are [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
   and [developer documentation](docs/dev/documentation.md).** Any PR that
   violates one of their decisions (C ABI, zero mandatory deps, no
   exceptions across the boundary, no STL in the public API, single
   `libn4m` binary, etc.) will be rejected without further discussion.
   Open an issue first if you think a spec itself needs to change.
2. **The parity gate is non-negotiable.** Any PR that changes a
   numerical path MUST update the relevant fixtures/snapshots and keep
   the per-method tolerance (declared alongside its `MethodSpec` in
   `benchmarks/parity_timing/registry.py`) green — verify with
   `parity/scripts/per_method_parity.py <id>`. Paper-only methods use
   the self-consistency gate (`make parity-paper-only METHOD=<id>`)
   instead of an external reference.
3. **The ABI surface is monitored.** Any PR that adds, removes or
   renames an exported `n4m_*` symbol must regenerate
   `cpp/abi/expected_symbols_*.txt` for all three platforms and
   document the change in `docs/abi/changes_log.md`.

## Development setup

The supported workflow is the devcontainer (or GitHub Codespaces) — it
ships the full C++ / Python / R / Octave / Node / Emscripten / Docker
toolchain at the version `n4m` targets, so you don't fight environment
drift.

```bash
# Easiest: VS Code + Docker (or Codespaces): "Reopen in Container"
make bootstrap         # detects VS Code + Docker; falls back to bare metal

# Equivalent without VS Code
docker compose -f .devcontainer/docker-compose.yml run --rm dev bash
# (or simply: `make shell`)

# Bare metal (no Docker): best-effort installer per OS
scripts/bootstrap-bare-metal-linux.sh      # Ubuntu 22.04 / 24.04 (apt)
scripts/bootstrap-bare-metal-macos.sh      # macOS (brew)
scripts/bootstrap-bare-metal-windows.ps1   # Windows (Chocolatey)

# Verify all required tools resolve
make doctor
```

Inside the dev shell (or once bare-metal install completes):

```bash
# C++ — fast inner loop
cmake --preset dev-debug
cmake --build --preset dev-debug --parallel
ctest --preset dev-debug --output-on-failure

# Production build (BLAS + OpenMP)
cmake --preset blas-omp && cmake --build --preset blas-omp -j
```

## Workflow

1. Find or open an issue using the relevant template.
2. Agree on the operation, contract and evidence with a maintainer. Implement
   it on a focused topic branch.
3. Link a PR to the issue and provide the exact checks and uncovered profiles.
   Review the behavior and evidence, then merge after the required checks pass.

See [Coding agent instructions](AGENT_OPERATIONS.md) for a fresh-clone example
and the [development workflow](docs/dev/workflow.md) for build and fixture commands.

## Coding style

- **C++** — C++17, no STL in `cpp/include/n4m/*.h`, no exceptions
  crossing the C ABI. `clang-format` and `clang-tidy` configs are in
  the repo root; CI enforces both.
- **C** — public headers in `cpp/include/n4m/*.h` are `extern "C"`
  clean and compile under `-std=c11 -Wpedantic`.
- **Python** — type-hinted, formatted with `ruff format`, linted with
  `ruff check` (rules: `E`, `F`, `I`, `B`, `UP`, `SIM`).
- **R** — tidyverse style for the parity generators; base R for the
  in-tree binding.
- **MATLAB / Octave** — CI exercises Octave. Differences between MATLAB and
  Octave are declared per-symbol in `bindings/matlab/COMPAT.md`.
- **Commit messages** — Conventional Commits (`feat:`, `fix:`, `chore:`,
  `docs:`, `test:`, `build:`, `ci:`, `refactor:`). Scope when relevant
  (e.g. `feat(abi):`, `fix(parity):`).

## Adding a method

1. Add the owner implementation and use the matching generic
   [estimator or procedure role](cpp/include/n4m/estimator.h) where applicable.
   Add a standalone ABI function only for an operation needing its own
   public contract. Declare argument types, defaults and ranges, input/output
   axes and dtypes, strides, fit scope, ownership, refusal and fitted-state
   compatibility in the relevant header and method documentation.
2. Add `catalog/methods/<method_id>.yaml`. Describe the native entry points or
   role, optional features, reference profile and publications. Run the
   [catalog generation commands](catalog/README.md) and review the result.
   If a C ABI declaration changes, follow the
   [ABI policy](docs/abi/stability_policy.md) and record the change in the ABI log.
3. Add a small executable reference case. Supply an independent reference
   with its pinned version/symbol, or use licensed, immutable frozen outputs.
   For an original, give a specification and an analytic, limiting or
   metamorphic witness and say what incorrect result it catches. Ensure a
   relevant invalid input refuses. Record the operation, scenario, output,
   metric and tolerance with its test. A self-regression can supplement the
   reference or original witness.
4. Register the scientific explanation in the appropriate
   [method documentation source](docs/dev/documentation.md), regenerate
   the pages and index, then check the rendered method link. Add a registry
   alias only when the method has a benchmark implementation.
5. Exercise the affected binding(s) via their public entry points. Keep
   language wrappers focused on adapting the core. Follow the
   [testing guide](docs/dev/testing.md) and attach the results to the PR.

## Adding a binding

Use the [binding request form](https://github.com/GBeurier/nirs4all-methods/issues/new?template=binding-request.yml)
to agree on the runtime and supported public operations. The
[binding specification](bindings/SPEC.md) describes loading, ABI compatibility,
matrix views, error mapping and memory ownership. Verify the proposed binding
through a native fixture, an expected refusal and its normal package entry point.

## Reporting bugs

Please use the GitHub issue templates under `.github/ISSUE_TEMPLATE/`.
For numerical-correctness reports, file a
[`parity-discrepancy.yml`](.github/ISSUE_TEMPLATE/parity-discrepancy.yml)
issue with a minimal reproducer (X, Y, configuration), the expected
reference values, and the observed `n4m` output. Without that we can't
triage.

## Releases

Maintainers only. See [`docs/dev/release_process.md`](docs/dev/release_process.md).
