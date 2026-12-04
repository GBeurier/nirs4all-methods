# Optional random-forest backend

This directory contains only the header dependency closure required by the
native fANOVA adapter, copied from
[`automl/random_forest_run`](https://github.com/automl/random_forest_run) commit
`1ba17650e734edd3ea536efc91d32815c4874e72`. The reviewed source manifest is
`docs/ranking_external_probes/rfr-header-manifest.txt`; redundant `../` paths in
that manifest are normalized to one physical copy. No binaries or Python
`fanova` implementation are vendored.

The AutoML headers use BSD-3-Clause (`LICENSE.txt`). Their cereal 1.2.2 headers
use BSD-3-Clause (`LICENSE_cereal-1.2.2`). The included RapidJSON source headers
use MIT; upstream `LICENSE_rapidjson` reproduces its complete notice and notices
for other upstream components. No JSON_checker sources or JSON-licensed test
data are included. Individual header notices are retained.

Enable with the `analysis-fanova` or `analysis-all` CMake preset. The default
build excludes this backend. It is a compile-time dependency, with no download,
runtime plugin, or Python dependency. Its headers are private system includes;
no upstream C++ type appears in the public C ABI. Install packaging must retain
all three notices when distributing an enabled binary.

The adapter supplies the standard `<cassert>` header before including upstream
templates, which use `assert` without including its declaration. Integration
and component variance calculations are implemented in the n4m adapter from the
published mathematical decomposition. Coordinate and response normalization
protect upstream numerical arithmetic; the declared product measure is preserved.

Six local patches are applied. Patches 1–3 are compatibility patches.
Patches 4–6 make a seeded forest the same on every conforming C++17 build.
The first, in
`cereal/external/rapidjson/document.h`, deletes
`GenericStringRef` copy assignment. Upstream's definition assigns to its const
pointer and length members, which Clang rejects when parsing the template.
Explicitly deleting that impossible operation preserves immutable-reference
semantics. The adapter never calls it.

The second, in `rfr/splits/binary_split_one_feature_rss_loss.hpp`, makes the
`compute_subspaces` categorical predicate accept `num_t` and explicitly convert
the bitset index to `std::size_t`, avoiding MSVC's implicit narrowing diagnostic.
Methods admits integral categorical codes in [0, 127], and upstream constructs
these subspaces from integer category indices. The conversion preserves those
indices and partition membership. No rounding or category admission is changed.

The third, also in `rfr/splits/binary_split_one_feature_rss_loss.hpp`,
replaces the second independent `if (ft > 0)` in `find_best_split` with
`else`. Methods instantiates the feature-type index as `unsigned`, so zero
(continuous) and its complement (categorical with `ft` categories) already
cover every value. The change makes the definite assignment of `loss`
explicit for MSVC C4701 without changing split losses, RNG consumption, tie
handling or category admission.

Upstream draws through `std::uniform_int_distribution`, `std::shuffle`,
`std::uniform_real_distribution` and `std::bernoulli_distribution`. The C++
standard specifies the `std::mt19937_64` engine, but not these algorithms.
libstdc++ (native) and libc++ (Emscripten) map the same engine words to
different bootstrap rows, feature orders, split points and category
assignments. As a result, one seed grew different forests in native and
WebAssembly builds. Patch 4 replaces those four sites in
`forests/regression_forest.hpp`, `trees/k_ary_tree.hpp` and
`splits/binary_split_one_feature_rss_loss.hpp`. The replacement calls
`rng.uniform_index(n)`, `rng.shuffle(first, last)`, `rng.uniform_unit()` and
`rng.fair_coin()` on the random-engine template argument. n4m supplies these
specified algorithms in `cpp/src/core/component_analysis/fanova_random.hpp`:

- integers use rejection of words below 2^64 mod n, then x mod n;
- shuffles use Fisher–Yates from the last position;
- reals use the top 53 bits times 2^-53;
- coins return `uniform_unit() < 1/2`.

The patched headers no longer compile with a standard engine.
Instantiation with an unspecified draw source fails at build time.

Patch 5 makes tie order specified in `splits/binary_split_one_feature_rss_loss.hpp`.
`std::sort` and `std::partition` leave equal elements in an
implementation-defined order. That order changes the summation order of split
statistics, the ranking of equal-mean categories and child sample order. The
two sorts become `std::stable_sort` and the two partitions in split search and
categorical ranking become `std::stable_partition`. Both outputs are unique for
a given input, and the root order is ascending row index. Equal feature values
and equal category means therefore keep the order of their predecessors.
Categories with equal means are ordered by code.
The `compute_subspaces` partition is unchanged; only the size of a categorical
subspace is used.

Patch 6 is in `util.hpp` and the unused out-of-bag branch of
`forests/regression_forest.hpp`. It writes `std::pow(d, 2)` as the product `d*d`.
GCC keeps a libm `pow` call under its default `-fmath-errno`. Clang/Emscripten
fold the call to a multiplication. glibc 2.35 `pow(x, 2.0)` differs from the
correctly rounded `x*x` for 16,997 of 20 million random doubles in [0.5, 1.5).
The product is the correctly rounded square that `pow` approximates.

The adapter uses only binary64. `long double` would be x87 extended on x86-64
Linux, binary128 on wasm32 and binary64 on MSVC and Apple arm64. FMA
contraction is disabled project-wide. `sqrt` is the only libm call left in the
adapter translation unit.

All other headers are unmodified. `SOURCES.sha256` records the shipped header
bytes, including all six patches. The historical probe
`docs/ranking_external_probes/rfr_probe.cpp` used unpatched upstream headers
and a standard engine.

The JSON archive pulled in by `rfr/forests/regression_forest.hpp` is never used by
n4m. Its RapidJSON derives member iterators from the C++17-deprecated
`std::iterator`, which MSVC reports as C4996/STL4015. The build therefore defines
RapidJSON's own `CEREAL_RAPIDJSON_NOMEMBERITERATORCLASS` switch (plain pointer
member iterators) as a PRIVATE definition on the targets that compile the adapter
(`n4m_core` in `cmake/ComponentBackends.cmake` and `n4m_fanova_kernel_tests`). No
vendored byte changes and no warning is disabled.
