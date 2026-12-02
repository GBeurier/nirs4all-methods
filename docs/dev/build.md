# Build the native library

From the repository root, configure the release-mode developer preset, build
its targets and run CTest. Enable the benchmark executables for scientific
qualification.

```bash
cmake --preset dev-release -DN4M_BUILD_BENCH=ON
cmake --build --preset dev-release --parallel 4
ctest --preset dev-release --output-on-failure
```

Check the affected installed binding as well as the native suite. For the
published site, stage the shared renderer and run the documentation gates.
[Contributor workflow](workflow.md) · [Testing](testing.md) · [Building the documentation](documentation.md)
