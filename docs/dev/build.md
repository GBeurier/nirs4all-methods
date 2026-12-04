# Build the native library

From the repository root, configure the release-mode developer preset, build
its targets and run CTest. Enable the benchmark executables for scientific
qualification.

```bash
cmake --preset dev-release -DN4M_BUILD_BENCH=ON
cmake --build --preset dev-release --parallel 4
ctest --preset dev-release --output-on-failure
```

The `cuda-on` preset enables cuBLAS and the device kernels. Matrix-vector
products on host buffers with at most 512 matrix elements use the portable
scalar reduction. This keeps the accumulation order for small fits with
near-cancelling inputs and avoids transferring those buffers to the device.
The larger host-buffer products and dedicated device paths continue to use
CUDA. Check the recorded dispatch before attributing a timing to the GPU.

Check the affected installed binding as well as the native suite. For the
published site, stage the shared renderer and run the documentation gates.
[Contributor workflow](workflow.md) · [Testing](testing.md) · [Building the documentation](documentation.md)
