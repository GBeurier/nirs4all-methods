# MATLAB / Octave binding

The current MATLAB/Octave binding lives in `bindings/matlab` and exposes the
`+n4m` namespace over the public ABI-2 `libn4m` C interface. `+n4m` is the
current package namespace, not the retired `+pls4all` route.

The checked public surface includes:

- `n4m.version`
- `n4m.pls_fit`
- `n4m.snv_transform`
- `n4m.savgol_transform`
- `n4m.kennard_stone_split`
- generated method/model wrappers backed by `n4m_method_fit_mex` and
  `n4m_model_fit_mex`, including `gpr_pls`, `mb_pls`, `pls_diagnostics`,
  selection functions, and corresponding regression classes

The Octave path is CI-gated by `.github/workflows/cross-binding-parity.yml`,
which builds `libn4m`, compiles the MEX shims with
`bindings/matlab/build_mex.m`, then runs `bindings/matlab/test/test_parity.m`
and `bindings/matlab/test/test_n4m_namespace.m`.
The Octave tests exercise the shared source package. Run MATLAB
separately to check compatibility with that runtime.

See the [MATLAB / Octave package README](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/matlab/README.md) for build commands and examples.
