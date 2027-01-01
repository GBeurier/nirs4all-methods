# Inputs, fitted state and model exchange

A method ID identifies a native algorithm. A reference identifies a separate
implementation, frozen output or analytic witness used to check a particular
operation. A binding identifies the path a host uses to execute Methods.
These identities are recorded separately so that a binding-to-native agreement
and a comparison with an independent library can be reviewed individually.

## Inputs and fitted state

A spectral matrix has samples in rows and features in columns. A supervised
fit also receives its training targets. Reuse the fitted preprocessing and
model state on held-out rows. The role manifest declares the accepted inputs,
parameters, operations and state format for each supported estimator.

The PLS model lifecycle uses a context for execution options and diagnostics,
a configuration for algorithm and preprocessing parameters, and a model handle
for fitted state. Other operations expose their own procedure or generic
estimator roles. Read the method page to choose the applicable contract.
[Generic roles](../abi/estimator_roles.md) · [Matrix views and ownership](../architecture/memory_model.md)

## Reading a comparison

Start with the method, operation and scenario. The dataset seed identifies
the generated input. A stochastic method can also have its own algorithm
seed. A binding delta compares outputs with the native result. A reference
delta compares the named operands using the reported metric and tolerance.
For held-out prediction profiles, the score measures prediction error against
held-out responses.

The method catalog links each observation to its evidence and all available
builds. Missing results and expected refusals remain visible alongside
successful comparisons. [Validation protocol](../benchmarks/protocol.md) ·
[Comparison data contract](../dashboard_contract.md)

## Exchanging a fitted model

Use the serializer documented for the specific surface. The native model,
generic estimator and pipeline formats have distinct envelopes and version
checks. This release imports N4MM, N4ME, N4MP, N4MF and N4MC states written
with ABI 2.32. Fit models from earlier releases again. After transfer between
bindings, compare predictions on the same inputs.
[Fitted-model serialization](../architecture/serialization.md) · [C ABI stability](../abi/stability_policy.md)
