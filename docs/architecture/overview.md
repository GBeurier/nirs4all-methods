# Library layers

The public C API translates matrix views, context options and parameter
records into calls to the native C++17 implementation. The generic estimator
roles expose fitting, transformation, prediction and fitted-state import and
export. Language bindings handle local array layouts, lifetime and errors.
[Estimator roles](../abi/estimator_roles.md) · [C ABI reference](../abi/reference.md)

Each catalog entry has a stable method ID. The scientific documentation links
that ID to its algorithm, parameters, references and executed evidence. Use the
comparison catalog to select the operation, data shape and runtime used in a
measurement. [Method index](../methods/index.md) · [Comparison methodology](../benchmarks/methodology.md)
