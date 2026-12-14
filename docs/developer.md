# For developers and API reference

Programming interfaces of each language, the C library, architecture, contracts, audits and contributor workflow.

## Quick links

- **R2 native artifact** — [preflight matrix](native-default-r2.md) · [wire contract](architecture/serialization.md)
- **Architecture** — [inputs, fitted state and model exchange](architecture/inputs_and_state.md) · [overview](architecture/overview.md) · [memory model](architecture/memory_model.md) · [error model](architecture/error_model.md) · [threading](architecture/threading.md) · [serialization](architecture/serialization.md)
- **ABI** — [reference](abi/reference.md) · [stability policy](abi/stability_policy.md) · [changes log](abi/changes_log.md) · [ABI 2.0 migration guide](MIGRATION_ABI2.md)
- **Explanations** — [SHAP family, LIME, occlusion and TreeSHAP](EXPLAIN.md) · [envelope schema](explain/explanation_v1.schema.json)
- **Bindings** — [Python](bindings/python.md) · [R](bindings/r.md) · [MATLAB / Octave](bindings/matlab.md) · [JavaScript / WebAssembly](bindings/js.md) · [Rust crate](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/rust/n4m)
- **Parity** — [methodology](parity/methodology.md) · {doc}`tolerances <parity/tolerances>`
- **About** — [global bibliography](bibliography.md)
- **Benchmarks** — [index](benchmarks/index.md) · [overview](benchmarks/overview.md) · [validation protocol](benchmarks/protocol.md)
- **Development** — [Coding agent instructions](https://github.com/GBeurier/nirs4all-methods/blob/main/AGENT_OPERATIONS.md) · [documentation](dev/documentation.md) · [workflow](dev/workflow.md) · [build](dev/build.md) · [testing](dev/testing.md) · [style](dev/style.md) · [release process](dev/release_process.md)

```{toctree}
:maxdepth: 2

ARCHITECTURE
abi/reference
abi/estimator_roles
abi/multimodal_classifier
abi/multimodal_pipeline
abi/stability_policy
abi/changes_log
MIGRATION_ABI2
EXPLAIN
FANOVA
MIXED_EFFECTS
RANKING
SHARED_SCORING_CONTRACT
COMPONENT_ANALYSIS_VALIDATION
architecture/inputs_and_state
architecture/overview
architecture/memory_model
architecture/error_model
architecture/threading
architecture/serialization
architecture/aom_routing
architecture/ordered_search_space
native-default-r2
benchmarks/index
benchmarks/overview
benchmarks/local-qualification-1-6-1
benchmarks/cli-slowdowns
benchmarks/representative_nirs_pca
landing/dashboard
dashboard_contract
integration_boundaries
bindings/python
bindings/r
bindings/matlab
bindings/js
parity/methodology
parity/tolerances
parity/estimator_roles_coverage
parity/pls_logistic_reference
parity/beads_solver_sensitivity
parity/mixed_effects_optimizer
parity/airpls_stopping
parity/campaign_divergences
parity/selector_published_references
parity/missing_aware_nipals_imputation
parity/portable_stack_recipes
parity/preflight_pca_weak_scores
dev/index
```
