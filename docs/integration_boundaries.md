# Methods and nirs4all integration

Use the [method catalog](methods/index.md) to find the native operation and
its available bindings. The Python `n4m` package exposes numerical methods
through generic roles. The `pls4all` distribution packages a subset of the
same engine. See the [Python binding guide](bindings/python.md) for entry points.

## Native tuning / conformal / robustness capability boundary

- Methods supplies portable numerical kernels and fitted state.
  `n4m.model_selection.finetune_estimator(...)` evaluates a native estimator
  over an explicit validation plan and search space and returns the trial
  trace. DAG-ML owns graph execution, fold scheduling and selection scope.
- The nirs4all Python SDK composes dataset and pipeline lifecycles in
  `nirs4all.run(pipeline, dataset, tuning=...)`. Its conformal API includes
  `nirs4all.calibrate(model, data)` and
  `nirs4all.predict_calibrated(calibration, prediction)`.
  DAG-ML owns generic identity-aligned conformal score, quantile and
  application operations.
- The Python SDK exposes `nirs4all.robustness(model, data)` and
  `nirs4all.robustness_report(data, reference, scenarios)` for robustness
  assessment and export. Studio and other hosts consume the `nirs4all`
  artifact/schema surfaces for presentation and workspace operations.
- Thin translation layers over the C ABI must not reimplement
  tuning/conformal/robustness logic or infer guarantees. Read scope,
  qualification and invalidation from the operation's owning result.
