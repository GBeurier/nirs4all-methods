# LVSE in AOM calibration

See [LVSE and GCU spectral encoders](preprocessing_feature_selection_spectral_encoding.md)
for the algorithms, parameter limits and standalone examples.

Pass the desired LVSE windows to the calibration regressor.

```python
from n4m.model_selection.aom_calibration import AOMPLSRegressor

model = AOMPLSRegressor(lvse=[(16, 1, 0), (32, 2, 0.5)]).fit(X_train, y_train)
prediction = model.predict(X_test)
```

Each tuple gives `(width, rank, overlap[, standardize])`. Each configuration
adds a local projection after the selected preprocessing steps. The fitted
projection and its offset are included in the calibration coefficients.
For branches with SNV or MSC, apply that scatter correction to each new row.
GCU is available separately as a nonlinear encoder.

Fit the encoder inside each training fold. Fitting it before model selection
would let the validation spectra influence the learned basis.
