function predictions = affine_predict(X, coefficients, intercept, sourceTrainingSamples)
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% AFFINE_PREDICT Evaluate a fitted affine map through the native predictor.
% X contains one spectrum per row. Coefficients are features by targets,
% and intercept contains one value per target. Inputs must be real doubles.
% sourceTrainingSamples is optional provenance. Its default is zero.
if nargin < 4
    sourceTrainingSamples = 0;
end
predictions = n4m.n4m_affine_predict_mex(X, coefficients, intercept, sourceTrainingSamples);
end
