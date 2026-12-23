% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_fit_options()
% An option of n4m.fit must reach the native fit.
rand("seed", 5); randn("seed", 5);
T = randn(42, 4);
X = T * randn(4, 30) + 0.2 * randn(42, 30);
y = T(:, 1) - 0.5 * T(:, 2) + 0.3 * randn(42, 1);
target = 1.1 * X + 0.2 * randn(42, 30);
labels = struct("y_labels", int32(T(:, 1) > 0) + int32(T(:, 1) > 0.8));

predictions_of = @(result) result.predictions;

% Random subspaces: each option alone, against the function with the same setting.
defaults = n4m.fit("random_subspace_pls", X, y, "NumComponents", 3);
assert(isequal(defaults.Output, predictions_of(n4m.random_subspace_pls(X, y, 3, 50, 10, 0))));
settings = {"NEstimators", 7, [7 10 0]; "FeaturesPerSubspace", 4, [50 4 0]; "Seed", 9, [50 10 9]};
for i = 1:3
    model = n4m.fit("random_subspace_pls", X, y, "NumComponents", 3, settings{i, 1}, settings{i, 2});
    v = settings{i, 3};
    expected = n4m.random_subspace_pls(X, y, 3, v(1), v(2), v(3));
    assert(isequal(model.Output, predictions_of(expected)));
    assert(max(abs(model.Output - defaults.Output)) > 1e-3);
end
% One subspace of all columns is ordinary PLS: here least squares on three columns.
model = n4m.fit("random_subspace_pls", X(:, 1:3), y, "NumComponents", 3, ...
    "NEstimators", 1, "FeaturesPerSubspace", 3);
design = [ones(42, 1) X(:, 1:3)];
assert(max(abs(model.Output - design * (design \ y))) < 1e-9);
% A field of Params wins, as before.
model = n4m.fit("random_subspace_pls", X, y, "NumComponents", 3, "NEstimators", 7, ...
    "Params", struct("n_estimators", int32(50)));
assert(isequal(model.Output, defaults.Output));

% Sparse PLS-DA: a high threshold sets coefficients to zero.
dense = n4m.fit("sparse_pls_da", X, y, "Params", labels, "Lambda", 0.05);
unset = n4m.fit("sparse_pls_da", X, y, "Params", labels);
sparse = n4m.fit("sparse_pls_da", X, y, "Params", labels, "Lambda", 0.8);
zeros_of = @(model) sum(all(getfield(raw_result(model), "coefficients") == 0, 2));
assert(isequal(raw_result(dense), raw_result(unset)));
assert(zeros_of(sparse) > zeros_of(dense));

% Blocks and target instrument, given as options or in Params.
sizes = struct("block_sizes", int64([18 12]));
by_params = n4m.fit("rosa", X, y, "Params", sizes);
by_option = n4m.fit("rosa", X, y, "BlockSizes", [18 12]);
assert(isequal(by_option.Output, by_params.Output));
transfer = n4m.fit("ds", X, y, "XTarget", target);
assert(max(max(abs(transfer.Output - X * (X \ target)))) < 1e-8);
piecewise = n4m.fit("pds", X, y, "XTarget", target);
assert(isequal(piecewise.Output, predictions_of(n4m.pds(X, target))));

% Monitoring limits: 0.05 if Alpha is not given, although Alpha is 0.5 for ECR.
monitored = struct("X_monitor", target);
limit = @(varargin) getfield(raw_result(n4m.fit("pls_monitoring", X, y, ...
    "Params", monitored, "PredictionKey", "t2", varargin{:})), "t2_threshold");
native = @(alpha) getfield(n4m.pls_monitoring(X, y, target, 2, alpha), "t2_threshold");
assert(limit() == native(0.05) && limit("Alpha", 0.3) == native(0.3));
assert(limit("Alpha", 0.3) < limit());
fprintf("test_fit_options: all checks passed\n");
end
