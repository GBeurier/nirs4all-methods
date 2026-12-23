% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_predict_new_rows()
% predict(mdl, X) must predict the rows of X, not repeat the training output.
rand("seed", 3); randn("seed", 3);
n = 60; p = 30; tr = 1:42; new = 43:60;
T = randn(n, 4);
X = T * randn(4, p) + 0.05 * randn(n, p);
y = T(:, 1) - 0.5 * T(:, 2) + 0.05 * randn(n, 1);
labels = double(T(:, 1) > 0) + double(T(:, 1) > 0.8);
times = exp(-0.5 * T(:, 1) + 0.2 * randn(n, 1));
events = double(rand(n, 1) > 0.2);
target = 1.1 * X + 0.02 * randn(n, p);
groups = floor((0:p - 1) / 6);
A = X(tr, :); B = X(new, :); ya = y(tr); la = labels(tr);
order = numel(tr):-1:1;

blocks = struct("block_sizes", int64([18 12]));
so = blocks; so.n_components_per_block = int32([2 1]);
class_fit = struct("y_labels", int32(la));
aux_labels = struct("labels", la.');
bank = struct("max_components", 3, "cv", 3, "op_kinds", [0 8 8 9 9 9 7 7 15], ...
    "param_offsets", [0 0 2 4 7 10 13 14 15 16], ...
    "op_params", [11 2 21 3 11 2 1 21 3 1 11 2 2 1 2 1]);
folds = struct("fold_ids", floor((0:41) / 14));
three = struct("n_components", 3);
regress = @(role, Z) role.predict(Z);
ids = @(role, Z) double(role.predict(Z)).';
decisions = @(role, Z) role.decisionFunction(Z);
moved = @(role, Z) role.transform(Z);

% name, Params of n4m.fit, method_id, role settings, role targets, role inputs, role call
cases = { ...
    "random_subspace_pls", struct("n_estimators", int32(12), "seed", int32(5)), "models.ensembles.random_subspace_pls", ...
        struct("n_components", 3, "n_estimators", 12, "seed", 5), ya, struct(), regress; ...
    "gpr_pls", struct("length_scale", 2), "models.specialized.gpr_pls", ...
        struct("n_components", 3, "length_scale", 2, "noise_level", 1e-4), ya, struct(), regress; ...
    "lw_pls", struct("n_neighbors", int32(15)), "models.local.lw_pls", ...
        struct("n_components", 3, "n_neighbors", 15, "mode", 'knn'), ya, struct(), regress; ...
    "rosa", blocks, "models.multiblock.rosa", three, ya, struct("block_sizes", [18 12]), regress; ...
    "so_pls", so, "models.multiblock.so_pls", ...
        struct("n_components_per_block", [2 1]), ya, struct("block_sizes", [18 12]), regress; ...
    "fused_sparse_pls", struct("fusion_lambda", 0.02), "models.sparse.fused_sparse_pls", ...
        struct("n_components", 3, "l1_lambda", 0.05, "fusion_lambda", 0.02), ya, struct(), regress; ...
    "group_sparse_pls", struct("group_assignment", int32(groups), "keep_groups", int32(2)), ...
        "models.sparse.group_sparse_pls", struct("n_components", 3, "keep_groups", 2), ...
        ya, struct("feature_groups", groups), regress; ...
    "aom_pls", struct(), "aom_pop.aom_pls", bank, ya, folds, regress; ...
    "pop_pls", struct(), "aom_pop.pop_pls", bank, ya, folds, regress; ...
    "pls_lda", class_fit, "models.classification.pls_lda", three, [], aux_labels, ids; ...
    "pls_logistic", class_fit, "models.classification.pls_logistic", three, [], aux_labels, ids; ...
    "pls_qda", class_fit, "models.classification.pls_qda", three, [], aux_labels, decisions; ...
    "sparse_pls_da", class_fit, "models.sparse.sparse_pls_da", three, [], aux_labels, ...
        @(role, Z) double(double(role.predict(Z)) == 0:2); ...
    "pls_cox", struct("survival_times", times(tr), "event_indicators", int32(events(tr))), ...
        "models.heads.pls_cox", three, [times(tr) events(tr)], struct(), regress; ...
    "ds", struct("X_target", target(tr, :)), "models.transfer.ds", ...
        struct(), [], struct("X_target", target(tr, :)), moved; ...
    "pds", struct("X_target", target(tr, :), "window_half_width", int32(1)), "models.transfer.pds", ...
        struct("window_half_width", 1), [], struct("X_target", target(tr, :)), moved};

for i = 1:size(cases, 1)
    name = char(cases{i, 1});
    mdl = n4m.fit(name, A, ya, "NumComponents", 3, "Params", cases{i, 2});
    training = predict(mdl, A);
    % The training rows keep the values of the fit.
    fields = raw_result(mdl);
    assert(isequal(training, double(fields.predictions)) && isequal(training, mdl.Output), name);
    % The class IDs are a row vector, all other outputs have one row per sample.
    row = @(value, k) value(k, :);
    if any(strcmp(name, {"pls_lda", "pls_logistic"})), row = @(value, k) value(:, k); end
    % The same rows in another order, alone, or mixed: each row keeps its value.
    near(predict(mdl, A(order, :)), row(training, order), name);
    near(predict(mdl, A(7, :)), row(training, 7), name);
    % New rows get the values of the native role.
    role = n4m.RolePipeline({struct("method_id", char(cases{i, 3}), "params", cases{i, 4})});
    role.fit(A, cases{i, 5}, cases{i, 6});
    fresh = predict(mdl, B);
    near(fresh, cases{i, 7}(role, B), name);
    near(predict(mdl, B(5, :)), row(fresh, 5), name);
    near(transform(mdl, B), fresh, name);
    refused(@() predict(mdl, B(:, 1:end - 1)), "n4m:shape");
end

% Direct standardization is least squares between the two instruments, and the
% Cox output is linear in the row.
cox = n4m.fit("pls_cox", A, ya, "NumComponents", 3, "Params", cases{14, 2});
fields = raw_result(cox);
near(predict(cox, B), (B - fields.x_mean) * fields.coefficients, "pls_cox");
ds = n4m.fit("ds", A, ya, "Params", cases{15, 2});
near(predict(ds, B), B * (A \ target(tr, :)), "ds");

% The other row outputs of the classifiers.
lda = n4m.fit("pls_lda", A, ya, "NumComponents", 3, "Params", class_fit, "PredictionKey", "decision_scores");
near(predict(lda, A(order, :)), lda.Output(order, :), "pls_lda decision_scores");
logistic = n4m.fit("pls_logistic", A, ya, "NumComponents", 3, "Params", class_fit, "PredictionKey", "probabilities");
near(predict(logistic, A(order, :)), logistic.Output(order, :), "pls_logistic probabilities");
near(sum(predict(logistic, B), 2), ones(numel(new), 1), "pls_logistic probabilities");

% What the role cannot give for new rows is refused, and stays readable.
gpr = n4m.fit("gpr_pls", A, ya, "NumComponents", 3, "PredictionKey", "predictive_variance");
assert(isequal(predict(gpr, A), gpr.Output));
refused(@() predict(gpr, B), "n4m:nopredict");
scaled = class_fit; scaled.scale_x = int32(1);
lda = n4m.fit("pls_lda", A, ya, "NumComponents", 3, "Params", scaled);
assert(numel(predict(lda, A)) == numel(tr));
refused(@() predict(lda, B), "n4m:nopredict");

% AOM preprocessing: n4m_method_fit_mex accepts one operator, the identity.
for gate = 0:1
    aom = n4m.fit("aom_preprocess", A, ya, "PredictionKey", "transformed", ...
        "Params", struct("n_operators", int32(1), "gating_mode", int32(gate)));
    assert(isequal(transform(aom, A), aom.Output));
    near(transform(aom, B), B, "aom_preprocess");
    near(predict(aom, B(5, :)), B(5, :), "aom_preprocess one row");
end

% ON-PLS: scores of the rows of X, and no predictions.
unique_parts = struct("block_sizes", int64([18 12]), "n_joint", int32(2), "n_unique_per_block", int32([1 2]));
on = n4m.fit("on_pls", A, ya, "Params", unique_parts);
fields = n4m.fit_diagnostics('models.multiblock.on_pls', A, [], ...
    struct("n_joint", 2, "n_unique_per_block", [1 2]), struct("block_sizes", [18 12]));
scores = transform(on, A);
near(scores, [fields.joint_scores_0 fields.joint_scores_1], "on_pls training scores");
near(transform(on, A(order, :)), scores(order, :), "on_pls order");
fresh = transform(on, B);
assert(size(fresh, 1) == numel(new));
near(transform(on, B(5, :)), fresh(5, :), "on_pls one row");
refused(@() predict(on, B), "n4m:nopredict");

% T2 and Q of PLS, computed here (one response).
center = mean(A); E = A - center; f = ya - mean(ya); W = []; L = []; S = [];
for i = 1:3
    w = E' * f; w = w / norm(w); s = E * w; l = E' * s / (s' * s);
    E = E - s * l'; W = [W w]; L = [L l]; S = [S s];
end
project = @(Q) (Q - center) * (W / (L' * W));
t2 = @(Q) sum(project(Q) .^ 2 ./ var(S), 2).';
q = @(Q) sum((Q - center - project(Q) * L') .^ 2, 2).';
for key = {"t2", "q"}
    if strcmp(key{1}, "t2"), own = t2; else, own = q; end
    diagnostic = n4m.fit(["pls_diagnostic_" char(key{1})], A, ya, "NumComponents", 3, "PredictionKey", key{1});
    assert(isequal(predict(diagnostic, A), diagnostic.Output));
    near(diagnostic.Output, own(A), "pls_diagnostic training rows");
    near(predict(diagnostic, B), own(B), "pls_diagnostic new rows");
    near(predict(diagnostic, B(5, :)), own(B(5, :)), "pls_diagnostic one row");
    near(predict(diagnostic, A(order, :)), own(A(order, :)), "pls_diagnostic order");
end
dmodx = n4m.fit("pls_diagnostic_dmodx", A, ya, "NumComponents", 3, "PredictionKey", "dmodx");
near(predict(dmodx, A), sqrt(q(A) / (p - 3)), "dmodx training rows");
refused(@() predict(dmodx, B), "n4m:nopredict");

% Monitoring: ten rows far from the model are alarms, whatever X_monitor was.
far = B; far(1:10, :) = far(1:10, :) + 5 * randn(10, p);
alarms = n4m.fit("pls_monitoring", A, ya, "NumComponents", 3, ...
    "Params", struct("X_monitor", B), "PredictionKey", "any_alarms");
assert(isequal(predict(alarms, B), alarms.Output));
native = n4m.procedure('diagnostics.pls_monitoring', A, ...
    struct("n_components", 3, "scale_x", false, "scale_y", false), far, ya);
found = predict(alarms, far);
assert(isequal(found, double(native.any_alarms(:)')) && all(found(1:10)));
near(predict(alarms, far(order(end - 17:end), :)), found(order(end - 17:end)), "pls_monitoring order");
near(predict(alarms, far(1, :)), 1, "pls_monitoring one row");
statistic = n4m.fit("pls_monitoring", A, ya, "NumComponents", 3, ...
    "Params", struct("X_monitor", B), "PredictionKey", "t2");
near(predict(statistic, B), t2(B), "pls_monitoring monitored rows");
near(predict(statistic, far), t2(far), "pls_monitoring other rows");
near(predict(statistic, A), t2(A), "pls_monitoring reference rows");

% Recursive PLS. With as many components as columns, PLS is least squares.
Z = X(:, 1:5); window = 20;
ols = @(rows, Q) [ones(size(Q, 1), 1) Q] * ([ones(numel(rows), 1) Z(rows, :)] \ y(rows));
mdl = n4m.fit("recursive_pls", Z(tr, :), ya, "NumComponents", 5, "WindowSize", window);
yhat = predict(mdl, Z(tr, :));
assert(all(isnan(yhat(1:window))));
rolling = zeros(numel(tr) - window, 1);
for i = window + 1:numel(tr), rolling(i - window) = ols(i - window:i - 1, Z(i, :)); end
near(yhat(window + 1:end), rolling, "recursive_pls");
last = numel(tr) - window + 1:numel(tr);
near(predict(mdl, Z(new, :)), ols(last, Z(new, :)), "recursive_pls new rows");
near(predict(mdl, Z(tr(order), :)), ols(last, Z(tr(order), :)), "recursive_pls order");
near(predict(mdl, Z(50, :)), ols(last, Z(50, :)), "recursive_pls one row");
rest = ya(window + 1:end);
near(mdl.Rmse, sqrt(mean((rolling - rest) .^ 2)), "recursive_pls rmse");
near(loss(mdl, Z(tr, :), ya), mean((rolling - rest) .^ 2), "recursive_pls loss");
near(score(mdl, Z(tr, :), ya), 1 - sum((rolling - rest) .^ 2) / sum((rest - mean(rest)) .^ 2), "recursive_pls score");
fprintf("test_predict_new_rows: all checks passed\n");
end

function near(actual, expected, name)
assert(isequal(size(actual), size(expected)), sprintf("%s: size", name));
gap = max(abs(actual(:) - expected(:)));
assert(gap <= 1e-8 * max(1, max(abs(expected(:)))), sprintf("%s: difference %g", name, gap));
end

function refused(call, identifier)
caught = '';
try, call(); catch e, caught = e.identifier; end
assert(strcmp(caught, identifier), sprintf("expected %s, got '%s'", identifier, caught));
end
