function test_n4m_namespace()
% test_n4m_namespace  Smoke the V1 +n4m namespace.

repo_root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
addpath(fullfile(repo_root, "bindings", "matlab"));

rand("seed", 1); randn("seed", 1);
n = 24; p = 6;
X = randn(n, p);
y = X(:, 1) - 0.25 * X(:, 3) + 0.01 * randn(n, 1);

% Read the same CLI manifest used to generate the MATLAB roles.
cli = getenv('N4M_CLI');
if isempty(cli)
    cli = fullfile(repo_root, 'build', 'dev-release', 'cpp', 'cli', 'n4m_cli');
end
if exist(cli, 'file')
    [status, payload] = system(sprintf('"%s" --manifest-json', cli));
    assert(status == 0);
    manifest = jsondecode(payload);
    ids = {manifest.methods.method_id};
    transfer = manifest.methods(strcmp(ids, 'utilities.transfer_metrics'));
    assert(numel(transfer.target_domain_alignment) == 2);
    temperature = manifest.methods(strcmp(ids, 'augmentation.environmental.temperature'));
    assert(strcmp(temperature.axis_unit_required, 'nm'));
    rosa = manifest.methods(strcmp(ids, 'models.multiblock.rosa'));
    assert(isequal(rosa.selection_outputs, {'selected_block_per_component'}));
else
    fprintf('Skipping the manifest JSON check because N4M_CLI is unavailable.\n');
end

v = n4m.version();
if isempty(v)
    error("n4m_namespace:version", "n4m.version returned an empty string");
end

[coefs, x_mean, y_mean, preds] = n4m.pls_fit(X, y, 2);

tol = 1e-12;
if any(~isfinite(coefs(:))) || any(~isfinite(x_mean(:))) || ...
   any(~isfinite(y_mean(:))) || any(~isfinite(preds(:)))
    error("n4m_namespace:finite", "n4m.pls_fit returned non-finite values");
end
expected_preds = (X - x_mean) * coefs + y_mean;
if max(abs(preds(:) - expected_preds(:))) > tol
    error("n4m_namespace:prediction", "n4m.pls_fit predictions are inconsistent");
end

mdl = n4m.fitrpls(X, y, "NumComponents", 2);
if ~strcmp(class(mdl), "n4m.Regression")
    error("n4m_namespace:class", "n4m.fitrpls returned %s", class(mdl));
end
pred = predict(mdl, X);
if numel(pred) ~= n || any(~isfinite(pred(:)))
    error("n4m_namespace:predict", "n4m.Regression predict output is invalid");
end

factory_mdl = n4m.fit("pls", X, y, "NumComponents", 2);
if ~strcmp(class(factory_mdl), "n4m.Regression")
    error("n4m_namespace:factory", "n4m.fit returned %s", class(factory_mdl));
end

crop = n4m.fit_diagnostics("preprocessing.resampling.crop", X, [], struct('start', 1, 'end', 3));
assert(isequal(crop.axis_positions, [1 2]));

diagnostics = n4m.fit_diagnostics("aom_pop.calibration", X, y, ...
    struct("max_components", 2, "max_depth", 1));
assert(numel(diagnostics.chain_names) == 10);
assert(any(strcmp(diagnostics.chain_names, native2unicode(uint8([71 97 117 115 115 105 97 110 32 207 131 50]), "UTF-8"))));
[~, row] = min(min(diagnostics.cv_scores, [], 2));
assert(diagnostics.selected_chain_index == mod(row - 1, numel(diagnostics.chain_names)));

affine = n4m.affine_predict([4, 2; -1, 3], [2, -1; 0.5, 3], [1, -2], 17);
assert(isequal(affine, [10, 0; 0.5, 8]));

fprintf("n4m namespace smoke OK (%s)\n", v);
end
