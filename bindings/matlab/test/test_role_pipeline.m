function test_role_pipeline(fixturePath)
% Real MEX/native lifecycle, layout, typed inputs and N4ME refusal checks.
% No mock MEX, numerical host estimator, or skipped native checks.
if nargin < 1
    fixturePath = getenv('N4M_ROLE_PIPELINE_FIXTURE');
end
if isempty(fixturePath)
    repoRoot = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    fixturePath = fullfile(repoRoot, 'parity', 'fixtures', 'role_pipeline_negative.json');
end
[~, ~, extension] = fileparts(fixturePath);
if ~strcmp(extension, '.m') && exist('OCTAVE_VERSION', 'builtin')
    error('n4m:test_fixture', ['Octave jsondecode drops embedded NULs in feature names. ' ...
        'Use export_role_pipeline_fixture.py and pass the generated .m fixture.']);
end
X = [1 0 2; 0 1 -1; -1 0 1; 0 -1 1; 1 1 1; -1 -1 -2];
Y = [2 1; 3 -1; -2 -1; -3 1; 5 0; -5 0];
bank = struct('chain_offsets', [0 1 2], 'op_kinds', [0 7], 'param_offsets', [0 0 1], 'chain_params', 1);
for campaign = {'aom_pop.aom_chain_screen_refit', 'aom_pop.aom_staged_chain_campaign'}
    if strcmp(campaign{1}, 'aom_pop.aom_staged_chain_campaign'), bank.stage_offsets = [0 1 2]; end
    fitted = n4m.RolePipeline({step(campaign{1}, bank)});
    fitted.fit(X, Y(:,1));
    assert(all(isfinite(fitted.predict(X))));
    fitted.close();
end
% The column scalers give their input back, also after export and import. The
% last column is constant: it comes back to its constant.
S = [1 200 5; 2 400 5; 4 100 5; 3 50 5];
scalers = cellfun(@(name) step(['preprocessing.scaling.' name], struct()), ...
    {'standard_scale', 'simple_scale', 'normalize', 'baseline'}, 'UniformOutput', false);
for recipe = {scalers(1), scalers(2), scalers(3), scalers(4), scalers}
    fitted = n4m.RolePipeline(recipe{1});
    fitted.fit(S);
    assert(max(max(abs(fitted.inverseTransform(fitted.transform(S)) - S) ./ S)) < 1e-12);
    imported = n4m.RolePipeline(recipe{1});
    imported.importStates(fitted.exportStates());
    assert(isequal(imported.inverseTransform(fitted.transform(S)), ...
        fitted.inverseTransform(fitted.transform(S))));
    imported.close();
    fitted.close();
end
fitted = n4m.RolePipeline({step('preprocessing.scatter.snv', struct())});
fitted.fit(S);
expect_refusal(@() fitted.inverseTransform(S), 'not part of this method');
fitted.close();
featureNames = {'source:nir/first.column', 'source:nir/second', 'source:nir/third'};
steps = {step('models.regularized.ridge', struct('alpha', 0, ...
    'center_x', true, 'scale_x', false, 'center_y', true))};
model = n4m.RolePipeline(steps, featureNames, struct('num_threads', 1));
assert(~model.isFitted());
expect_refusal(@() model.predict(X, featureNames), 'not fitted');
model.fit(X, Y);
assert(model.isFitted() && model.nFeaturesIn() == 3 && model.nOutputs() == 2);
assert(isequal(model.featureNames(), featureNames));
% Independent exact affine targets check both strides and target-column order.
assert_close(model.predict(X, featureNames), Y);
[B, b] = model.inputAffineCoefficients();
assert(isequal(size(B), [3 2]) && isequal(size(b), [1 2]));
assert_close(X * B + b, Y);
ridge = step('models.regularized.ridge', struct('alpha', 0.1));
affine = n4m.RolePipeline({step('preprocessing.baselines.detrend', struct('polyorder', 1)), ridge});
affine.fit(X, Y);
[B, b] = affine.inputAffineCoefficients();
assert_close(X * B + b, affine.predict(X));
s = n4m.explain_linear(affine, X, X);
assert_close(reshape(sum(s.attributions, 2), size(s.expected)) + s.expected, s.predictions);
affine.close();
nonaffine = n4m.RolePipeline({step('preprocessing.scatter.snv', struct()), ridge});
nonaffine.fit(X, Y);
expect_refusal(@() affine_result(nonaffine), 'step 0');
expect_refusal(@() n4m.explain_linear(nonaffine, X, X), 'step 0');
nonaffine.close();
assert_close(model.transform(X, featureNames), X);
assert(isequal(size(model.predict(zeros(0, 3), featureNames)), [0 2]));
info = model.stepsInfo();
assert(strcmp(info.method_id, 'models.regularized.ridge'));
assert(strcmp(info.role, 'regressor') && info.state_index == 0);
assert(~info.contains_training_rows && info.n_features_in == 3);
states = model.exportStates();
assert(iscell(states) && numel(states) == 1 && isa(states{1}, 'uint8'));
assert(isequal(char(states{1}(1:4)), 'N4ME'));
replay = n4m.RolePipeline(steps, featureNames);
replay.importStates(states);
assert_close(replay.predict(X, featureNames), Y);
assert(isequal(replay.exportStates(), states));

expect_refusal(@() model.predict(X, featureNames([2 1 3])), 'reordered');
expect_refusal(@() model.predict(X(:, 1:2)), 'columns');
predictionBeforeNamesRefusal = model.predict(X, featureNames);
expect_refusal(@() model.setFeatureNames(featureNames), 'before fit or import', ...
    'n4m:role_pipeline');
predictionAfterNamesRefusal = model.predict(X, featureNames);
assert(isequal(typecast(predictionBeforeNamesRefusal(:), 'uint64'), ...
    typecast(predictionAfterNamesRefusal(:), 'uint64')));
expect_refusal(@() model.fit(X, Y, struct('groups', int64(1:6))), 'groups');
assert_close(model.predict(X, featureNames), Y); % failed refit did not erase state
expect_refusal(@() model.fit(X, Y(1:5, :)), ...
    'fit input has an incompatible length ''y''', 'n4m:role_pipeline');
assert_close(model.predict(X, featureNames), Y);
expect_refusal(@() model.fit(sparse(X), Y), 'full real');
expect_refusal(@() model.fit(complex(X, ones(size(X))), Y), 'full real');
expect_refusal(@() model.fit(reshape(1:24, [2 3 4]), Y), 'two-dimensional');
expect_refusal(@() model.fit(X, Y, struct('unused', 1)), 'unknown');
expect_refusal(@() model.predict(X, {'one'}), 'count');
expect_refusal(@() model.predict(X, {'one', 'one', 'third'}), 'column');
expect_refusal(@() model.decisionFunction(X), 'unsupported');
expect_refusal(@() model.predictLabels(X), 'unsupported');
expect_refusal(@() model.saveobj(), 'cannot be saved');
expect_refusal(@() n4m.RolePipeline.loadobj(struct()), 'cannot be loaded');

bad = states;
bad{1}(1) = uint8(0);
expect_refusal(@() replay.importStates(bad), 'state');
assert_close(replay.predict(X, featureNames), Y); % failed import preserved state
expect_refusal(@() replay.importStates({}), 'state');
expect_refusal(@() replay.importStates({double(states{1})}), 'uint8');
expect_refusal(@() replay.importStates({[states{1}; states{1}]}), 'vector');
other = n4m.RolePipeline({step('models.regularized.ridge', struct('alpha', 1))}, featureNames);
expect_refusal(@() other.importStates(states), 'alpha');
limited = n4m.RolePipeline(steps, featureNames, struct('max_state_bytes', 16));
expect_refusal(@() limited.importStates(states), 'state');
assert(~limited.isFitted());
limited.close();
other.close();

% Native defaults agree with explicitly supplied defaults; no host default table.
defaults = n4m.RolePipeline({step('models.regularized.ridge', struct())});
explicit = n4m.RolePipeline({step('models.regularized.ridge', ...
    struct('alpha', 1, 'center_x', true, 'scale_x', true, 'center_y', true))});
defaults.fit(X, Y);
explicit.fit(X, Y);
assert_close(defaults.predict(X), explicit.predict(X));
assert(isequal(defaults.exportStates(), explicit.exportStates()));
defaults.close();
explicit.close();

% DOUBLE_ARRAY, ENUM, BOOL and INT parameter marshaling plus auxiliary axis.
resampled = n4m.RolePipeline({ ...
    step('preprocessing.resampling.resampler', struct('target_wavelengths', [1000 1002], ...
        'method', 'nearest', 'bounds_error', true, 'tgt_n', int32(0))), ...
    step('models.regularized.ridge', struct('alpha', 0))});
resampled.fit(X, Y(:, 1), struct('axis', [1000 1001 1002]));
assert_close(resampled.transform(X), X(:, [1 3]));
assert(resampled.transformCols() == 2);
roundtrip(resampled, { ...
    step('preprocessing.resampling.resampler', struct('target_wavelengths', [1000 1002], ...
        'method', 'nearest', 'bounds_error', true, 'tgt_n', int32(0))), ...
    step('models.regularized.ridge', struct('alpha', 0))}, X);
resampled.close();

% INT_ARRAY parameters and block_sizes reach the native multiblock engine.
blocks = {step('models.multiblock.so_pls', struct('n_components_per_block', int64([1 1])))};
multiblock = n4m.RolePipeline(blocks);
multiblock.fit(X, Y(:, 1), struct('block_sizes', int64([1 2])));
roundtrip(multiblock, blocks, X);
multiblock.close();

% A transformer inside the same native recipe receives all target columns.
multi = {step('models.pls.pls_regression', struct('n_components', 2)), ...
         step('models.pls.pls_regression', struct('n_components', 2))};
supervised = n4m.RolePipeline(multi);
supervised.fit(X, Y);
assert(isequal(size(supervised.predict(X)), [6 2]));
roundtrip(supervised, multi, X);
supervised.close();

% Class IDs stay exact int64 values; native role decides predict's operation.
classSteps = {step('models.classification.pls_lda', struct('n_components', 1))};
labels = int64([10; 20; 10; 20; 10; 20]);
classifier = n4m.RolePipeline(classSteps, featureNames);
classifier.fit(X, [], struct('labels', labels));
assert(isequal(classifier.classes(), int64([10 20])));
assert(isequal(classifier.predict(X, featureNames), classifier.predictLabels(X, featureNames)));
assert(isa(classifier.predict(X), 'int64'));
assert(isequal(size(classifier.decisionFunction(X)), [6 2]));
assert(isequal(size(classifier.predict(zeros(0, 3))), [0 1]));
expect_refusal(@() classifier.predictProba(X), 'unsupported');
classReplay = n4m.RolePipeline(classSteps, featureNames);
classReplay.importStates(classifier.exportStates());
assert(isequal(classifier.predict(X), classReplay.predict(X)));
expect_refusal(@() classifier.fit(X, [], struct('labels', ...
    repmat(bitshift(uint64(1), 63), 6, 1))), 'int64');
classReplay.close();
classifier.close();

% Probability output uses the native classifier's width and column-major view.
probabilitySteps = {step('models.classification.pls_logistic', struct('n_components', 1))};
probabilityModel = n4m.RolePipeline(probabilitySteps);
probabilityModel.fit(X, [], struct('labels', labels));
probability = probabilityModel.predictProba(X);
assert(isequal(size(probability), [6 2]));
assert(all(isfinite(probability(:))) && all(probability(:) >= 0));
assert_close(sum(probability, 2), ones(6, 1));
assert(isequal(size(probabilityModel.predictProba(zeros(0, 3))), [0 2]));
probabilityReplay = n4m.RolePipeline(probabilitySteps);
probabilityReplay.importStates(probabilityModel.exportStates());
assert_close(probabilityReplay.predictProba(X), probability);
assert_close(probabilityReplay.decisionFunction(X), probabilityModel.decisionFunction(X));
assert(isequal(probabilityReplay.predictLabels(X), probabilityModel.predictLabels(X)));
probabilityReplay.close();
probabilityModel.close();

% Filters keep no N4ME state; state_index describes the native recipe.
filteredSteps = {step('filters.y_outlier', struct()), ...
    step('preprocessing.scatter.snv', struct()), step('models.regularized.ridge', struct())};
filtered = n4m.RolePipeline(filteredSteps);
filtered.fit(X, Y(:, 1));
filteredInfo = filtered.stepsInfo();
assert(isequal([filteredInfo.state_index], int64([-1 0 1])));
assert(numel(filtered.exportStates()) == 2);
roundtrip(filtered, filteredSteps, X);
filtered.close();

% A new fit keeps the former defaults that an imported state holds for unset parameters.
robust = 'models.regularized.robust_pls';
former = n4m.RolePipeline({step(robust, struct('huber_k', 1.345, 'max_irls_iter', int32(5), ...
    'preset', 'chemometrics_1_4_4'))});
unset = n4m.RolePipeline({step(robust, struct())});
Xf = [X; 1.5 * X.^2 - 1; X - 0.3 * X.^3];
yf = Xf * [1; -2; 0.5] + sin(5 * (1:18)');
former.fit(Xf, yf);
unset.fit(Xf, yf);
presentStates = unset.exportStates();
present = unset.predict(Xf);
assert(max(abs(present - former.predict(Xf))) > 1e-6);
unset.importStates(former.exportStates());
unset.fit(Xf, yf);
assert(isequal(unset.predict(Xf), former.predict(Xf)));
unset.importStates(presentStates);
unset.fit(Xf, yf);
assert(isequal(unset.predict(Xf), present));
former.close();
unset.close();

% ABI 2.27: the training keep mask of the fit, and retention recipes of
% sample filters only, whose sole result is that mask.
Xr = [X; X + 1; X - 1; 2 * X];
yr = [Y(:, 1); Y(:, 1) + 1; Y(:, 1) - 1; Y(:, 1)];
yr(5) = 80;
yr(17) = -90;
withModel = n4m.RolePipeline({step('filters.y_outlier', struct()), ridge});
expect_refusal(@() withModel.fitKeepMask(), 'not fitted');
withModel.fit(Xr, yr);
keep = withModel.fitKeepMask();
assert(islogical(keep) && isequal(size(keep), [24 1]) && ~keep(5) && ~keep(17) && sum(keep) >= 20);
retention = n4m.RolePipeline({step('filters.y_outlier', struct())});
retention.fit(Xr, yr);
assert(isequal(retention.fitKeepMask(), keep));
assert(isempty(retention.exportStates()));
expect_refusal(@() retention.predict(Xr), 'sample filters only');
expect_refusal(@() retention.transform(Xr), 'sample filters only');
expect_refusal(@() retention.importStates({}), 'refit');
imported = n4m.RolePipeline({step('filters.y_outlier', struct()), ridge});
imported.importStates(withModel.exportStates());
expect_refusal(@() imported.fitKeepMask(), 'recorded by fit');
imported.close();
retention.close();
withModel.close();

% Export permission is enforced by native per-state training-row metadata.
kernelSteps = {step('preprocessing.scatter.snv', struct()), ...
    step('models.pls.kernel', struct('n_components', 1, 'kernel', 'rbf'))};
kernel = n4m.RolePipeline(kernelSteps);
kernel.fit(X, Y(:, 1));
kernelInfo = kernel.stepsInfo();
assert(~kernelInfo(1).contains_training_rows && kernelInfo(2).contains_training_rows);
expect_refusal(@() kernel.exportStates(), 'training rows');
kernelStates = kernel.exportStates(true);
kernelReplay = n4m.RolePipeline(kernelSteps);
kernelReplay.importStates(kernelStates);
assert_close(kernelReplay.predict(X), kernel.predict(X));
expect_refusal(@() kernelReplay.exportStates(), 'training rows');
kernelReplay.close();
kernel.close();

expect_refusal(@() n4m.RolePipeline({}), 'step');
expect_refusal(@() n4m.RolePipeline({step('unknown.method', struct())}), 'method');
expect_refusal(@() n4m.RolePipeline({step('models.regularized.ridge', struct()), ...
    step('models.regularized.ridge', struct())}), 'last');
expect_refusal(@() n4m.RolePipeline({step('models.regularized.ridge', struct('extra', 1))}), 'parameter');
expect_refusal(@() n4m.RolePipeline({step('models.regularized.ridge', struct('center_x', 2))}), 'boolean');
expect_refusal(@() n4m.RolePipeline({step('models.pls.pls_regression', ...
    struct('n_components', 1.5))}), 'integer');
expect_refusal(@() n4m.RolePipeline({step('models.pls.kernel', struct('kernel', 'invented'))}), 'kernel');
expect_refusal(@() n4m.RolePipeline(steps, {'same', 'same'}), 'duplicate');
expect_refusal(@() n4m.RolePipeline(steps, {['name' char(0)]}), 'NUL');
expect_refusal(@() n4m.RolePipeline(steps, {}, struct('unknown_option', 1)), 'unknown');
expect_refusal(@() n4m.RolePipeline(steps, {}, struct('num_threads', 0)), 'positive');

spectral_coordinates();
selected_columns();

% The internal entry point never interprets a user-supplied pointer as a model.
expect_refusal(@() mex_result('is_fitted', double(1)), 'uint64');
expect_refusal(@() mex_result('is_fitted', intmax('uint64')), 'unknown');
expect_refusal(@() mex_result('predict', intmax('uint64'), X, {}), 'unknown');
raw = n4m.n4m_role_pipeline_mex('create', steps, featureNames, struct());
n4m.n4m_role_pipeline_mex('close', raw);
n4m.n4m_role_pipeline_mex('close', raw);
expect_refusal(@() mex_result('is_fitted', raw), 'closed');

replay.close();
model.close();
model.close();
expect_refusal(@() model.predict(X), 'closed');
destructed = n4m.RolePipeline(steps);
delete(destructed);
external_parameter_and_encoder();
recorded_draws();
test_fixture(fixturePath);
fprintf('MATLAB/Octave native RolePipeline lifecycle, operations and N4ME OK\n');
end

function external_parameter_and_encoder()
% EPO fits the projection from the measured d of each calibration row.
% The spectral encoding role scores like n4m.LVSE / n4m.GCU.
rng(31);
X = randn(30, 6); y = randn(30, 1); Xn = randn(5, 6);
d = 0.1 * y + 0.05 * mod((0:29)', 7); dn = 0.3 - 0.11 * (0:4)';
steps = {step('preprocessing.orthogonalization.epo', struct('scale', true)), ...
    step('models.regularized.ridge', struct())};
derived = n4m.RolePipeline(steps); derived.fit(X, y);
explicit = n4m.RolePipeline(steps); explicit.fit(X, y, struct('external_parameter', y));
assert(isequal(explicit.exportStates(), derived.exportStates()));
measured = n4m.RolePipeline(steps); measured.fit(X, y, struct('external_parameter', d));
withD = measured.transformWithInputs(Xn, struct('external_parameter', dn));
standalone = n4m.RolePipeline(steps(1));
standalone.fit(X, y, struct('external_parameter', d));
assert_close(standalone.transformWithInputs(Xn, struct('external_parameter', dn)), withD);
expect_refusal(@() standalone.predict(Xn), 'terminal regressor or classifier');
standalone.close();
assert(isequal(size(withD), size(Xn)) && isequal(withD, measured.transform(Xn)));
direction = (d - mean(d))' * (X - mean(X, 1));
direction = direction / norm(direction);
assert_close(withD, Xn - ((Xn - mean(X, 1)) * direction') * direction);
assert(isequal(measured.transformWithInputs(Xn, struct()), measured.transform(Xn)));
expect_refusal(@() measured.transformWithInputs(Xn, struct('external_parameter', dn(2:end))), ...
    'external_parameter');
expect_refusal(@() measured.transformWithInputs(Xn, struct('labels', int64(1:5)')), ...
    'not a transform input');
snv = n4m.RolePipeline({step('preprocessing.scatter.snv', struct()), ...
    step('models.regularized.ridge', struct())});
expect_refusal(@() snv.fit(X, y, struct('external_parameter', d)), 'not used by any step');
id = 'preprocessing.feature_selection.spectral_encoding';
lvse = n4m.RolePipeline({step(id, struct('kind', 'lvse', 'width', 4, 'rank', 2)), ...
    step('models.regularized.ridge', struct())});
lvse.fit(X, y);
encoder = n4m.LVSE(4, 2); encoder.fit(X);
assert(isequal(lvse.transform(Xn), encoder.transform(Xn)));
gcu = n4m.RolePipeline({step(id, struct('kind', 'gcu', 'rank', 1, 'max_iter', 100, 'tol', 1e-8)), ...
    step('models.regularized.ridge', struct())});
gcu.fit(X, y);
handle = n4m.GCU(1, 100, 1e-8); handle.fit(X);
assert(isequal(gcu.transform(Xn), handle.transform(Xn)));
delete(encoder); delete(handle);
end

function recorded_draws()
% ABI 2.29: recorded draws replace the seeded stream of a stochastic step.
% BVE draws exactly one record, the calibration permutation of 0..n-1.
X = reshape(sin(mod((0:159) * 37, 101) * 0.13) + 0.01 * (0:159), 8, 20)';
y = X(:, 1) + 0.5 * X(:, 4);
steps = {step('selection.bve', struct('n_components', 2, 'ratio', 0.75, 'vip_threshold', 1)), ...
    step('models.regularized.ridge', struct())};
replayed = n4m.RolePipeline(steps);
replayed.fit(X, y, struct('draws', {{0:19}}));
assert(isequal(size(replayed.predict(X)), [20 1]));
refused = n4m.RolePipeline(steps);
expect_refusal(@() refused.fit(X, y, struct('draws', {{0:18}})), 'draws');
end

function value = step(method, params)
value = struct('method_id', method, 'params', params);
end

function roundtrip(model, steps, X)
restored = n4m.RolePipeline(steps);
restored.importStates(model.exportStates());
assert_close(restored.predict(X), model.predict(X));
assert_close(restored.transform(X), model.transform(X));
restored.close();
end

function assert_close(actual, expected)
assert(isequal(size(actual), size(expected)));
assert(all(abs(double(actual(:)) - double(expected(:))) <= 1e-9));
end

function expect_refusal(call, fragment, identifier)
caught = false;
try
    call();
catch failure
    caught = true;
    if nargin >= 3
        assert(strcmp(failure.identifier, identifier));
    end
    assert(~isempty(strfind(lower(failure.message), lower(fragment)))); %#ok<STREMP>
end
assert(caught, 'Expected native/binding refusal did not occur');
end

function value = affine_result(model)
[value, ~] = model.inputAffineCoefficients();
end

function value = mex_result(command, varargin)
% Preserve one-output arity when an anonymous negative test discards output.
value = n4m.n4m_role_pipeline_mex(command, varargin{:});
end

function spectral_coordinates()
% Methods-owned fit results and column alignment of fitted and imported steps.
X = [2 4 1 5; 1 6 2 -2; 3 1 6 8];
y = [1; 2; 4];
ridge = step('models.regularized.ridge', struct('alpha', 0.125));
grid = [4000 4400 5450 6200];
resampled = {step('preprocessing.resampling.resampler', ...
    struct('target_wavelengths', [4050 5000 5900])), ridge};
model = n4m.RolePipeline(resampled);
expect_refusal(@() model.stepFitResult(0), 'not fitted');
model.fit(X, y, struct('axis', grid));
info = model.stepsInfo();
assert(~info(1).column_aligned && ~info(2).column_aligned);
assert(strcmp(info(1).axis_input, 'required') && strcmp(info(2).axis_input, 'none'));
fitted = model.stepFitResult(0);
assert(isequal(fitted.axis, [4050 5000 5900]) && isequal(fitted.fit_axis, grid));
assert(isequal(fitted.fit_axis_columns, int64([0; 1; 2; 3])));
assert(~isfield(fitted, 'axis_unit') && ~isfield(fitted, 'fit_axis_unit'));
replay = n4m.RolePipeline(resampled);
replay.importStates(model.exportStates());
assert(isequal(replay.stepFitResult(0), fitted));
% The terminal learner state is never exported to read a fit result.
expect_refusal(@() model.stepFitResult(1), 'terminal learner');
expect_refusal(@() replay.stepFitResult(1), 'terminal learner');
expect_refusal(@() model.stepFitResult(2), 'zero-based');
expect_refusal(@() model.stepFitResult(-1), 'zero-based');
expect_refusal(@() model.stepFitResult(0.5), 'integer');
replay.close();
model.close();

% The unit conversion names both units; the converted axis is 1e7 / nm in cm-1.
wavelengths = [1000 1250 2000 2500];
converted = {step('preprocessing.resampling.axis_unit_conversion', ...
    struct('source_unit', 'nm', 'target_unit', 'cm-1')), ridge};
model = n4m.RolePipeline(converted);
model.fit(X, y, struct('axis', wavelengths));
fitted = model.stepFitResult(0);
assert(isequal(fitted.axis_unit, {'cm-1'}) && isequal(fitted.fit_axis_unit, {'nm'}));
assert_close(sort(fitted.axis), sort(1e7 ./ wavelengths));
model.close();

% A splice correction keeps its input columns; a discretizer outputs bin codes.
spliced = {step('preprocessing.signal_conversion.splice_correction', struct('splices', 3)), ridge};
model = n4m.RolePipeline(spliced);
model.fit(X, y, struct('axis', [1 2 3 4]));
info = model.stepsInfo();
fitted = model.stepFitResult(0);
assert(info(1).column_aligned && strcmp(info(1).axis_input, 'required'));
assert(isequal(fitted.fit_axis, [1 2 3 4]) && ~isfield(fitted, 'axis'));
model.close();
binned = {step('preprocessing.resampling.kbins_discretizer', struct('n_bins', 2)), ridge};
model = n4m.RolePipeline(binned);
model.fit(X, y);
info = model.stepsInfo();
assert(~info(1).column_aligned && strcmp(info(1).axis_input, 'none'));
assert(~isfield(model.stepFitResult(0), 'axis'));
model.close();
filtered = n4m.RolePipeline({step('filters.y_outlier', struct()), ridge});
filtered.fit([X; X + 1; X - 1], [y; y + 1; y - 1]);
info = filtered.stepsInfo();
assert(info(1).column_aligned);
expect_refusal(@() filtered.stepFitResult(0), 'sample filter');
filtered.close();
end

function selected_columns()
X = [1 0 2; 0 1 -1; -1 0 1; 0 -1 1; 1 1 1; -1 -1 -2];
Y = [2; 3; -2; -3; 5; -5];
selector = step('selection.variable_select', ...
    struct('top_k', 2, 'n_components', 1, 'rank_method', 'coefficient'));
steps = {selector, step('models.regularized.ridge', struct('alpha', 0.1))};
model = n4m.RolePipeline(steps);
model.fit(X, Y);
result = model.stepFitResult(0);
assert(isa(result.selected_indices, 'int64') && isequal(size(result.selected_indices), [2 1]));
assert(isequal(model.transform(X), X(:, sort(result.selected_indices) + 1)));
replay = n4m.RolePipeline(steps);
replay.importStates(model.exportStates());
assert(isequal(result, replay.stepFitResult(0)));
replay.close();
model.close();
end

function test_fixture(fixturePath)
% Published Python-produced bytes and outputs are an independent native witness.
[~, ~, extension] = fileparts(fixturePath);
if strcmp(extension, '.m')
    run(fixturePath); % trusted generated test data, never a product import path
    assert(exist('role_pipeline_fixture', 'var') == 1);
    fixture = role_pipeline_fixture;
else
    assert(exist('jsondecode', 'builtin') || exist('jsondecode', 'file'), ...
        ['jsondecode unavailable: use export_role_pipeline_fixture.py and pass ' ...
         'its generated .m path to test_role_pipeline']);
    fixture = jsondecode(fileread(fixturePath));
end
runtime = n4m.version();
runtimeAbi = regexp(runtime, '\+abi\.([0-9]+\.[0-9]+\.[0-9]+)$', 'tokens', 'once');
assert(~isempty(runtimeAbi) && strcmp(runtimeAbi{1}, fixture.abi), ...
    'RolePipeline fixture ABI must exactly match the loaded libn4m');
X = fixture_matrix(fixture.x_train);
Y = fixture_matrix(fixture.y_train);
Xt = fixture_matrix(fixture.x_test);
features = fixture.feature_names;
regressionSteps = fixture_steps(fixture.regression.steps);
stored = n4m.RolePipeline(regressionSteps, features, struct('num_threads', 1));
stored.importStates(fixture_states(fixture.regression.states));
assert_close(stored.predict(Xt, features), fixture_matrix(fixture.regression.predict));
assert_close(stored.transform(Xt, features), fixture_matrix(fixture.regression.transform));
assert(isequal(stored.exportStates(), fixture_states(fixture.regression.states)));
trained = n4m.RolePipeline(regressionSteps, features, struct('num_threads', 1));
trained.fit(X, Y);
assert_close(trained.predict(Xt, features), fixture_matrix(fixture.regression.predict));
assert_close(trained.transform(Xt, features), fixture_matrix(fixture.regression.transform));
trained.close();

classificationSteps = fixture_steps(fixture.classification.steps);
classNames = fixture.classification.class_names;
classStates = fixture_states(fixture.classification.states);
labels = fixture_label_ids(fixture.labels_train, classNames);
expectedLabels = fixture_label_ids(fixture.classification.predict, classNames);
classifier = n4m.RolePipeline(classificationSteps, features, struct('num_threads', 1));
classifier.importStates(classStates);
assert(isequal(classifier.predict(Xt, features), expectedLabels));
assert_close(classifier.decisionFunction(Xt), ...
    fixture_matrix(fixture.classification.decision_function));
assert(isequal(classifier.classes(), int64(0:numel(classNames) - 1)));
assert(isequal(classifier.exportStates(), classStates));
trained = n4m.RolePipeline(classificationSteps, features, struct('num_threads', 1));
trained.fit(X, [], struct('labels', labels));
assert(isequal(trained.predict(Xt), expectedLabels));
assert_close(trained.decisionFunction(Xt), ...
    fixture_matrix(fixture.classification.decision_function));
trained.close();
classifier.close();

cases = fixture_cells(fixture.cases);
for k = 1:numel(cases)
    witness = cases{k};
    if strcmp(witness.stage, 'create')
        expect_refusal(@() n4m.RolePipeline(fixture_steps(witness.steps)), witness.message);
    elseif strcmp(witness.stage, 'import')
        candidate = n4m.RolePipeline(fixture_steps(witness.steps), features);
        if isfield(witness, 'state_bytes')
            payloads = witness.state_bytes;
        else
            payloads = fixture_cells(witness.states);
            for j = 1:numel(payloads)
                payloads{j} = fixture_base64(payloads{j});
            end
        end
        expect_refusal(@() candidate.importStates(payloads), witness.message);
        assert(~candidate.isFitted());
        candidate.close();
    elseif strcmp(witness.stage, 'predict')
        if isfield(witness, 'drop_last_column') && witness.drop_last_column
            expect_refusal(@() stored.predict(Xt(:, 1:end - 1)), witness.message);
        else
            expect_refusal(@() stored.predict(Xt, witness.feature_names), witness.message);
        end
    elseif strcmp(witness.stage, 'export')
        candidate = n4m.RolePipeline(fixture_steps(witness.steps), features);
        candidate.fit(X, fixture_matrix(fixture.(witness.y)));
        expect_refusal(@() candidate.exportStates(), witness.message);
        allowed = candidate.exportStates(true);
        assert(~isempty(allowed));
        candidate.close();
    elseif strcmp(witness.stage, 'fit')
        candidate = n4m.RolePipeline(fixture_steps(witness.steps), features);
        candidate.fit(X, fixture_matrix(fixture.(witness.y)));
        assert_close(candidate.predict(Xt), fixture_matrix(witness.predict));
        candidate.close();
    else
        error('Unhandled native RolePipeline witness stage: %s', witness.stage);
    end
end
nameCases = fixture_cells(fixture.name_cases);
for k = 1:numel(nameCases)
    witness = nameCases{k};
    if strcmp(witness.stage, 'predict')
        expect_refusal(@() stored.predict(Xt, witness.feature_names), 'NUL');
    elseif strcmp(witness.stage, 'fit') || strcmp(witness.stage, 'import')
        expect_refusal(@() n4m.RolePipeline(regressionSteps, witness.feature_names), 'NUL');
    else
        error('Unhandled native feature-name witness stage');
    end
end
stored.close();
fprintf('Published RolePipeline ABI %s stored-state parity and native negatives OK\n', fixture.abi);
end

function values = fixture_cells(value)
if iscell(value)
    values = reshape(value, 1, []);
elseif isstruct(value)
    values = arrayfun(@(v) v, value, 'UniformOutput', false);
    values = reshape(values, 1, []);
elseif isempty(value)
    values = {};
else
    error('Expected fixture cell or struct array');
end
end

function result = fixture_matrix(value)
if isnumeric(value)
    result = double(value);
elseif isempty(value)
    result = [];
elseif all(cellfun(@(v) isnumeric(v) && isscalar(v), value))
    result = reshape(cellfun(@double, value), [], 1);
else
    rows = cell(1, numel(value));
    for k = 1:numel(value)
        rows{k} = reshape(fixture_matrix(value{k}), 1, []);
    end
    result = vertcat(rows{:});
end
end

function result = fixture_steps(value)
values = fixture_cells(value);
result = cell(1, numel(values));
for k = 1:numel(values)
    nativeId = values{k}.class;
    assert(strncmp(nativeId, 'n4m:', 4));
    result{k} = step(nativeId(5:end), values{k}.params);
end
end

function result = fixture_states(value)
values = fixture_cells(value);
result = cell(1, numel(values));
for k = 1:numel(values)
    if isfield(values{k}, 'n4me_bytes')
        result{k} = values{k}.n4me_bytes;
    else
        result{k} = fixture_base64(values{k}.n4me_base64);
    end
end
end

function result = fixture_label_ids(labels, classNames)
result = zeros(numel(labels), 1, 'int64');
for k = 1:numel(labels)
    index = find(strcmp(labels{k}, classNames));
    assert(numel(index) == 1);
    result(k) = int64(index - 1);
end
end

function bytes = fixture_base64(encoded)
% Test-data transport only. Scientific outputs and N4ME bytes stay unchanged.
alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
assert(ischar(encoded) && mod(numel(encoded), 4) == 0);
bytes = zeros(1, numel(encoded) / 4 * 3, 'uint8');
written = 0;
for k = 1:4:numel(encoded)
    digits = zeros(1, 4, 'uint32');
    padding = 0;
    for j = 1:4
        if encoded(k + j - 1) == '='
            assert(j >= 3 && k + 3 == numel(encoded));
            padding = padding + 1;
        else
            assert(padding == 0);
            index = find(alphabet == encoded(k + j - 1));
            assert(numel(index) == 1);
            digits(j) = uint32(index - 1);
        end
    end
    bits = bitor(bitor(bitshift(digits(1), 18), bitshift(digits(2), 12)), ...
        bitor(bitshift(digits(3), 6), digits(4)));
    decoded = uint8([bitand(bitshift(bits, -16), 255), ...
        bitand(bitshift(bits, -8), 255), bitand(bits, 255)]);
    bytes(written + (1:3 - padding)) = decoded(1:3 - padding);
    written = written + 3 - padding;
end
bytes = bytes(1:written);
end
