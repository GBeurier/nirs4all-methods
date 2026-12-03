function modelshap_route()
fprintf('N4M_DEDICATED_RUNTIME octave\n');
x = [2, 3, 4; -1, 2, -3];
background = [0, 0, 0; 1, 1, 1];
bias = 7;
predict = @(z) [z(:,1).*z(:,3) + 2*z(:,2) + bias, 3*z(:,3) - 2*z(:,1)];
options = struct('feature_group', [0, 0, 1], 'n_outputs', 2, ...
    'n_permutations', 4, 'max_batch_rows', 3, 'seed', 19);
for names = {'exact', 'permutation', 'kernel'}
    name = names{1};
    options.method = [name '_shap'];
    batches = 0;
    result = n4m.model_agnostic_shap(x, background, @counted_predict, options);
    attribution = permute(result.attributions, [3, 2, 1]);
    assert(batches > 1);
    assert(max(abs(attribution(:).' - [8.25, -3, 4.25, 10.5, 4.75, 3, 0.75, -10.5])) < 1e-12);
    assert(isequal(result.expected, [8.5, 0.5; 8.5, 0.5]));
    assert(isequal(result.predictions, [21, 8; 14, -7]));
    assert(isempty(result.std_error) ~= strcmp(name, 'permutation'));
    errors = permute(result.std_error, [3, 2, 1]);
    values = [attribution(:); reshape(result.expected.', [], 1); ...
        reshape(result.predictions.', [], 1); errors(:)];
    fprintf('MODELSHAP %s', name);
    hex = num2hex(values);
    for i = 1:size(hex, 1)
        fprintf(' %s', hex(i, :));
    end
    fprintf('\n');
end

shap = @(f) n4m.model_agnostic_shap(x, background, f, options);
refuses(@() shap(@(z) error('witness:abort', 'callback aborted')), 'callback aborted', 'witness:abort');
refuses(@() shap(@(z) NaN(size(z, 1), 2)), 'nonfinite', 'n4m:shap');
refuses(@() shap(@(z) [1, 2]), 'prediction shape', 'n4m:shap');
wide = zeros(1, 17);
refuses(@() n4m.model_agnostic_shap(wide, wide, @unexpected, struct('method', 'exact_shap')), ...
    'limited to n_groups <= 16', 'n4m:shap');
options.baseline = 'interpolate';
result = n4m.model_agnostic_shap(x, [], predict, options);
assert(all(isfinite(result.attributions(:))));
options.feature_group = [0, 1, 0];
refuses(@() n4m.model_agnostic_shap(x, [], @unexpected, options), 'contiguous', 'n4m:shap');

    function predictions = counted_predict(batch)
        assert(size(batch, 1) <= options.max_batch_rows);
        batches = batches + 1;
        predictions = predict(batch);
    end
end

function refuses(call, fragment, id)
try
    call();
catch failure
    assert(strcmp(failure.identifier, id));
    assert(~isempty(strfind(failure.message, fragment)));
    return;
end
error('witness:expected_failure', 'Expected SHAP to refuse the operation');
end

function y = unexpected(~)
error('witness:unexpected', 'Unexpected prediction callback');
end
