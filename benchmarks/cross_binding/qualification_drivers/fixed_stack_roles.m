function fixed_stack_roles(path)
fixture = jsondecode(fileread(path));
x = fixture.x_train;
y = fixture.y_train;
query = fixture.x_test;
aux = struct('fold_ids', fixture.fold_ids);
oof = zeros(size(x, 1), numel(fixture.base_models));
bases = zeros(size(query, 1), numel(fixture.base_models));
for column = 1:numel(fixture.base_models)
    spec = fixture.base_models(column);
    [d, prediction] = n4m.fit_diagnostics(spec.method_id, x, y, spec.params, aux, query);
    assert(isequal(double(d.fold_ids(:)), double(aux.fold_ids(:))));
    oof(:, column) = d.oof_predictions;
    bases(:, column) = prediction;
end
spec = fixture.meta_model;
[~, pred] = n4m.fit_diagnostics(spec.method_id, oof, y, spec.params, struct(), bases);
compare(oof, fixture.oof_predictions, 'oof_predictions');
compare(bases, fixture.base_predictions, 'base_predictions');
compare(pred, fixture.predictions, 'predictions');
end

function compare(actual, expected, label)
assert(isequal(size(actual), size(expected)));
delta = abs(actual - expected);
assert(all(isfinite(actual(:))) && all(delta(:) <= 2e-8 * (1 + abs(expected(:)))));
fprintf('octave %s %.17e\n', label, max(delta(:)));
end
