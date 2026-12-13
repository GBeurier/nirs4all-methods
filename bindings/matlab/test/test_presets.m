function test_presets()
% A catalog preset resolves in the native core: reflectance_from_references
% preset 'plantcv' equals the explicit clip='unit_interval'.
X = [-0.5 1 2 3 9; 0.5 1.25 2 2.75 3.5; 1.2 2.9 3.4 4.5 1];
y = [1; 2; 3];
refs = {'white_reference', [1 2 3 4 5], 'dark_reference', [0 0.5 1 1.5 2]};
clipped = reflectance(X, y, struct(refs{:}, 'clip', 'unit_interval'));
assert(min(clipped(:)) == 0 && max(clipped(:)) == 1);
assert(isequal(reflectance(X, y, struct(refs{:}, 'preset', 'plantcv')), clipped));
end

function out = reflectance(X, y, params)
steps = {struct('method_id', 'preprocessing.signal_conversion.reflectance_from_references', ...
    'params', params), struct('method_id', 'models.regularized.ridge', 'params', struct('alpha', 1))};
model = n4m.RolePipeline(steps);
model.fit(X, y);
out = model.transform(X);
model.close();
end
