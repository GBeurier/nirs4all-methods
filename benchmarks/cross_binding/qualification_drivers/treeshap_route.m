function treeshap_route()
disp('N4M_DEDICATED_RUNTIME octave');
x = [-1 1; 0 2; 1 3; NaN NaN];
ensemble = struct('tree_offsets', [0 3 6], 'feature', [0 -1 -1 1 -1 -1], ...
    'left', [1 -1 -1 1 -1 -1], 'right', [2 -1 -1 2 -1 -1], ...
    'default_left', [true false(1, 5)], 'threshold', [0 0 0 2 0 0], ...
    'cover', [8 2 6 8 4 4], 'base_offset', [.25 -.5], 'tree_scale', .5, ...
    'value', [0 0; 1 -2; 3 4; 0 0; -1 2; 7 6]);
ids = {'features_le', 'grouped_lt'};
for decision = 0:1
    ensemble.decision_type = decision;
    groups = [];
    if decision == 1, groups = [0 0]; end
    result = n4m.tree_shap(x, ensemble, groups);
    delta = reshape(sum(result.attributions, 2), 4, 2) + result.expected - result.predictions;
    assert(max(abs(delta(:))) < 1e-14);
    emit(ids{decision + 1}, [reshape(permute(result.attributions, [3 2 1]), [], 1); ...
        reshape(result.expected.', [], 1); reshape(result.predictions.', [], 1)]);
end
ensemble.tree_offsets = [0 3 7];
refused = false;
try
    n4m.tree_shap(x, ensemble);
catch err
    refused = strcmp(err.identifier, 'n4m:diagnostic_statistics');
end
assert(refused);
end

function emit(id, values)
fprintf('TREESHAP %s', id);
hex = cellstr(num2hex(double(values(:))));
fprintf(' %s', hex{:});
fprintf('\n');
end
