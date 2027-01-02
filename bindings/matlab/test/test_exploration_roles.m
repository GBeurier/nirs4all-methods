function test_exploration_roles()
[i, j] = ndgrid(0:23, 0:3);
X = mod((i + 1) .* (j + 3).^2 + i.^2 + 3 * j, 37);
query = [1 4 9 16; 7 2 11 1];
steps = {struct('method_id', 'preprocessing.feature_selection.umap')};
fit = n4m.RolePipeline(steps);
replay = n4m.RolePipeline(steps);
fit.fit(X, []);
replay.importStates(fit.exportStates(true));
expected = [2.7112391355810948 -3.6971358554013514; 2.509964951710539 -3.6994081114833];
assert(isequal(fit.transform(query), expected));
assert(isequal(replay.transform(query), expected));
fit.close();
replay.close();

params = struct('descriptors', 'minimum,maximum');
steps = {struct('method_id', 'preprocessing.feature_selection.spectral_descriptors', ...
                'params', params)};
fit = n4m.RolePipeline(steps);
replay = n4m.RolePipeline(steps);
fit.fit(X, []);
replay.importStates(fit.exportStates());
assert(isequal(fit.transform(query), [1 16; 1 11]));
assert(isequal(replay.transform(query), fit.transform(query)));
fit.close();
replay.close();

paired = n4m.procedure('diagnostics.paired_distances', X, struct(), [], X + 1);
assert(isequal(paired.distances, 2 * ones(24, 1)));
aux = struct('groups', [0; 0; 1]);
spread = n4m.procedure('diagnostics.repetition_spread', [1; 3; 5], struct(), [], [], aux);
assert(isequaln(spread.distances, [1; 1; NaN]));
assert(spread.singleton_count == 1);
end
