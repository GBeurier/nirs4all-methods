function composite_filter(fixture_path)
fixture = jsondecode(fileread(fixture_path));
leverage = struct('kind', 'leverage', 'absolute_threshold', fixture.absolute_threshold);
quality = struct('kind', 'quality', 'max_zero_ratio', fixture.max_zero_ratio);
specs = {
    'any', {leverage, quality}, fixture.any_keep;
    'all', {leverage, quality}, fixture.all_keep;
    'any', {leverage}, fixture.leverage_keep;
    'any', {quality}, fixture.quality_keep;
    'all', {}, true(size(fixture.probe, 1), 1)
};
max_error = 0;
for i = 1:size(specs, 1)
    result = n4m.composite_filter(fixture.train, fixture.probe, specs{i,2}, specs{i,1});
    expected = specs{i,3};
    count = numel(expected);
    kept = sum(expected);
    assert(isequal(result.keep(:), expected(:)));
    assert(isequal([result.n_samples, result.n_kept, result.n_excluded], [count, kept, count - kept]));
    max_error = max(max_error, abs(result.exclusion_rate - (count - kept) / count));
end
assert(max_error <= 1e-14);
fprintf('N4M_DIAGNOSTIC_DELTA filters.composite %.17g\n', max_error);
end
