function diagnostic_statistics(fixture_path)
fixture = jsondecode(fileread(fixture_path));
for k = 1:numel(fixture.partitions)
    partition = fixture.partitions(k);
    assert(n4m.adjusted_rand_index(partition.a, partition.b) == partition.adjusted_rand);
end
large = intmax('int64');
a = [large, large, large - int64(1), large - int64(1)];
assert(n4m.adjusted_rand_index(a, int64([1, 1, -1, -1])) == 1);
assert(isnan(n4m.adjusted_rand_index([], [])));
assert(isnan(n4m.adjusted_rand_index([1, 1], [-1, -1])));
expect_refusal(@() n4m.adjusted_rand_index([1, 2.5], [1, 2]));
expect_refusal(@() n4m.adjusted_rand_index([1, NaN], [1, 2]));
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.adjusted_rand_index\n');

verify_adjustment(@n4m.bh_adjust, fixture.p_values, fixture.bh_adjusted);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.bh_adjust\n');
verify_adjustment(@n4m.holm_adjust, fixture.p_values, fixture.holm_adjusted);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.holm_adjust\n');
end

function verify_adjustment(adjust, p_values, expected)
actual = adjust(p_values);
assert(isequal(size(actual), size(p_values)));
assert(max(abs(actual(:) - expected(:))) <= 1e-14);
assert(isequal(adjust([realmin, 1]), [2 * realmin, 1]));
expect_refusal(@() adjust([0, realmin / 2]));
expect_refusal(@() adjust([0, 1.1]));
end

function expect_refusal(run)
try
    ignored = run(); %#ok<NASGU>
catch problem
    assert(strcmp(problem.identifier, 'n4m:diagnostic_statistics'));
    return
end
error('Expected native diagnostic to reject invalid input');
end
