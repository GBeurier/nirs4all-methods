function diagnostic_statistics(fixture_path)
fixture = jsondecode(fileread(fixture_path));
ari_error = 0;
for k = 1:numel(fixture.partitions)
    partition = fixture.partitions(k);
    actual = n4m.adjusted_rand_index(partition.a, partition.b);
    assert(actual == partition.adjusted_rand);
    ari_error = max(ari_error, abs(actual - partition.adjusted_rand));
end
large = intmax('int64');
a = [large, large, large - int64(1), large - int64(1)];
assert(n4m.adjusted_rand_index(a, int64([1, 1, -1, -1])) == 1);
assert(isnan(n4m.adjusted_rand_index([], [])));
assert(isnan(n4m.adjusted_rand_index([1, 1], [-1, -1])));
expect_refusal(@() n4m.adjusted_rand_index([1, 2.5], [1, 2]));
expect_refusal(@() n4m.adjusted_rand_index([1, NaN], [1, 2]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index %.17g\n', ari_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.adjusted_rand_index\n');

max_error = verify_adjustment(@n4m.bh_adjust, fixture.p_values, fixture.bh_adjusted);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.bh_adjust %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.bh_adjust\n');
max_error = verify_adjustment(@n4m.holm_adjust, fixture.p_values, fixture.holm_adjusted);
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.holm_adjust %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.holm_adjust\n');

overlap = fixture.cluster_overlap;
actual = n4m.cluster_jaccard_matrix(overlap.labels_a, overlap.labels_b, ...
    numel(overlap.sizes_a), numel(overlap.sizes_b));
defined = overlap.defined;
assert(isequal(isnan(actual.jaccard), ~defined));
assert(isequal(double(actual.intersections), overlap.intersections));
assert(isequal(double(actual.sizes_a(:)), overlap.sizes_a(:)));
assert(isequal(double(actual.sizes_b(:)), overlap.sizes_b(:)));
max_error = max(abs(actual.jaccard(defined) - overlap.jaccard(defined)));
assert(max_error < 1e-14);
expect_refusal(@() n4m.cluster_jaccard_matrix(3, 0, 3, 4));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.cluster_jaccard_matrix %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.cluster_jaccard_matrix\n');

assignment = fixture.assignment;
columns = {assignment.min_columns, assignment.max_columns};
max_error = 0;
for maximize = [false true]
    actual = n4m.linear_sum_assignment(assignment.cost, maximize);
    expected_columns = columns{1 + maximize};
    assert(numel(actual.rows) == numel(assignment.rows));
    assert(numel(actual.columns) == numel(expected_columns));
    max_error = max([max_error; abs(double(actual.rows(:)) - 1 - assignment.rows(:)); ...
        abs(double(actual.columns(:)) - 1 - expected_columns(:))]);
end
assert(max_error == 0);
expect_refusal(@() n4m.linear_sum_assignment([Inf Inf; 0 1]));
fprintf('N4M_DIAGNOSTIC_DELTA diagnostics.linear_sum_assignment %.17g\n', max_error);
fprintf('N4M_DIAGNOSTIC_PASS diagnostics.linear_sum_assignment\n');
end

function max_error = verify_adjustment(adjust, p_values, expected)
actual = adjust(p_values);
assert(isequal(size(actual), size(p_values)));
max_error = max(abs(actual(:) - expected(:)));
assert(max_error <= 1e-14);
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
