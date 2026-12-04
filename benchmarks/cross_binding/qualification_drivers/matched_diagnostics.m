function matched_diagnostics(path)
% Matched diagnostic host route through the public n4m Octave API.
% Reads the host case file written by run_matched_diagnostic_hosts.py, calls
% the n4m package functions and prints each result as binary64 bit patterns.
% Labels are passed as int64 values decoded from their two's-complement bits.
% The function contains no numerical code.
spec = jsondecode(fileread(path));
cases = spec.cases;
if ~iscell(cases)
    cases = num2cell(cases);
end
for k = 1:numel(cases)
    c = cases{k};
    try
        result = run_case(c);
        bits = cellstr(num2hex(double(reshape(result.', [], 1))));
        printf('N4M_MATCHED\t%s\t%d\t%d\t%s\n', c.id, rows(result), columns(result), ...
            strjoin(bits.', ','));
    catch err
        printf('N4M_REFUSED\t%s\t%s\n', c.id, regexprep(err.message, '[\t\n]', ' '));
    end
end
mex_path = which('n4m.n4m_diagnostic_statistics_mex');
printf('N4M_MATCHED_RUNTIME\toctave\t%s\t%s\n', mex_path, version());
end

function values = doubles(list)
values = hex2num(char(list(:)));
end

function values = labels(list)
values = reshape(hex2num(char(list(:)), 'int64'), 1, []);
end

function x = matrix_input(spec)
x = reshape(doubles(spec.data), spec.cols, spec.rows).';
end

function result = run_case(c)
switch c.method
    case 'diagnostics.adjusted_rand_index'
        result = n4m.adjusted_rand_index(labels(c.labels_a), labels(c.labels_b));
    case 'diagnostics.bh_adjust'
        x = matrix_input(c.x);
        result = reshape(n4m.bh_adjust(x(:, 1)), [], 1);
    case 'diagnostics.holm_adjust'
        x = matrix_input(c.x);
        result = reshape(n4m.holm_adjust(x(:, 1)), [], 1);
    case 'diagnostics.cluster_jaccard_matrix'
        r = n4m.cluster_jaccard_matrix(labels(c.labels_a), labels(c.labels_b), ...
            c.clusters_a, c.clusters_b);
        scores = double(r.jaccard);
        scores(isnan(scores)) = -1;
        result = [reshape(scores.', 1, []), reshape(double(r.intersections).', 1, []), ...
            reshape(double(r.sizes_a), 1, []), reshape(double(r.sizes_b), 1, [])];
    case 'diagnostics.group_means'
        r = n4m.group_means(matrix_input(c.x), labels(c.codes), c.n_groups);
        result = [double(r.means), reshape(double(r.counts), [], 1)];
    case 'diagnostics.linear_sum_assignment'
        r = n4m.linear_sum_assignment(matrix_input(c.x), logical(c.maximize));
        % The Octave API returns one-based indices; the shared layout is zero-based.
        result = [double(r.rows(:)) - 1, double(r.columns(:)) - 1];
    case 'diagnostics.regression_scores'
        x = matrix_input(c.x);
        r = n4m.regression_scores(x(:, 1), doubles(c.target));
        result = [r.rmse, r.mae, r.r2_significand, r.r2_exponent];
    case 'diagnostics.factor_association_exact'
        r = n4m.factor_association_exact(labels(c.groups), doubles(c.target), ...
            logical(c.categorical), c.max_arrangements);
        result = [r.arrangements, r.p_value, r.minimum_p_value, r.maximum_statistic];
    case 'diagnostics.correlation_test'
        x = matrix_input(c.x);
        r = n4m.correlation_test(x(:, 1), doubles(c.target), c.correlation, c.permutations, ...
            hex2num(c.seed_hex, 'uint64'));
        result = [r.coefficient, r.distinct_x, r.distinct_y, r.log10_permutation_bound, ...
            r.p_value, r.exceedances, r.permutations_executed];
    case 'model_selection.normalize_loss'
        result = reshape(n4m.normalize_loss(doubles(c.values), doubles(c.baselines)), [], 1);
    otherwise
        error('matched:profile', 'No matched host profile for %s', c.method);
end
end
