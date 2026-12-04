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
    case 'diagnostics.energy_distance'
        r = n4m.energy_distance(matrix_input(c.x), labels(c.codes), c.n_groups, c.permutations, ...
            hex2num(c.seed_hex, 'uint64'));
        result = [reshape(r.energy.', 1, []), reshape(r.mean_distances.', 1, []), r.statistic, ...
            r.log10_permutation_bound, r.p_value, r.exceedances, r.permutations_executed];
    case 'diagnostics.permdisp'
        r = n4m.permdisp(matrix_input(c.x), labels(c.codes), c.permutations, hex2num(c.seed_hex, 'uint64'));
        % Distances are reported as value times 2^distance_exponent.
        scale = 2 ^ double(r.distance_exponent);
        result = [reshape(r.distances, 1, []) * scale, reshape(r.group_mean_distances, 1, []) * scale, ...
            r.f, double(r.df_between), double(r.df_within), numel(r.group_mean_distances), ...
            r.log10_permutation_bound, r.p_value, double(r.exceedances), double(r.permutations_executed)];
    case 'diagnostics.permanova'
        x = matrix_input(c.x);
        seed = hex2num(c.seed_hex, 'uint64');
        strata = labels(c.strata);
        switch c.scheme
            case 'unrestricted'
                r = n4m.permanova(x, labels(c.codes), [], [], c.permutations, seed);
                dims = [r.n_term_levels, r.n_strata];
            case 'stratified'
                r = n4m.permanova(x, labels(c.codes), strata, [], c.permutations, seed);
                dims = [r.n_term_levels, r.n_strata];
            otherwise
                r = n4m.permanova(x, labels(c.codes), [], strata(:), c.permutations, seed);
                dims = r.reduced_rank;
        end
        % Sums of squares are reported as value times 2^ss_exponent.
        scale = 2 ^ r.ss_exponent;
        result = [[r.ss_total, r.ss_covariates, r.ss_term, r.ss_residual] * scale, r.pseudo_f, ...
            r.df_term, r.df_residual, dims, r.log10_permutation_bound, r.p_value, r.exceedances, ...
            r.permutations_executed];
    case 'diagnostics.pca_monitor'
        r = n4m.pca_monitor(matrix_input(c.x), matrix_input(c.monitored), c.max_components, ...
            c.n_folds, doubles(c.alpha));
        s = r.summary;
        result = [reshape(r.eigenvalues, 1, []), reshape(r.reference_t2, 1, []), ...
            reshape(r.reference_q, 1, []), reshape(r.monitored_t2, 1, []), reshape(r.monitored_q, 1, []), ...
            s.t2_limit, s.q_limit, s.reference_variance, s.monitored_variance, s.centroid_distance, ...
            reshape(double(r.above_counts), 1, []), reshape(double(r.undetermined_counts), 1, []), ...
            double(r.effective_components)];
    case 'diagnostics.variance_components'
        % Default 0.95 confidence without bootstrap. Per feature: between, within, ICC and
        % the exact within-SD lower and upper bounds.
        r = n4m.variance_components(matrix_input(c.x), labels(c.groups));
        result = [r.estimates(:, 1:3), r.bounds(:, 1:2)];
    case 'diagnostics.explain.linear_shap'
        groups = labels(c.feature_group);
        if isempty(groups)
            r = n4m.linear_shap(matrix_input(c.x), matrix_input(c.coefficients), doubles(c.reference), ...
                doubles(c.intercept));
        else
            r = n4m.linear_shap(matrix_input(c.x), matrix_input(c.coefficients), doubles(c.reference), ...
                doubles(c.intercept), groups, c.n_groups);
        end
        % Attributions are rows x groups x outputs; flatten as [row][group][output].
        result = [reshape(permute(r.attributions, [3, 2, 1]), 1, []), reshape(r.expected.', 1, []), ...
            reshape(r.predictions.', 1, [])];
    case 'model_selection.ranking'
        % Average rank over complete blocks: mean rank per candidate, Friedman statistic and p-value.
        x = matrix_input(c.x);
        r = n4m.rank_scores(x, ones(size(x)));
        result = [reshape(r.candidates(:, 3), 1, []), r.summary(5), r.summary(9)];
    case 'model_selection.relative_gain'
        x = matrix_input(c.x);  % columns: baseline loss, candidate loss, sampling variance
        r = n4m.paired_relative_gain(x(:, 1), x(:, 2), ones(rows(x), 1), x(:, 3));
        result = [r.n, r.mean_gain, r.sample_sd, r.pooled_gain, r.standard_error, r.tau_squared, ...
            r.q, r.i_squared];
    case 'filters.composite'
        leverage = struct('kind', 'leverage', 'absolute_threshold', hex2num(c.absolute_threshold));
        quality = struct('kind', 'quality', 'max_nan_ratio', hex2num(c.max_nan_ratio), ...
            'max_zero_ratio', hex2num(c.max_zero_ratio), 'min_variance', hex2num(c.min_variance), ...
            'max_value', hex2num(c.max_value), 'min_value', hex2num(c.min_value));
        r = n4m.composite_filter(matrix_input(c.x), matrix_input(c.x_eval), {leverage, quality}, c.mode);
        assert(r.n_samples == numel(r.keep) && r.n_kept == sum(r.keep));
        result = double(r.keep(:));
    case 'preprocessing.feature_selection.spectral_encoding'
        if c.kind == 0
            assert(c.max_iter == 60 && hex2num(c.tol) == 0.001);  % n4m.LVSE fixes both
            encoder = n4m.LVSE(c.width, c.rank);
        else
            assert(c.width == 64);  % n4m.GCU fixes the width
            encoder = n4m.GCU(c.rank, c.max_iter, hex2num(c.tol));
        end
        encoder.fit(matrix_input(c.x));
        result = encoder.transform(matrix_input(c.x_eval));
    case 'model_selection.normalize_loss'
        result = reshape(n4m.normalize_loss(doubles(c.values), doubles(c.baselines)), [], 1);
    otherwise
        error('matched:profile', 'No matched host profile for %s', c.method);
end
end
