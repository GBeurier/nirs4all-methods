function result = variance_components(x, groups, clusters, valid_mask, confidence, bootstrap_draws, seed)
% VARIANCE_COMPONENTS One-way REML estimates and confidence intervals.
% Each estimates row gives between variance, within variance, ICC, log
% likelihood, groups, observations, candidates and bisection iterations.
% Each bounds row gives lower/upper endpoints for exact within-group SD,
% balanced ANOVA ICC, bootstrap within-group SD and bootstrap REML ICC.
% A logical mask matching X may exclude cells. A group's rows must belong
% to a single resampling cluster. Zero draws skip the bootstrap.
if nargin < 3, clusters = []; end
if nargin < 4, valid_mask = []; end
if nargin < 5, confidence = 0.95; end
if nargin < 6, bootstrap_draws = 0; end
if nargin < 7, seed = uint64(0); end
if ~isnumeric(x) || ~ismatrix(x) || ~isreal(x) || issparse(x) || ...
        ~isnumeric(confidence) || ~isreal(confidence) || ~isscalar(confidence) || ...
        ~isnumeric(bootstrap_draws) || ~isreal(bootstrap_draws) || ~isscalar(bootstrap_draws) || ...
        ~(bootstrap_draws >= 0 && bootstrap_draws <= intmax('int32') && fix(bootstrap_draws) == bootstrap_draws)
    error('n4m:diagnostic_statistics', 'Expected a real observation matrix, confidence level and integral draw count');
end
if ~isnumeric(seed) || ~isreal(seed) || ~isscalar(seed) || issparse(seed) || seed < 0 || ...
        (isfloat(seed) && ~(seed <= flintmax(class(seed)) - 1 && fix(seed) == seed))
    error('n4m:diagnostic_statistics', 'Expected a uint64 seed or an exact nonnegative number');
end
if ~isempty(valid_mask) && (~islogical(valid_mask) || issparse(valid_mask) || ...
        ~isequal(size(valid_mask), size(x)))
    error('n4m:diagnostic_statistics', 'Expected a logical validity mask with the same shape as X');
end
if ~isempty(clusters), clusters = n4m.internal.diagnostic_labels(clusters); end
result = n4m.n4m_diagnostic_statistics_mex('varcomp', double(x), ...
    n4m.internal.diagnostic_labels(groups), clusters, uint8(reshape(valid_mask.', [], 1)), ...
    double(confidence), int32(bootstrap_draws), uint64(seed));
result.estimates = result.estimates.';
result.bounds = result.bounds.';
end
