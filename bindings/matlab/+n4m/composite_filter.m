function result = composite_filter(train, probe, filters, mode)
% Fit leverage members on calibration rows and apply a native composite.
% filters is a cell vector of structs whose kind is 'leverage' or 'quality'.
% mode is 'any' or 'all', referring to how many members must exclude a row.
if nargin < 4
    mode = 'any';
end
if ~isnumeric(train) || ~isnumeric(probe) || ~iscell(filters) ...
        || ~ischar(mode) || ~(strcmp(mode, 'any') || strcmp(mode, 'all'))
    error('n4m:composite_filter', 'Expected real matrices, filter specifications and any or all mode');
end
packed = zeros(9, numel(filters));
for i = 1:numel(filters)
    spec = filters{i};
    if ~isstruct(spec) || ~isscalar(spec) || ~isfield(spec, 'kind')
        error('n4m:composite_filter', 'Each filter must have a kind and named options');
    end
    switch spec.kind
        case 'leverage'
            opts = merge(struct('kind', 'leverage', 'method', 'hat', 'threshold_multiplier', 2, ...
                'absolute_threshold', [], 'n_components', 0, 'center', true), spec);
            components = scalar(opts.n_components);
            if ~(strcmp(opts.method, 'hat') || strcmp(opts.method, 'pca')) ...
                    || fix(components) ~= components || components < -2147483648 || components > 2147483647
                error('n4m:composite_filter', 'Invalid leverage method or component count');
            end
            packed(:, i) = [0; strcmp(opts.method, 'pca'); scalar(opts.threshold_multiplier); ...
                bound(opts.absolute_threshold); components; flag(opts.center); 0; 0];
        case 'quality'
            opts = merge(struct('kind', 'quality', 'max_nan_ratio', .1, 'max_zero_ratio', .5, ...
                'min_variance', 1e-8, 'max_value', [], 'min_value', [], 'check_inf', true), spec);
            packed(:, i) = [1; scalar(opts.max_nan_ratio); scalar(opts.max_zero_ratio); scalar(opts.min_variance); ...
                bound(opts.max_value); bound(opts.min_value); flag(opts.check_inf)];
        otherwise
            error('n4m:composite_filter', 'Expected a leverage or quality filter');
    end
end
% The legacy filter ABI requires contiguous row-major views.
result = n4m.n4m_composite_filter_mex(double(train).', double(probe).', packed, strcmp(mode, 'all'));
end

function defaults = merge(defaults, spec)
keys = fieldnames(spec);
for k = 1:numel(keys)
    name = keys{k};
    if ~isfield(defaults, name)
        error('n4m:composite_filter', 'Unknown filter option: %s', name);
    end
    defaults.(name) = spec.(name);
end
end

function number = scalar(value)
if ~isnumeric(value) || ~isscalar(value) || ~isreal(value) || ~isfinite(value)
    error('n4m:composite_filter', 'Filter thresholds must be finite numeric scalars');
end
number = double(value);
end

function number = flag(value)
if ~islogical(value) || ~isscalar(value)
    error('n4m:composite_filter', 'Expected a logical filter option');
end
number = double(value);
end

function values = bound(value)
if isempty(value)
    values = [0; 0];
else
    values = [1; scalar(value)];
end
end
