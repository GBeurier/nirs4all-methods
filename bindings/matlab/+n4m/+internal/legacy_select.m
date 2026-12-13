function res = legacy_select(name, X, Y, varargin)
% Fit the catalog selector role of a portable *_select name.
%
% varargin holds the positional arguments of the C entry point (the order of
% n4m.internal.legacy_selectors). Omitted or empty ones take the role
% default; arguments without a published default must be given. An enum
% takes its label or integer code (zero-based position in its choices). An
% internal-CV plan becomes the role's cv = min(3, floor(rows / 2)). The role
% is fitted by the generic estimator fit (n4m.fit_diagnostics): res holds its
% fit-result entries; the position entries of index_entries are 1-based, with
% selected_indices as a double row.
[specs, index_entries] = n4m.internal.legacy_selectors();
spec = specs.(name);
positional = spec.positional;
if numel(varargin) > size(positional, 1)
    error('n4m:selector', '%s takes at most %d arguments after X and Y', ...
          name, size(positional, 1));
end
params = struct();
for k = 1:numel(varargin)
    value = varargin{k};
    if isempty(value), continue; end
    param = positional{k, 2};
    if isfield(spec.choices, param)
        value = choice_label(positional{k, 1}, value, spec.choices.(param));
    end
    params.(param) = value;
end
for k = 1:numel(spec.required)
    if ~isfield(params, positional{strcmp(positional(:, 1), spec.required{k}), 2})
        error('n4m:selector', '%s requires explicit %s', name, spec.required{k});
    end
end
X = double(X);
Y = double(Y);
if isvector(Y), Y = Y(:); end
if spec.plan
    if size(X, 1) < 4
        error('n4m:selector', 'selector validation plan requires at least 4 samples');
    end
    params.cv = min(3, floor(size(X, 1) / 2));
end
res = n4m.fit_diagnostics(spec.method_id, X, Y, params);
for k = 1:numel(index_entries)
    if isfield(res, index_entries{k})
        res.(index_entries{k}) = double(res.(index_entries{k})) + 1;
    end
end
res.selected_indices = res.selected_indices(:).';
end

function label = choice_label(name, value, choices)
if ischar(value) && any(strcmp(choices, value))
    label = value;
elseif isnumeric(value) && isscalar(value) && value == fix(value) && ...
        value >= 0 && value < numel(choices)
    label = choices{double(value) + 1};
else
    error('n4m:selector', '%s must be one of %s or its integer code', ...
          name, strjoin(choices, ', '));
end
end
