function test_binding_defaults()
% The native method descriptor is the only source of a parameter default.
% Wrappers are found from the descriptor name. A literal default in a wrapper
% must equal the descriptor; a default fit must equal the default fit of the
% native role.
methods = jsondecode(n4m.manifest_json()).methods;
if isstruct(methods), methods = num2cell(methods); end
root = fullfile(fileparts(fileparts(mfilename('fullpath'))), '+n4m');
n = 40; p = 12;
X = sin((1:n)' * (1:p) / 9) + cos((1:n)' + (1:p) / 7) .* (1:p);
y = 1.3 + 0.7 * X(:, 2) - 0.4 * X(:, 6) + sin((1:n)');
literals = 0; fits = {}; failures = {};
for i = 1:numel(methods)
    method = methods{i};
    parts = strsplit(method.fq_name, '.');
    name = parts{end};
    if ~exist(fullfile(root, [name '.m']), 'file'), continue; end
    source = fileread(fullfile(root, [name '.m']));
    params = method.params;
    if isstruct(params), params = num2cell(params); end
    known = {};
    for j = 1:numel(params)
        spec = params{j};
        known{end + 1} = spec.name;
        literal = regexp(source, ['nargin[^\n]*?\n?\s*\<' spec.name '\s*=\s*([^=;][^;]*);'], ...
            'tokens', 'once');
        if isempty(literal) || isempty(spec.default), continue; end
        value = eval(literal{1});
        if isempty(value), continue; end
        literals = literals + 1;
        if ~isequal(char(string_of(value)), char(string_of(spec.default)))
            failures{end + 1} = sprintf('%s.%s is %s, the descriptor says %s', name, spec.name, ...
                string_of(value), string_of(spec.default));
        end
    end
    roles = cellstr(method.roles);
    arguments = regexp(source, '\(([^)]*)\)', 'tokens', 'once');
    if ~any(strcmp(roles, 'regressor')) || ...
            isempty(regexp(arguments{1}, '^X, Y, (n_components|n_predictive|max_components)\>'))
        continue;
    end
    Y = y;
    if strcmp(name, 'o2pls'), Y = [y X(:, 1:5)]; end
    try
        if strncmp(source, 'function [', 10) % [coefficients, x_mean, y_mean, predictions]
            [~, ~, ~, predictions] = n4m.(name)(X, Y, 2);
        else
            predictions = getfield(n4m.(name)(X, Y, 2), 'predictions');
        end
    catch err
        % A parameter without a published default is asked for.
        assert(~isempty(regexp(err.message, 'required|requires|Usage|undefined')), err.message);
        continue;
    end
    settings = struct();
    for key = {'n_components', 'n_predictive', 'max_components'}
        if any(strcmp(known, key{1})), settings.(key{1}) = 2; end
    end
    try
        model = n4m.RolePipeline({struct('method_id', method.method_id, 'params', settings)});
    catch err
        failures{end + 1} = sprintf('%s: the wrapper has a default, the role does not (%s)', ...
            name, err.message);
        continue;
    end
    model.fit(X, Y);
    difference = max(max(abs(model.predict(X) - predictions)));
    if ~(difference <= 1e-9 * max(abs(Y(:))))
        failures{end + 1} = sprintf('%s: default fit differs from the role by %g', name, difference);
    end
    model.close();
    fits{end + 1} = name;
end
fprintf('%d literal defaults, %d default fits: %s\n', literals, numel(fits), strjoin(fits, ' '));
assert(isempty(failures), strjoin(failures, sprintf('\n')));
assert(all(ismember({'ridge_pls', 'robust_pls', 'cppls', 'ecr', 'gpr_pls'}, fits)));

% n4m.pls_fit has no method of its own name.
[~, ~, ~, predictions] = n4m.pls_fit(X, y, 2);
model = n4m.RolePipeline({struct('method_id', 'models.pls.pls_fit_simple', ...
    'params', struct('n_components', 2))});
model.fit(X, y);
assert(max(abs(model.predict(X) - predictions)) < 1e-9);
model.close();

% Savitzky-Golay with omitted options is the native default filter.
model = n4m.RolePipeline({struct('method_id', 'preprocessing.derivatives.savitzky_golay', ...
    'params', struct())});
model.fit(X, y);
assert(max(max(abs(model.transform(X) - n4m.savgol_transform(X)))) == 0);
model.close();

% The class wrappers and n4m.fit use the same values and report them.
model = n4m.fit('robust_pls', X, y);
fitted = n4m.robust_pls(X, y, 2);
assert(max(abs(model.predict(X) - fitted.predictions)) < 1e-9);
assert(model.MaxIrlsIter == fitted.params.max_irls_iter);

% The sparsity threshold reaches the discriminant kernel.
labels = int32(mod((0:n - 1)', 3));
Z = double(labels) * (1:p) + 4 * sin((1:n)' * (1:p) * 1.7);
weak = n4m.sparse_pls_da(Z, labels, 2, 0.05);
strong = n4m.sparse_pls_da(Z, labels, 2, 0.9);
assert(max(max(abs(weak.predictions - strong.predictions))) > 1e-3);

% Default monitoring: the empirical 95 % limits hold on the reference rows.
monitored = n4m.pls_monitoring(X, y, X, 2);
assert(mean(monitored.t2_alarms) <= 0.05 && mean(monitored.q_alarms) <= 0.05);
end

function text = string_of(value)
if ischar(value) || isstring(value)
    text = char(value);
else
    text = mat2str(double(value(:)'), 17);
end
end
