function octave_affine_stack_chart(directory)
% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
if nargin == 1
    octave_standalone_charts(directory, @measure);
    return;
end
module = fileread([mfilename('fullpath') '.m']);
dispatcher = fileread(which('octave_methods_roles_adapter'));
host = struct('operators', {{'n4m:qualification.affine_stack_predict'}}, ...
    'run', @measure, 'sha256', hash('sha256', [module dispatcher]));
octave_methods_roles_adapter(host);
end

function fields = measure(operator, params, X)
assert(strcmp(operator, 'n4m:qualification.affine_stack_predict'));
base = params.base_coefficients;
trainingRows = params.source_training_samples;
params = rmfield(params, {'base_coefficients', 'source_training_samples'});
params.meta_weights = reshape(params.meta_weights.', [], 1);
stack = n4m.procedure('aom_pop.linear_stack_compress', base, params);
prediction = n4m.affine_predict(X, stack.coefficients, stack.intercept, trainingRows);
fields = [matrix('prediction', prediction), matrix('coefficients', stack.coefficients), ...
          matrix('intercept', stack.intercept)];
end

function field = matrix(name, value)
field = struct('name', name, 'kind', 'double_matrix', 'value', double(value));
end
