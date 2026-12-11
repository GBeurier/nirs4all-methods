% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function stack_host()
recipe = fileread(getenv('N4M_STACK_FIXTURE'));
if strcmp(getenv('N4M_STACK_MODE'), 'sdk')
  result = nirs4all.runNestedStackPipeline(recipe, @apply_role);
  result.entry_point = 'nirs4all.runNestedStackPipeline';
else
  result = jsondecode(n4a_nested_stack_mex(recipe, @apply_role, false));
  result.entry_point = 'Octave CLI / n4m';
end
if isfield(result, 'error'), error('%s', result.error); endif
fprintf('%s', jsonencode(result));
endfunction

function values = apply_role(operation, recipe, x, y, query)
if operation == 1
  result = n4m.procedure('aom_pop.linear_ridge_grid', x, struct());
  values = result.alphas(:);
  return;
endif
model = n4m.RolePipeline(jsondecode(recipe));
cleanup = onCleanup(@() model.close());
model.fit(x, y);
values = model.predict(query).';
endfunction
