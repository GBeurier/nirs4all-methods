function test_output_columns()
% The number of columns that a method gives, before any fit.
pls = 'models.pls.pls_regression';
result = n4m.output_columns('preprocessing.scatter.snv', 80);
assert(strcmp(result.form, 'exact') && isequal(result.columns, int64(80)));
result = n4m.output_columns(pls, 80, struct('n_components', 5));
assert(strcmp(result.form, 'exact') && isequal(result.columns, int64(5)));
result = n4m.output_columns('filters.variance', 80);
assert(strcmp(result.form, 'at_most') && isequal(result.columns, int64(80)));
result = n4m.output_columns('models.regularized.ridge', 80);
assert(strcmp(result.form, 'unknown') && isempty(result.columns));
message = '';
try
    n4m.output_columns(pls, 20, struct('n_components', 50));
catch err
    message = err.message;
end
assert(~isempty(strfind(message, 'n_components upper bound is 20; got 50')));
disp('test_output_columns: OK');
end
