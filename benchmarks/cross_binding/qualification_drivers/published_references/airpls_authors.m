% The authors' airPLS.m (Zhang, Chen and Liang 2010; github.com/zmzhang/airPLS) applied to each held-out row.
% params: lambda, order, wep, p, itermax (the arguments of airPLS.m, unchanged). A row that makes the authors' code
% fail (chol on a singular system) is reported in notes.failures and left NaN; nothing is retried.
function airpls_authors(operation, workdir)
  addpath(fullfile(workdir, 'src'));
  [params, inputs] = pub_request(workdir);
  X = inputs.evaluate;
  corrected = NaN(size(X));
  baseline = NaN(size(X));
  failures = {};
  for i = 1:rows(X)
    try
      [corrected(i, :), baseline(i, :)] = airPLS(X(i, :), params.lambda, params.order, params.wep, params.p, params.itermax);
    catch err
      failures{end + 1} = sprintf('row %d: %s', i - 1, strtrim(err.message));
    end
  end
  outputs = struct('corrected', corrected, 'baseline', baseline);
  pub_response(workdir, outputs, struct(), struct('failures', {failures}));
end
