% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function spxy_ios(operation, workdir)
  addpath(fullfile(workdir, 'src'));
  [params, inputs] = pub_request(workdir);
  [~, ~, ~, ~, train, test] = spxy(inputs.x, inputs.y, params.n_train);
  outputs = struct('train', train, 'test', test);
  pub_response(workdir, outputs, struct(), struct());
end
