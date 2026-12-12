% The authors' cow.m (Tomasi, van den Berg and Andersson 2004; WarpingTB, University of Copenhagen) on each held-out row.
% inputs: reference (1 x n target), evaluate (rows x n). params: segment (points per segment, boundaries shared),
% slack (maximum boundary movement), power (correlation power, Options(2)).
function cow_authors(operation, workdir)
  addpath(fullfile(workdir, 'src'));
  [params, inputs] = pub_request(workdir);
  [warping, warped] = cow(inputs.reference, inputs.evaluate, params.segment, params.slack, [0 params.power 0 0 0]);
  outputs = struct('corrected', warped, 'boundaries', warping(:, :, 1));
  pub_response(workdir, outputs, struct(), struct());
end
