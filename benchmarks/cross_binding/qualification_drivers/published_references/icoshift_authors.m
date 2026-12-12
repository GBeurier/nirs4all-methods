% The authors' icoshift.m 3.0 (Savorani, Tomasi and Engelsen 2010; University of Copenhagen) on the held-out rows.
% inputs: reference (1 x n target), evaluate (rows x n). params: interval (interval length in points; the remainder
% forms a last short interval), max_shift (n), fill (options(2): 1 previous point, 0 NaN).
% Under Octave, octave_ifft/ifft.m gives MATLAB's real ifft of conjugate-symmetric input (see that file).
function icoshift_authors(operation, workdir)
  addpath(fullfile(workdir, 'src'));
  if exist('OCTAVE_VERSION', 'builtin')
    addpath(fullfile(fileparts(mfilename('fullpath')), 'octave_ifft'));
  end
  [params, inputs] = pub_request(workdir);
  columns = columns(inputs.evaluate);
  starts = 1:params.interval:columns;
  ends = min(starts + params.interval - 1, columns);
  bounds = reshape([starts; ends], 1, []);
  options = [0 params.fill 0 NaN 0 0];
  [shifted, ints, ind] = icoshift(inputs.reference, inputs.evaluate, bounds, params.max_shift, options);
  outputs = struct('corrected', shifted, 'shifts', ind, 'intervals', ints);
  pub_response(workdir, outputs, struct(), struct());
end
