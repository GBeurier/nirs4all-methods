function run_itoolbox(infile, outfile)
  % n4m selector reference harness (benchmarks/cross_binding).
  % Runs the authors' siPLS routine (Norgaard et al.) on
  % mean-centred X with manual cross-validation segments, and writes their
  % model fields as JSON. With time_repeats the call is timed.
  d = jsondecode(fileread(infile));
  X = d.X; Y = d.y; if isvector(Y), Y = Y(:); end
  p = d.params;
  segs = p.segments;
  if ~iscell(segs), segs = num2cell(segs, 2); end
  segs = cellfun(@(s) s(:), segs, 'UniformOutput', false);
  intervals = p.intervals(:)';
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    t0 = tic;
    M = sipls(X, Y, p.max_lv, 'mean', intervals, p.no_of_comb, [], 'manual', segs);
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  res = struct('allint', M.allint, 'RMSE', cell2mat(M.RMSE(:)), ...
               'IntComb', cell2mat(M.IntComb(:)), 'minRMSE', M.minRMSE(:)', ...
               'minComb', M.minComb{1}, 'minPLSC', M.minPLSC(:)');
  out = struct('result', res, 'calls', {{}}, 'elapsed_ms', elapsed, 'octave', OCTAVE_VERSION);
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(out, 'PrettyPrint', false));
  fclose(fid);
end
