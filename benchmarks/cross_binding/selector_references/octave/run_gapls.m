function run_gapls(infile, outfile)
  % n4m selector draw-recording harness (benchmarks/cross_binding).
  % With time_repeats (timing run, no recording shadows), the call is timed.
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    builtin('rand', 'state', d.seed);
    N4M_REC = {}; N4M_DEPTH = 0;
    t0 = tic;
    evalc('[b, fin, sel] = gapls([d.X, d.y(:)], d.params.n_evaluations);');
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  rec = N4M_REC; N4M_REC = [];
  % Use exactly the final choice in gapls.m. Octave inserts column
  % headers into the printed support when the chosen set is wide.
  [~, k] = max(fin(2,:));
  selected = b(1:fin(1,k));
  res = struct('b', b(:)', 'fin', fin, 'sel', sel(:)', ...
               'selected', selected);
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'elapsed_ms', elapsed, 'octave', version()), ...
                                'PrettyPrint', false));
  fclose(fid);
end
