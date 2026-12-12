function run_mcuve(infile, outfile)
  % Run libPLS 1.95 mcuvepls with its random calls recorded (n4m harness).
  % With params.time_repeats (timing run, no recording shadows on the path),
  % the published call alone is timed that many times.
  global N4M_REC N4M_DEPTH
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  methods = {'center', 'autoscaling'};
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    builtin('rand', 'state', d.seed); builtin('randn', 'state', d.seed);
    N4M_REC = {}; N4M_DEPTH = 0;
    t0 = tic;
    UVE = mcuvepls(X, y, p.n_components, methods{p.pretreatment + 1}, p.n_runs, p.ratio);
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  res = struct('RI', UVE.RI(:)', 'MEAN', UVE.MEAN(:)', 'SD', UVE.SD(:)', ...
               'SortedVariable', UVE.SortedVariable(:)' - 1);
  rec = N4M_REC; N4M_REC = [];
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {rec}, 'octave', version(), ...
                                       'elapsed_ms', elapsed)));
  fclose(fid);
end
