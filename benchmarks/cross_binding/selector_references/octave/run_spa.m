function run_spa(infile, outfile)
  % Run both outputs of the untouched Araujo/Galvao GUI SPA implementation.
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  val = logical(p.validation(:));
  Xcal = X(~val, :); ycal = y(~val);
  Xval = X(val, :); yval = y(val);
  m_max = p.m_max; if m_max == 0, m_max = []; end
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, reps);
  for rep = 1:reps
    t0 = tic;
    [var_sel, var_sel2] = spa(Xcal, ycal, Xval, yval, p.m_min, m_max, p.autoscaling);
    elapsed(rep) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end
  res = struct('selected', sort(var_sel(:)') - 1, ...
               'selected_phase2', sort(var_sel2(:)') - 1);
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {{}}, 'elapsed_ms', elapsed, ...
                                       'octave', version()), 'PrettyPrint', false));
  fclose(fid);
end
