function run_spa(infile, outfile)
  % n4m selector harness (benchmarks/cross_binding): runs the authors' SPA
  % (spa.m of the gui_spa distribution, Araujo et al. 2001 with the
  % Galvao et al. 2008 elimination) as spa_ref, the same file with only its
  % output list extended to expose the phase traces. VIP-SPA first keeps the
  % columns of params.mask. With time_repeats the call is timed.
  d = jsondecode(fileread(infile));
  X = d.X; y = d.y(:); p = d.params;
  cols = 1:size(X, 2);
  if isfield(p, 'mask'), cols = find(p.mask(:)' ~= 0); end
  val = logical(p.validation(:));
  Xcal = X(~val, cols); ycal = y(~val);
  Xval = X(val, cols); yval = y(val);
  m_max = p.m_max; if m_max == 0, m_max = []; end
  timed = isfield(d, 'time_repeats'); reps = 1; if timed, reps = d.time_repeats + 1; end
  elapsed = zeros(1, 0);
  for rep = 1:reps
    t0 = tic;
    [var_sel, var_sel2, SEL, PRESS, relev, PRESS_scree, PRESS_crit, order] = ...
        spa_ref(Xcal, ycal, Xval, yval, p.m_min, m_max, p.autoscaling);
    elapsed(end+1) = 1000 * toc(t0);
  end
  if timed, elapsed = elapsed(2:end); end  % the first call parses the sources
  PRESS(isinf(PRESS)) = -1;  % JSON has no infinity: unevaluated chain lengths
  res = struct('selected', sort(cols(var_sel(:)')) - 1, ...
               'selected_phase2', sort(cols(var_sel2(:)')) - 1, ...
               'chains', cols(SEL) - 1, 'press', PRESS, 'relevance', relev(:)', ...
               'elimination_order', cols(var_sel2(order(:)')) - 1, 'press_scree', PRESS_scree(:)', ...
               'press_critical', PRESS_crit);
  fid = fopen(outfile, 'w');
  fprintf(fid, '%s', jsonencode(struct('result', res, 'calls', {{}}, 'elapsed_ms', elapsed, ...
                                       'octave', version()), 'PrettyPrint', false));
  fclose(fid);
end
