function VISSA_round=vissa_round(varargin)
  % Trace-capturing wrapper: calls the authors' unmodified vissa_round
  % (copied as vissa_round_orig by the harness) and records its output.
  global N4M_ROUNDS
  VISSA_round=vissa_round_orig(varargin{:});
  if iscell(N4M_ROUNDS), N4M_ROUNDS{end+1}=VISSA_round; end
end
