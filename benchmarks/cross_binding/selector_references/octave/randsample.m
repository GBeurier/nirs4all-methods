function y = randsample(varargin)
  % Draw-recording shadow of statistics randsample (inner rand calls hidden).
  global N4M_REC N4M_DEPTH
  if isempty(N4M_DEPTH), N4M_DEPTH = 0; end
  N4M_DEPTH = N4M_DEPTH + 1;
  try
    y = randsample_orig(varargin{:});
  catch err
    N4M_DEPTH = N4M_DEPTH - 1; rethrow(err);
  end
  N4M_DEPTH = N4M_DEPTH - 1;
  if N4M_DEPTH == 0 && iscell(N4M_REC)
    N4M_REC{end+1} = struct('kind', 'randsample', 'value', double(y(:)'));
  end
end
