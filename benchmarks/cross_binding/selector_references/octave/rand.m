function varargout = rand(varargin)
  % Part of the n4m selector draw-recording harness (benchmarks/cross_binding).
  % Draw-recording shadow of the builtin rand (outermost calls only).
  global N4M_REC N4M_DEPTH
  if isempty(N4M_DEPTH), N4M_DEPTH = 0; end
  N4M_DEPTH = N4M_DEPTH + 1;
  try
    [varargout{1:max(1, nargout)}] = builtin('rand', varargin{:});
  catch err
    N4M_DEPTH = N4M_DEPTH - 1; rethrow(err);
  end
  N4M_DEPTH = N4M_DEPTH - 1;
  if N4M_DEPTH == 0 && iscell(N4M_REC)
    N4M_REC{end+1} = struct('kind', 'rand', 'value', double(varargout{1}(:)'));
  end
end
