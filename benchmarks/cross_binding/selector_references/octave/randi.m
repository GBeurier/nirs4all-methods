function varargout = randi(varargin)
  % Draw-recording shadow of the builtin randi (outermost calls only).
  global N4M_REC N4M_DEPTH
  if isempty(N4M_DEPTH), N4M_DEPTH = 0; end
  N4M_DEPTH = N4M_DEPTH + 1;
  try
    [varargout{1:max(1, nargout)}] = builtin('randi', varargin{:});
  catch err
    N4M_DEPTH = N4M_DEPTH - 1; rethrow(err);
  end
  N4M_DEPTH = N4M_DEPTH - 1;
  if N4M_DEPTH == 0 && iscell(N4M_REC)
    N4M_REC{end+1} = struct('kind', 'randi', 'value', double(varargout{1}(:)'));
  end
end
