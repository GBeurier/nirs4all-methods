% MATLAB's documented ifft: an input that is conjugate symmetric along the transform dimension gives a real result.
% Octave returns a complex array with ~1e-17 imaginary parts unless FFTW rounding leaves them exactly zero, and max()
% then compares magnitudes, so the authors' icoshift would pick the strongest anti-correlation in those intervals.
% This shim restores the MATLAB result for the row-wise transforms of icoshift's CC_FFTShift; nothing else is adapted.
function y = ifft(x, varargin)
  y = builtin('ifft', x, varargin{:});
  dim = 2;
  if numel(varargin) >= 2
    dim = varargin{2};
  end
  if iscomplex(y) && dim == 2 && (numel(varargin) < 1 || isempty(varargin{1}) || varargin{1} == columns(x))
    if isequal(x(:, [1, end:-1:2]), conj(x))
      y = real(y);
    end
  end
end
