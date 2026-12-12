% Octave has no interp1q, which the authors' cow.m calls for linear interpolation on increasing abscissae.
% interp1q(x, y, xi) is interp1 with the linear method (MATLAB's own documented replacement); nothing else is adapted.
function yi = interp1q(x, y, xi)
  yi = interp1(x, y, xi, 'linear');
end
