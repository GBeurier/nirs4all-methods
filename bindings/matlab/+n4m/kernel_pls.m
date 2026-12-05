function res = kernel_pls(X, Y, n_components, kernel_type, gamma, coef0, degree)
% n4m.kernel_pls  Non-linear kernel PLS on the centred Gram design.
%
% Fits ordinary PLS (SIMPLS) with the centred kernel (Gram) matrix as the design
% matrix, so each score is t = Kc*r. This is not the algorithm of Rosipal &
% Trejo (2001), which scores with t = Kc*u and deflates the Gram matrix on both
% sides (ordinary linear PLS on the predictors for a linear kernel); this
% function does not. The two agree only when Kc is a projector, for example a
% saturated RBF Gram matrix. The paper is related scientific context. See
% parity/SCIENTIFIC_QUALIFICATION.md (MIR-PLS, fused sparse PLS and kernel PLS
% references).
%
% kernel_type: 0=linear, 1=RBF (default), 2=polynomial, 3=sigmoid.
if nargin < 4 || isempty(kernel_type), kernel_type = 1; end
if nargin < 5 || isempty(gamma),       gamma = 0.0;     end
if nargin < 6 || isempty(coef0),       coef0 = 1.0;     end
if nargin < 7 || isempty(degree),      degree = 3;      end
params = struct("kernel_type", int32(kernel_type), ...
                "gamma", double(gamma), ...
                "coef0", double(coef0), ...
                "degree", int32(degree));
res = n4m.n4m_method_fit_mex("kernel_pls", double(X), double(Y), ...
                                  int32(n_components), params);
end
