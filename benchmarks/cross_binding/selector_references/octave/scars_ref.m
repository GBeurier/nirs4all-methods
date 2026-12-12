function F = scars_ref(X, y, A, fold, method, N, M, sample_ratio, selectLV, order)
%+++ Paper-derived SCARS (Zheng et al., CILS 112 (2012) 48-54) written as a
%+++ sibling of libPLS 1.95 carspls: libPLS pls/plscv, randperm Monte Carlo
%+++ sampling and statistics randsample adaptive reweighted sampling.
%+++ Paper-derived reference of the n4m harness; see cpp/src/core/scars_selection.hpp.
[Mx, Nx] = size(X);
A = min([Mx Nx A]);
nsam = floor(Mx * sample_ratio);
b = log(1 / (2 / Nx)) / (N - 1);  a = exp(b);   % r_i = a exp(-b i), r_1 = 1, r_N = 2/p
Vsel = 1:Nx;
STAB = zeros(Nx, N); SUB = zeros(Nx, N); Ratio = zeros(1, N);
for iter = 1:N
  C = zeros(M, Nx);
  for s = 1:M
    perm = randperm(Mx);
    cal = perm(1:nsam);
    PLS = pls(X(cal, Vsel), y(cal), A, method);
    C(s, Vsel) = PLS.regcoef_original(1:end-1)';
  end
  c = zeros(Nx, 1);
  c(Vsel) = (abs(mean(C(:, Vsel), 1)) ./ std(C(:, Vsel), 0, 1))';
  STAB(:, iter) = c;
  ratio = a * exp(-b * iter);
  Ratio(iter) = ratio;
  K = round(Nx * ratio);
  w = c;
  [~, indexw] = sort(-w);
  w(indexw(K+1:end)) = 0;
  Vsel = unique(randsample(Nx, Nx, true, w));
  Vsel = Vsel(:)';
  SUB(Vsel, iter) = 1;
end
RMSECV = zeros(1, N); LV = zeros(1, N);
for i = 1:N
  vsel = find(SUB(:, i) ~= 0);
  CV = plscv(X(:, vsel), y, A, fold, method, 0, order);
  if selectLV == 0
    RMSECV(i) = CV.RMSECV_min; LV(i) = CV.optLV;
  else
    RMSECV(i) = CV.RMSECV_min_1SD; LV(i) = CV.optLV_1SD;
  end
end
[RMSECV_min, iterOPT] = min(RMSECV);
F.stability = STAB; F.subsets = SUB; F.ratio = Ratio; F.RMSECV = RMSECV; F.LV = LV;
F.RMSECV_min = RMSECV_min; F.iterOPT = iterOPT; F.vsel = find(SUB(:, iterOPT) ~= 0)';
