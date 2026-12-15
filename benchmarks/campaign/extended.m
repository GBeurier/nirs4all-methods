args = argv();
assert(strcmp(version(), '10.3.0'));
x = dlmread('x');
switch args{1}
  case 'ridge'
    y = dlmread('y');
    z = center(x, 1);
    coef = [z; eye(columns(x))] \ [center(y, 1); zeros(columns(x), 1)];
    result = mean(y) + z * coef;
  case 'resample_transformer'
    result = interp1(linspace(0, 1, columns(x)), x', linspace(0, 1, 31))';
  case 'baseline'
    result = center(x, 1);
  case 'standard_scale'
    result = zscore(x, 0, 1);
  case 'simple_scale'
    result = rescale(x, 0, 1, 'inputmin', min(x), 'inputmax', max(x));
  case 'normalize'
    result = x ./ norm(x, 2, 'columns');
  case 'log_transform'
    result = log(x);
  case 'robust_snv'
    result = (x - median(x, 2)) ./ (1.4826 * mad(x, 1, 2));
  case 'kopls'
    path_to_package = getenv('N4M_KOPLS_OCTAVE');
    assert(endsWith(path_to_package, 'kopls_MATLAB_1.1.0'));
    addpath(path_to_package);
    y = dlmread('y');
    d2 = sum(x .^ 2, 2);
    k = exp(-0.2 * (d2 + d2' - 2 * x * x'));
    model = koplsModel(k, y, 1, 1, 'mc', 'mc');
    result = koplsPredict(k, k, k, model, 1, 1).Yhat;
  case 'snv'
    result = zscore(x, 0, 2);
  case 'derivate'
    result = diff(x, 1, 2);
  case 'first_derivative'
    result = gradient(x);
  case 'detrend'
    result = detrend(x')';
  case {'flexible_pca', 'flexible_svd'}
    if strcmp(args{1}, 'flexible_pca')
      x = center(x, 1);
    end
    [~, ~, v] = svd(x, 'econ');
    result = x * v(:, 1:2);
  case 'area_normalization'
    result = x ./ sum(x, 2);
  case 'row_l2_normalize'
    result = x ./ norm(x, 2, 'rows');
  case 'from_absorbance'
    result = power(10, -x);
  case 'to_absorbance'
    result = -log10(x);
  otherwise
    error('No Octave reference for this operation');
end
dlmwrite('results', result, 'delimiter', ' ', 'precision', '%.17g');
