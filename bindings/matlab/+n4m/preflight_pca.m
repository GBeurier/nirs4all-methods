function result = preflight_pca(x, components)
% Resolved spectral PCA. Observations and loading vectors occupy rows.
if ~isnumeric(x) || ~isnumeric(components)
    error('n4m:diagnostic_statistics', 'Expected a numeric matrix and component count');
end
result = n4m.n4m_diagnostic_statistics_mex('pf_pca', double(x), double(components));
end
