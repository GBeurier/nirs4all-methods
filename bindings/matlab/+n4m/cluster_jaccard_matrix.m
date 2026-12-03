function result = cluster_jaccard_matrix(labels_a, labels_b, n_clusters_a, n_clusters_b)
% Compare zero-based cluster labels. Negative labels are unassigned.
% The result contains Jaccard scores, exact intersection counts and margins.
% A pair of empty clusters has undefined overlap (NaN).
if ~isnumeric(n_clusters_a) || ~isnumeric(n_clusters_b)
    error('n4m:diagnostic_statistics', 'Expected numeric cluster counts');
end
result = n4m.n4m_diagnostic_statistics_mex('jaccard', n4m.internal.diagnostic_labels(labels_a), ...
    n4m.internal.diagnostic_labels(labels_b), double(n_clusters_a), double(n_clusters_b));
end
