function score = adjusted_rand_index(labels_a, labels_b)
% ADJUSTED_RAND_INDEX Hubert-Arabie agreement between two partitions.
% Supply equal-length numeric label vectors. Signed int64 labels are
% preserved. Floating-point labels must be integers in [-flintmax, flintmax].
% Negative labels are ordinary labels. The result is NaN for fewer than two
% observations or if both partitions are constant or both all singletons.
score = n4m.n4m_diagnostic_statistics_mex('ari', n4m.internal.diagnostic_labels(labels_a), ...
    n4m.internal.diagnostic_labels(labels_b));
end
