function score = adjusted_rand_index(labels_a, labels_b)
% ADJUSTED_RAND_INDEX Hubert-Arabie agreement between two partitions.
% Supply equal-length numeric label vectors. Signed int64 labels are
% preserved. Floating-point labels must be integers in [-flintmax, flintmax].
% Negative labels are ordinary labels. The result is NaN for fewer than two
% observations or if both partitions are constant or both all singletons.
score = n4m.n4m_diagnostic_statistics_mex('ari', encode(labels_a), encode(labels_b));
end

function labels = encode(labels)
if ~isnumeric(labels) || ~isreal(labels) || issparse(labels)
    error('n4m:diagnostic_statistics', 'Expected full real numeric labels');
end
if isfloat(labels) && any(~isfinite(labels(:)) | abs(labels(:)) > flintmax(class(labels)) ...
        | fix(labels(:)) ~= labels(:))
    error('n4m:diagnostic_statistics', 'Floating-point labels must be exact integers');
end
if isa(labels, 'uint64') && any(labels(:) > uint64(intmax('int64')))
    error('n4m:diagnostic_statistics', 'Labels must fit in signed int64');
end
labels = int64(labels);
end
