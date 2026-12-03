function labels = diagnostic_labels(labels)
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
