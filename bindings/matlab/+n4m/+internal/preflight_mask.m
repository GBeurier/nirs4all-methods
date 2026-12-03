function mask = preflight_mask(mask, x)
% Convert a host matrix mask to the native row-major byte contract.
if ~isempty(mask) && (~islogical(mask) || issparse(mask) || ~isequal(size(mask), size(x)))
    error('n4m:diagnostic_statistics', 'Expected a logical mask matching the matrix');
end
mask = uint8(reshape(mask.', [], 1));
end
