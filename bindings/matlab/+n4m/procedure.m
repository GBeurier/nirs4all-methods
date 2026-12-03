function result = procedure(method_id, X, params, reference, Y, aux)
% PROCEDURE Run a native generic procedure discovered by its manifest ID.
% Generic procedures return named native results. Splitters return a folds
% struct array with zero-based int64 train and test indices. Augmenters return
% X and, when rows are mixed, Y in the original row order.
% The optional Y matrix and aux struct supply method-specific fit inputs.
% aux has the same fields as RolePipeline.fit; reference also supplies X_target.
% Masks in parameter arrays use native row-major flattening (reshape(mask.', [], 1)).
if nargin < 3
    params = struct();
end
if nargin < 4
    reference = [];
end
if nargin < 5
    Y = [];
end
if nargin < 6
    aux = struct();
end
result = n4m.n4m_procedure_mex(method_id, X, params, reference, Y, aux);
end
