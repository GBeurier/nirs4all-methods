classdef MbPlsRegression < n4m.MethodResultRegression
% n4m.MbPlsRegression — Multi-block PLS.
% predict uses the stored intercept directly (coefficients are already
% in original X scale + intercept folds in y_mean - x_mean @ coef).
    properties (SetAccess = private)
        BlockSizes
        BlockWeights
        XScale
        ScaleY = false
    end
    methods
        function obj = MbPlsRegression(X, y, n_components, block_sizes, scale_y)
            if nargin < 4
                error("n4m:nargin", "block_sizes required");
            end
            if nargin < 5, scale_y = false; end
            if isvector(y), y = y(:); end
            res = n4m.mb_pls(X, y, n_components, block_sizes, scale_y);
            obj = obj.absorb_result(res, n_components, size(X, 2));
            obj.BlockSizes   = int32(block_sizes(:));
            obj.BlockWeights = res.block_weights;
            obj.XScale       = res.x_scale;
            obj.ScaleY       = logical(scale_y);
            obj.Method       = "mb_pls";
        end
    end
end
