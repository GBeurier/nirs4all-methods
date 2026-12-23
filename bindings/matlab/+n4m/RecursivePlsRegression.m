classdef RecursivePlsRegression < n4m.MethodResultRegression
% n4m.RecursivePlsRegression  Moving-window recursive PLS.
% Each training row is predicted by the PLS model of the WindowSize rows
% before it. The first WindowSize rows have no such model: their predictions
% are NaN, and Rmse, loss and score leave them out. predict(mdl, X) returns
% these values for the training rows. For any other rows it uses the model of
% the last WindowSize training rows (Coefficients and Intercept).
    properties (SetAccess = private)
        WindowSize
        Predictions
        InWindow
        XTrain
    end
    methods
        function obj = RecursivePlsRegression(X, y, n_components, window_size)
            if nargin < 4 || isempty(window_size), window_size = 50; end
            if isvector(y), y = y(:); end
            res = n4m.recursive_pls(X, y, n_components, window_size);
            obj.NumComponents = double(n_components);
            obj.NumPredictors = size(X, 2);
            obj.NumResponses  = size(y, 2);
            role = n4m.RolePipeline({struct("method_id", 'models.specialized.recursive', ...
                "params", struct("n_components", double(n_components), ...
                                 "window_size", double(window_size), ...
                                 "scale_x", false, "scale_y", false))});
            role.fit(double(X), double(y));
            [obj.Coefficients, obj.Intercept] = role.inputAffineCoefficients();
            obj.UseIntercept = true;
            obj.XMean = zeros(1, size(X, 2));
            obj.YMean = zeros(1, size(y, 2));
            obj.WindowSize = int32(window_size);
            obj.XTrain = double(X);
            obj.InWindow = res.in_window;
            obj.Predictions = res.predictions;
            obj.Predictions(obj.InWindow(:) == 0, :) = NaN;
            obj.Rmse = res.rmse_predictable;
            obj.Method = "recursive_pls";
            obj.Extra = struct("window_size", obj.WindowSize);
        end
        function yhat = predict(obj, X)
            if ~isequal(double(X), obj.XTrain)
                yhat = predict@n4m.MethodResultRegression(obj, X);
                return;
            end
            yhat = obj.Predictions;
            if obj.NumResponses == 1, yhat = yhat(:, 1); end
        end

        function l = loss(obj, X, y)
            [yhat, y] = obj.rows_with_prediction(X, y);
            l = mean((yhat(:) - y(:)) .^ 2);
        end

        function s = score(obj, X, y)
            [yhat, y] = obj.rows_with_prediction(X, y);
            s = 1 - sum((yhat - y) .^ 2, 1) ./ sum((y - mean(y, 1)) .^ 2, 1);
        end
    end
    methods (Access = private)
        function [yhat, y] = rows_with_prediction(obj, X, y)
            yhat = predict(obj, X);
            if isvector(y), y = y(:); end
            if isequal(double(X), obj.XTrain)
                yhat = yhat(obj.InWindow(:) ~= 0, :);
                y = y(obj.InWindow(:) ~= 0, :);
            end
        end
    end
end
