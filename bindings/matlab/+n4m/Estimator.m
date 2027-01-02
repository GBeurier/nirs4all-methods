classdef Estimator < handle
    % Single native estimator. Pass a method id and parameters, or N4ME bytes.
    properties (Access = private)
        NativeHandle = uint64(0)
    end
    methods
        function obj = Estimator(id, params)
            if nargin < 2, params = struct(); end
            obj.NativeHandle = n4m.n4m_role_pipeline_mex('estimator', id, params);
        end
        function fit(obj, X, y, inputs)
            if nargin < 4, inputs = struct(); end
            n4m.n4m_role_pipeline_mex('fit', obj.NativeHandle, X, y, n4m.internal.pack_named(inputs));
        end
        function out = predict(obj, X)
            out = n4m.n4m_role_pipeline_mex('predict', obj.NativeHandle, X);
        end
        function out = getMask(obj, X, y)
            if nargin < 3, y = []; end
            out = n4m.n4m_role_pipeline_mex('mask', obj.NativeHandle, X, y);
        end
        function out = containsTrainingRows(obj)
            out = n4m.n4m_role_pipeline_mex('contains_training_rows', obj.NativeHandle);
        end
        function out = query(obj, operation, inputs, X)
            if nargin < 3, inputs = struct(); end
            if nargin < 4, X = []; end
            out = n4m.n4m_role_pipeline_mex('query', obj.NativeHandle, operation, X, n4m.internal.pack_named(inputs));
        end
        function out = fitResult(obj)
            out = n4m.n4m_role_pipeline_mex('result', obj.NativeHandle);
        end
        function out = toN4me(obj, allow)
            if nargin < 2, allow = false; end
            out = n4m.n4m_role_pipeline_mex('export', obj.NativeHandle, allow);
        end
        function delete(obj)
            if obj.NativeHandle ~= 0
                n4m.n4m_role_pipeline_mex('close', obj.NativeHandle);
                obj.NativeHandle = uint64(0);
            end
        end
    end
end
