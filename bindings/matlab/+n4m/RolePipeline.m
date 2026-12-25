classdef RolePipeline < handle
    % n4m.RolePipeline  Native fitted recipe, portable as N4ME state bytes.
    %
    % model = n4m.RolePipeline(steps, featureNames, options)
    % steps is a cell or struct vector. Each scalar step has method_id and
    % optional params (one scalar struct). Native catalog defaults, parameter
    % types, role order and recipe validation are authoritative.
    % featureNames is an optional ordered cell vector of character strings.
    % options accepts num_threads and max_state_bytes (native import limit).
    %
    % fit(X,Y,aux) takes full real double matrices. Optional aux fields are
    % labels, sample_weight, groups, feature_groups, block_sizes, axis,
    % X_target, fold_ids, external_parameter (ABI 2.28: one finite measured
    % value per row, the external d of EPO) and draws (ABI 2.29: a cell array
    % of recorded random draws, one double vector per random call of a
    % stochastic step, replayed instead of its seeded stream; exactly one
    % step may receive them). Integer inputs must fit int64 exactly. For a
    % classifier, pass Y=[] and integer class IDs in aux.labels.
    %
    % predict/transform/decisionFunction/predictProba/predictLabels take X
    % and optional ordered featureNames. Without names, arrays are positional;
    % native width checks always apply. predict returns int64 class IDs for
    % classifiers and an n-by-target double matrix for regressors.
    % inverseTransform takes the output of transform and returns its input, for
    % a recipe made of column scalers (standard_scale, simple_scale, normalize,
    % baseline).
    % exportStates returns one uint8 N4ME vector per stateful step. Training
    % rows are excluded by default; opt in explicitly with exportStates(true).
    % importStates validates bytes against this object's native recipe.
    % stepsInfo reports, per step, the native role, widths, column_aligned
    % (output column j is input column j) and the manifest requirement of the
    % `axis` fit input. stepFitResult(step) returns the named fit-result
    % entries that the fitted or imported state of the zero-based native
    % transformer or selector step publishes; for a selector step it also
    % holds selected_indices (zero-based int64 column indices).
    properties (Access = private)
        NativeHandle = uint64(0)
    end

    methods
        function obj = RolePipeline(steps, featureNames, options)
            if nargin < 1, steps = {}; end
            if nargin < 2, featureNames = {}; end
            if nargin < 3, options = struct(); end
            obj.NativeHandle = n4m.n4m_role_pipeline_mex( ...
                'create', steps, featureNames, options);
        end

        function obj = fit(obj, X, Y, aux)
            if nargin < 3, Y = []; end
            if nargin < 4, aux = struct(); end
            % A failed native refit retains the previous fitted state.
            n4m.n4m_role_pipeline_mex('fit', obj.handle(), X, Y, aux);
        end

        function obj = importStates(obj, states)
            % Native recipe/method/parameter/width/state-count checks apply.
            % A failed import retains the previous fitted state.
            n4m.n4m_role_pipeline_mex('import_states', obj.handle(), states);
        end

        function states = exportStates(obj, allowTrainingRows)
            if nargin < 2, allowTrainingRows = false; end
            states = n4m.n4m_role_pipeline_mex( ...
                'export_states', obj.handle(), allowTrainingRows);
        end

        function obj = setFeatureNames(obj, featureNames)
            % Native code refuses changing column identities once fitted.
            n4m.n4m_role_pipeline_mex('set_feature_names', obj.handle(), featureNames);
        end

        function value = featureNames(obj)
            value = n4m.n4m_role_pipeline_mex('feature_names', obj.handle());
        end

        function value = stepsInfo(obj)
            % state_index is zero based; sample filters have index -1.
            value = n4m.n4m_role_pipeline_mex('steps_info', obj.handle());
        end

        function value = stepFitResult(obj, step)
            % STEPFITRESULT Native fit result of one fitted or imported step.
            % step is the zero-based native step index (stepsInfo element
            % step + 1). Native code reads the entries from the step's own
            % N4ME state, identically after fit and after importStates. The
            % struct has no fields when the method publishes no fit result
            % (a selector step still reports selected_indices).
            % The terminal learner and states retaining training rows are
            % refused; no state is exported with training rows.
            value = n4m.n4m_role_pipeline_mex('step_fit_result', obj.handle(), step);
        end

        function value = fitKeepMask(obj)
            % FITKEEPMASK Training keep mask of the last fit (ABI 2.27).
            % One logical per row of the fitted X, true when every sample
            % filter kept the row. A recipe of sample filters only (no
            % regressor or classifier) has this mask as its sole result.
            % Native code refuses it after importStates (a fit fact).
            value = n4m.n4m_role_pipeline_mex('fit_keep_mask', obj.handle());
        end

        function value = isFitted(obj)
            value = n4m.n4m_role_pipeline_mex('is_fitted', obj.handle());
        end

        function value = nFeaturesIn(obj)
            value = n4m.n4m_role_pipeline_mex('n_features_in', obj.handle());
        end

        function value = nOutputs(obj)
            value = n4m.n4m_role_pipeline_mex('n_outputs', obj.handle());
        end

        function value = transformCols(obj)
            value = n4m.n4m_role_pipeline_mex('transform_cols', obj.handle());
        end

        function value = predict(obj, X, featureNames)
            if nargin < 3, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex('predict', obj.handle(), X, featureNames);
        end

        function value = transform(obj, X, featureNames)
            if nargin < 3, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex('transform', obj.handle(), X, featureNames);
        end

        function value = inverseTransform(obj, X)
            value = n4m.n4m_role_pipeline_mex('inverse_transform', obj.handle(), X);
        end

        function value = transformWithInputs(obj, X, aux, featureNames)
            %TRANSFORMWITHINPUTS transform of new rows with their row inputs (ABI 2.28).
            % aux may hold external_parameter (one value per row of X).
            % Regression-mode EPO applies the same fitted projection.
            if nargin < 4, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex('transform_with_inputs', obj.handle(), X, aux, featureNames);
        end

        function value = decisionFunction(obj, X, featureNames)
            if nargin < 3, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex( ...
                'decision_function', obj.handle(), X, featureNames);
        end

        function result = explainLinear(obj, X, background, groups)
            [a, e, y] = n4m.n4m_role_pipeline_mex('explain_linear', obj.handle(), X, background, groups);
            result = struct('attributions', permute(a, [3 2 1]), 'expected', e.', 'predictions', y.');
        end

        function [coefficients, intercept] = inputAffineCoefficients(obj)
            %INPUTAFFINECOEFFICIENTS Raw-input affine map of a fitted pipeline.
            [coefficients, intercept] = n4m.n4m_role_pipeline_mex('input_affine_coefficients', obj.handle());
        end

        function value = predictProba(obj, X, featureNames)
            if nargin < 3, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex( ...
                'predict_proba', obj.handle(), X, featureNames);
        end

        function value = predictLabels(obj, X, featureNames)
            if nargin < 3, featureNames = {}; end
            value = n4m.n4m_role_pipeline_mex('predict_labels', obj.handle(), X, featureNames);
        end

        function value = classes(obj)
            value = n4m.n4m_role_pipeline_mex('classes', obj.handle());
        end

        function close(obj)
            if obj.NativeHandle ~= 0
                n4m.n4m_role_pipeline_mex('close', obj.NativeHandle);
                obj.NativeHandle = uint64(0);
            end
        end

        function delete(obj)
            obj.close();
        end

        function saveobj(~)
            error('n4m:role_pipeline', ...
                'Native handles cannot be saved; use exportStates and the current recipe');
        end
    end

    methods (Static)
        function loadobj(~)
            error('n4m:role_pipeline', ...
                'Native handles cannot be loaded; construct a recipe and call importStates');
        end
    end

    methods (Access = private)
        function value = handle(obj)
            if obj.NativeHandle == 0
                error('n4m:role_pipeline', 'RolePipeline is closed');
            end
            value = obj.NativeHandle;
        end
    end
end
