classdef GenericMethodResult
% n4m.GenericMethodResult  Classdef fallback for MethodResult kernels.
%
% This keeps the tier-2 factory usable for selectors, diagnostics,
% transformers and paper-only smoke methods whose natural output is not a
% reusable regression coefficient model.
%
% The property Output holds the training output selected by PredictionKey.
% raw_result() returns all fields of the training fit.
%
% predict(mdl, X) and transform(mdl, X) return Output for the training rows.
% The help of n4m.fit lists the methods that also take other rows. They use the
% native role of the same method (n4m.RolePipeline), fitted once, on the stored
% training data, or the native monitoring call for T2 and Q. The result has
% the layout of Output: one row for each row of X, or one column for each row
% of X for the class IDs of pls_lda and pls_logistic and for the statistics.
% A PredictionKey or a setting that exists for the training rows only stops
% with n4m:nopredict. Selectors, approximate_press and one_se_rule return
% Output for any X: it does not describe rows.

    properties (SetAccess = protected)
        Algo
        Result
        PredictionKey
        NumPredictors
        NumRows
        Output
    end

    properties (Access = private)
        Recipe = []   % role recipe and training data, [] without a role
        States        % map with the state bytes of the fitted role
    end

    methods
        function obj = GenericMethodResult(algo, X, Y, n_components, params, prediction_key)
            if nargin < 5 || isempty(params)
                params = struct();
            end
            if nargin < 6 || isempty(prediction_key)
                prediction_key = "predictions";
            end
            obj.Algo = char(algo);
            obj.PredictionKey = char(prediction_key);
            obj.NumPredictors = size(X, 2);
            obj.NumRows = size(X, 1);
            obj.Result = n4m.n4m_method_fit_mex( ...
                obj.Algo, double(X), double(Y), int32(n_components), params);
            obj.Output = n4m.GenericMethodResult.materialize_result( ...
                obj.Result, obj.PredictionKey, obj.NumPredictors);
            obj.Recipe = n4m.GenericMethodResult.role_recipe( ...
                obj.Algo, double(X), double(Y), double(n_components), params, obj.Result);
            obj.States = containers.Map('KeyType', 'char', 'ValueType', 'any');
        end

        function yhat = predict(obj, X)
            if size(X, 2) ~= obj.NumPredictors
                error("n4m:shape", ...
                      "X has %d features, but method was fitted with %d", ...
                      size(X, 2), obj.NumPredictors);
            end
            if isempty(obj.Recipe) || isequal(double(X), obj.Recipe.rows)
                yhat = obj.Output;
            else
                yhat = obj.predict_new_rows(double(X));
            end
        end

        function Xt = transform(obj, X)
            if strcmp(obj.Algo, 'on_pls') && isempty(obj.Output) && size(X, 2) == obj.NumPredictors
                role = obj.fitted_role();   % the method has scores and no predictions
                Xt = role.transform(double(X));
            else
                Xt = predict(obj, X);
            end
        end

        function res = raw_result(obj)
            res = obj.Result;
        end
    end

    methods (Access = private)
        function yhat = predict_new_rows(obj, X)
            recipe = obj.Recipe;
            key = obj.PredictionKey;
            if ~isfield(obj.Result, key) && ~any(strcmp(key, {'selected_indices', 'mask', 'support'}))
                key = 'predictions';   % the fallback of materialize_result
            end
            if any(strcmp(key, {'training_scores', 'predictive_variance', 'neighbor_indices', ...
                                'neighbor_indices_i64', 'operator_outputs', 'dmodx'}))
                error('n4m:nopredict', ...
                      ['%s of %s describes the training rows only. It is in the property Output. ' ...
                       'For new rows, %s'], key, obj.Algo, recipe.instead);
            elseif ~any(strcmp(key, recipe.keys))
                yhat = obj.Output;   % a property of the model, not of the rows
                return;
            end
            if ~isempty(recipe.unsupported)
                error('n4m:nopredict', ...
                      ['%s was fitted with %s, which has no equivalent for new rows. ' ...
                       'The training output is in the property Output. For new rows, ' ...
                       'fit without this setting, or use n4m.RolePipeline with method_id %s'], ...
                      obj.Algo, recipe.unsupported, recipe.step.method_id);
            end
            if strcmp(recipe.kind, 'refused')
                error('n4m:nopredict', '%s: for new rows, %s', obj.Algo, recipe.instead);
            elseif strcmp(recipe.kind, 'statistics')
                % T2, Q and their alarms: the reference is always the training data.
                params = recipe.aux;
                params.X_monitor = X;
                res = n4m.n4m_method_fit_mex('pls_monitoring_run', ...
                    recipe.X, recipe.Y, int32(recipe.step.params.n_components), params);
                yhat = double(res.(key));
                return;
            end
            role = obj.fitted_role();
            switch recipe.kind
            case 'transform'
                yhat = role.transform(X);
            case 'one_hot'
                yhat = double(double(role.predict(X)) == (0:size(obj.Result.predictions, 2) - 1));
            case 'scores'
                yhat = role.decisionFunction(X);
            case 'class_ids'
                if strcmp(key, 'decision_scores')
                    yhat = role.decisionFunction(X);
                elseif strcmp(key, 'probabilities')
                    yhat = role.predictProba(X);
                else
                    yhat = double(role.predict(X)).';
                end
            otherwise
                yhat = role.predict(X);
            end
        end

        function role = fitted_role(obj)
            recipe = obj.Recipe;
            role = n4m.RolePipeline({recipe.step});
            states = obj.States;   % a handle: the next calls and the copies share it
            if isKey(states, 'fitted')
                role.importStates(states('fitted'));
            else
                role.fit(recipe.X, recipe.Y, recipe.aux);
                states('fitted') = role.exportStates(true);
            end
        end
    end

    methods (Static, Access = private)
        function v = setting(params, name, default)
            v = default;
            if isfield(params, name) && ~isempty(params.(name))
                v = double(params.(name)(:)).';
            end
        end

        function recipe = role_recipe(algo, X, Y, k, params, res)
            % The role that fits the same model as n4m_method_fit_mex.
            % The defaults are those of the MEX function, not of the catalog.
            setting = @(name, default) n4m.GenericMethodResult.setting(params, name, default);
            settings = struct('n_components', k);
            aux = struct();
            kind = 'predict';
            rows = X;     % the rows that Output describes
            keys = {'predictions', 'decision_scores', 'probabilities'};   % what new rows can get
            instead = 'leave PredictionKey at its default to get predictions';
            fixed = {};   % MEX settings that change this model and that the role lacks
            switch algo
            case 'random_subspace_pls'
                id = 'models.ensembles.random_subspace_pls';
                settings.n_estimators = res.n_estimators;
                settings.features_per_subspace = res.features_per_subspace;
                settings.seed = setting('seed', 0);
            case 'gpr_pls'
                id = 'models.specialized.gpr_pls';
                settings.length_scale = res.length_scale;
                settings.noise_level = res.noise_level;
            case 'lw_pls'
                id = 'models.local.lw_pls';
                settings.n_neighbors = res.n_neighbors;
                settings.mode = 'knn';
                fixed = {'solver'};
            case 'rosa'
                id = 'models.multiblock.rosa';
                aux.block_sizes = setting('block_sizes', []);
            case 'so_pls'
                id = 'models.multiblock.so_pls';
                settings = struct('n_components_per_block', setting('n_components_per_block', []));
                aux.block_sizes = setting('block_sizes', []);
            case 'fused_sparse_pls'
                id = 'models.sparse.fused_sparse_pls';
                settings.l1_lambda = res.l1_lambda;
                settings.fusion_lambda = res.fusion_lambda;
            case 'group_sparse_pls'
                id = 'models.sparse.group_sparse_pls';
                modes = {'regression', 'canonical'};
                settings.keep_groups = setting('keep_groups', 0);
                settings.mode = modes{setting('mode', 0) + 1};
                settings.scale = setting('scale', 1) ~= 0;
                settings.max_iter = setting('max_iter', 500);
                settings.tol = setting('tol', 1e-6);
                aux.feature_groups = setting('group_assignment', []);
            case {'aom_pls', 'pop_pls'}
                id = ['aom_pop.' algo];
                % The operators and the contiguous folds of n4m_method_fit_mex.
                n_ops = res.n_operators;
                op_kinds = [0 8 8 9 9 9 7 7 15];
                offsets = [0 0 2 4 7 10 13 14 15 16];
                op_params = [11 2, 21 3, 11 2 1, 21 3 1, 11 2 2, 1, 2, 1];
                n = size(X, 1);
                cv = max(2, min(max(2, setting('cv', 5)), floor(n / 2)));
                settings = struct('max_components', res.max_components, 'cv', cv, ...
                    'op_kinds', op_kinds(1:n_ops), 'param_offsets', offsets(1:n_ops + 1), ...
                    'op_params', op_params(1:offsets(n_ops + 1)));
                aux.fold_ids = min(floor((0:n - 1) / floor(n / cv)), cv - 1);
            case {'pls_lda', 'pls_qda', 'pls_logistic', 'sparse_pls_da'}
                aux.labels = setting('y_labels', []);
                Y = [];
                if strcmp(algo, 'sparse_pls_da')
                    id = 'models.sparse.sparse_pls_da';
                    settings.sparsity_lambda = setting('sparsity_lambda', 0.05);
                    kind = 'one_hot';
                else
                    id = ['models.classification.' algo];
                    fixed = {'solver', 'scale_x', 'scale_y'};
                    kind = 'class_ids';
                    if strcmp(algo, 'pls_qda'), kind = 'scores'; end
                end
            case 'pls_cox'
                id = 'models.heads.pls_cox';
                Y = [setting('survival_times', []).' setting('event_indicators', []).'];
            case {'ds', 'pds'}
                id = ['models.transfer.' algo];
                settings = struct();
                if strcmp(algo, 'pds'), settings.window_half_width = res.window_half_width; end
                aux.X_target = double(params.X_target);
                Y = [];
                kind = 'transform';
            case 'aom_preprocess'
                id = 'aom_pop.aom_preprocessing';
                % The operators of n4m_method_fit_mex, without parameters.
                op_kinds = [0 1 3 2 4];
                modes = {'hard', 'soft'};
                settings = struct('op_kinds', op_kinds(1:res.n_operators), ...
                    'param_offsets', zeros(1, res.n_operators + 1), 'op_params', [], ...
                    'gating_mode', modes{res.mode + 1});
                keys = {'transformed'};
                instead = 'set PredictionKey to "transformed"';
                Y = [];
                kind = 'transform';
            case 'on_pls'
                id = 'models.multiblock.on_pls';
                settings = struct('n_joint', setting('n_joint', 1), ...
                    'n_unique_per_block', setting('n_unique_per_block', []));
                aux.block_sizes = setting('block_sizes', []);
                keys = {'predictions'};
                instead = 'use transform(mdl, X): this method has scores and no predictions';
                Y = [];
                kind = 'refused';
            case {'pls_diagnostics_compute', 'pls_monitoring_run'}
                id = 'diagnostics.pls_monitoring';
                keys = {'t2', 'q', 't2_alarms', 'q_alarms', 'any_alarms'};
                aux = params;
                instead = ['use n4m.procedure("diagnostics.pls_diagnostics", X, params, Xnew, y): ' ...
                           'its dmodx is divided by the residual deviation of the training rows'];
                kind = 'statistics';
                if strcmp(algo, 'pls_monitoring_run')
                    rows = double(params.X_monitor);
                elseif isfield(params, 'X_reference')
                    instead = 'fit without X_reference: the statistics of new rows use the training rows as reference';
                    kind = 'refused';
                end
            otherwise
                recipe = [];
                return;
            end
            unsupported = '';
            for name = fixed
                % SIMPLS (1) without scaling (0) is the default of the MEX function.
                default = double(strcmp(name{1}, 'solver'));
                value = setting(name{1}, default);
                if value >= 0 && value ~= default, unsupported = name{1}; end
            end
            recipe = struct('X', X, 'Y', Y, 'rows', rows, 'aux', aux, 'kind', kind, ...
                'keys', {keys}, 'instead', instead, 'unsupported', unsupported, ...
                'step', struct('method_id', id, 'params', settings));
        end
    end

    methods (Static)
        function out = materialize_result(res, pkey, p)
            pkey = char(pkey);
            if any(strcmp(pkey, {"selected_indices", "mask", "support"}))
                if isfield(res, "mask")
                    out = double(reshape(res.mask, 1, []));
                    return;
                end
                if isfield(res, "support")
                    out = double(reshape(res.support, 1, []));
                    return;
                end
                if isfield(res, "selected_indices")
                    sel = double(res.selected_indices(:));
                    mask = zeros(1, p);
                    valid = sel(sel > 0 & sel <= p);
                    if ~isempty(valid)
                        mask(valid) = 1.0;
                    end
                    out = mask;
                    return;
                end
                out = zeros(1, p);
                return;
            end
            if strcmp(pkey, "decision_scores") && isfield(res, "decision_scores")
                out = double(res.decision_scores);
                return;
            end
            if isfield(res, pkey)
                out = double(res.(pkey));
                return;
            end
            if isfield(res, "predictions")
                out = double(res.predictions);
                return;
            end
            if isfield(res, "selected_indices")
                sel = double(res.selected_indices(:));
                mask = zeros(1, p);
                valid = sel(sel > 0 & sel <= p);
                if ~isempty(valid)
                    mask(valid) = 1.0;
                end
                out = mask;
                return;
            end
            error("n4m:missingField", ...
                  "method result has no field '%s'", pkey);
        end
    end
end
