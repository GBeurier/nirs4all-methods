% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function [model, block] = sdk_fit(recipe, X, Y, varargin)
% SDK_FIT Train a recipe on all the rows with nirs4all.run of the Core package.
%
%   MODEL = SDK_FIT(RECIPE, X, Y, OPTIONS...) takes the options of nirs4all.dataset. The rows are r1, r2...
%   The final model is the measurement. A run also needs one fold, which holds out the first row.
%   [~, BLOCK] = SDK_FIT(...) runs a recipe of steps without a model, and gives the block of its last step.
ids = arrayfun(@(row) sprintf('r%d', row), 1:size(X, 1), 'UniformOutput', false);
beside = {'sample_ids', ids};
if nargout < 2
  fold = struct('fold_id', 'fold0', 'train_sample_ids', {ids(2:end)}, 'validation_sample_ids', {ids(1)});
  beside = [beside, {'folds', {fold}}];
end
model = nirs4all.run(recipe, nirs4all.dataset(X, Y, beside{:}, varargin{:}), 'save_artifacts', false, 'save_charts', false);
if nargout > 1, block = model.blocks{end}; end
end
