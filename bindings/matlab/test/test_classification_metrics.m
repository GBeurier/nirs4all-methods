% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function test_classification_metrics()
% Compare the public MATLAB/Octave procedure to a host confusion table.
method = 'diagnostics.classification_metrics';
top = 2^53 - 1;
truth = [3; 10; 3; 3; top; 3; 10; 3; 10; 3];
predicted = [3; 10; 3; 10; 10; 7; 10; 3; 3; 3];
labels = unique([truth; predicted]);
assert(isequal(labels, [3; 7; 10; top]));
[~, truth_index] = ismember(truth, labels);
[~, predicted_index] = ismember(predicted, labels);
counts = accumarray([truth_index, predicted_index], 1, [4, 4]);
support = sum(counts, 2);
predicted_count = sum(counts, 1)';
assert(isequal(support, [6; 0; 3; 1]));
assert(isequal(predicted_count, [5; 1; 4; 0]));
recall = diag(counts) ./ max(support, 1);
n = numel(truth);
agreement = trace(counts) / n;
chance = sum(support .* predicted_count) / n^2;
kappa = (agreement - chance) / (1 - chance);
mcc = (agreement - chance) / sqrt((1 - sum((support / n).^2)) * ...
    (1 - sum((predicted_count / n).^2)));

result = n4m.procedure(method, predicted, struct(), [], truth);
expected = [agreement, mean(recall(support > 0)), mean(recall), kappa, mcc];
actual = [result.accuracy, result.balanced_accuracy, result.recall_macro, ...
    result.cohen_kappa, result.matthews_corrcoef];
assert(numel(fieldnames(result)) == 17);
assert(all(abs(actual - expected) < 1e-14));
assert(result.balanced_accuracy > result.recall_macro);
assert(isnan(result.specificity_binary));
test_score_modes(method);

predicted(1) = 3.25;
try
    n4m.procedure(method, predicted, struct(), [], truth);
catch failure
    assert(~isempty(strfind(failure.message, 'class codes')), failure.message);
    return;
end
error('n4m_test:expectedRefusal', 'Continuous class code was accepted.');
end

function test_score_modes(method)
truth = [0; 1; 0; 1; 0; 1];
probabilities = [0; 0.5; 0.5; 1; 0.75; 0];
differences = bsxfun(@minus, probabilities(truth == 1), probabilities(truth == 0)');
expected_auc = mean((differences(:) > 0) + 0.5 * (differences(:) == 0));
observed = probabilities;
observed(truth == 0) = 1 - probabilities(truth == 0);
expected_loss = -mean(log(min(1 - eps, max(eps, observed))));

raw = struct('prediction_kind', 'binary_scores');
scores = n4m.procedure(method, 8 * probabilities - 3, raw, [], truth);
assert(isequal(fieldnames(scores), {'roc_auc'}));
assert(abs(scores.roc_auc - expected_auc) < 1e-14);
mode = struct('prediction_kind', 'probabilities');
scores = n4m.procedure(method, probabilities, mode, [], truth);
assert(abs(scores.roc_auc - expected_auc) < 1e-14);
assert(abs(scores.log_loss - expected_loss) < 1e-14);
undefined = n4m.procedure(method, probabilities, mode, [], zeros(size(truth)));
assert(isnumeric(undefined.roc_auc) && isscalar(undefined.roc_auc) && isnan(undefined.roc_auc));
assert(isfinite(undefined.log_loss));
end
