function result = rank_scores(scores, present, method, higher_is_better)
% RANK_SCORES Rank candidates within comparable score blocks.
% Method codes: 0 average rank, 1 Elo, 2 Bradley-Terry, 3 pairwise TrueSkill,
% 4 Weng-Lin Bradley-Terry. Other method options use native defaults.
if nargin < 3, method = 0; end
if nargin < 4, higher_is_better = false; end
if ~isnumeric(scores) || ~isreal(scores) || issparse(scores) || isempty(scores) || ~ismatrix(scores)
    error('n4m:ranking', 'scores must be a nonempty real numeric matrix');
end
if ~(isnumeric(present) || islogical(present)) || ~isreal(present) || ...
        issparse(present) || ~isequal(size(present), size(scores)) || ~all(present(:) == 0 | present(:) == 1)
    error('n4m:ranking', 'present must be a matching zero-or-one matrix');
end
if ~isnumeric(method) || ~isreal(method) || ~isscalar(method) || ~any(method == 0:4) || ...
        ~islogical(higher_is_better) || ~isscalar(higher_is_better)
    error('n4m:ranking', 'Invalid ranking method or score direction');
end
[candidates, summary] = n4m.n4m_ranking_mex(double(scores), uint8(reshape(present.', [], 1)), ...
    double(method), higher_is_better);
result.candidates = candidates.';
result.candidate_fields = {'score','posterior_sd','mean_rank','observations','matches', ...
    'connected_component','wins','ties','losses','global_rank'};
result.summary = summary;
result.summary_fields = {'blocks','complete_blocks','pair_count','components','friedman_statistic', ...
    'friedman_degrees_of_freedom','converged','iterations','friedman_p_value'};
end
