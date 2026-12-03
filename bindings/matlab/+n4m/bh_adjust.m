function adjusted = bh_adjust(p_values)
% Apply the Benjamini-Hochberg adjustment to one nonempty family of p-values.
% The output preserves input order and orientation. Inputs are in [0, 1].
% Nonzero subnormal p-values are outside the supported numeric domain.
if ~isnumeric(p_values)
    error('n4m:diagnostic_statistics', 'Expected a numeric p-value vector');
end
adjusted = n4m.n4m_diagnostic_statistics_mex('bh', double(p_values));
end
