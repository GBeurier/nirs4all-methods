% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function result = fit_transform(method_id, X, query, params, Y, aux)
    %FIT_TRANSFORM Fit a Methods transformer on X and apply it to query rows.
    %   PARAMS selects the method options. Y and AUX carry optional fit inputs.
    if nargin < 4, params = struct(); end
    if nargin < 5, Y = []; end
    if nargin < 6, aux = struct(); end
    result = n4m.n4m_procedure_mex(method_id, X, params, Y, 'fit_transform', aux, query);
end
