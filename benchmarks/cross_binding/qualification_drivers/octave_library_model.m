% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function made = octave_library_model()
% OCTAVE_LIBRARY_MODEL The controller of a stock reference that predicts: see octave_library_operator.
made = nirs4all.controller('fit', @(x, y, params) octave_library_operator('fit', x, y, params), ...
                           'predict', @(state, x) octave_library_operator('apply', state, x), 'multi_output', true);
end
