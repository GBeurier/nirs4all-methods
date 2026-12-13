% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
% Headless substitute for the reference's GUI progress indicator.
% Octave's unmodified close([]) accepts this empty graphics handle.
function handle = waitbar(varargin)
    handle = [];
end
