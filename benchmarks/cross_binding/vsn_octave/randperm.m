% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function out = randperm(varargin)
    out = builtin("randperm", varargin{:});
    vsn_log_draw("randperm", out, varargin{:});
end
