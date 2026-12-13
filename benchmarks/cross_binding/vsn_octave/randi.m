% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function out = randi(varargin)
    global vsn_original_randi;
    out = vsn_original_randi(varargin{:});
    vsn_log_draw("randi", out, varargin{:});
end
