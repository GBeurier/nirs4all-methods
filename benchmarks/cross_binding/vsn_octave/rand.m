% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function varargout = rand(varargin)
    if nargout == 0
        builtin("rand", varargin{:});
    else
        varargout{1} = builtin("rand", varargin{:});
        vsn_log_draw("rand", varargout{1}, varargin{:});
    end
end
