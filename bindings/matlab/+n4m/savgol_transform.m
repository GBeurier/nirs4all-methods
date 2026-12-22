function Xout = savgol_transform(X, varargin)
% n4m.savgol_transform  Apply Savitzky-Golay filtering row-wise.
%
%   XOUT = n4m.savgol_transform(X, 'window_length', 11, 'polyorder', 3)
%
% Omitted options use the native defaults.

opts = parse_options(varargin{:});
Xout = n4m.n4m_preprocess_mex( ...
    'savgol', double(X), int32(opts.window_length), int32(opts.polyorder), ...
    int32(opts.deriv), double(opts.delta), opts.mode, double(opts.cval));
end

function opts = parse_options(varargin)
opts = struct( ...
    'window_length', [], ...
    'polyorder', [], ...
    'deriv', [], ...
    'delta', [], ...
    'mode', [], ...
    'cval', []);
if mod(numel(varargin), 2) ~= 0
    error('n4m:nargin', 'Options must be name/value pairs');
end
for idx = 1:2:numel(varargin)
    name = char(varargin{idx});
    if strcmp(name, 'window')
        name = 'window_length';
    end
    opts.(name) = varargin{idx + 1};
end
if isstring(opts.mode)
    opts.mode = char(opts.mode);
end
end
