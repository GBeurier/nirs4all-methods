% SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
function vsn_log_draw(kind, values, varargin)
    global vsn_draw_file;
    if isempty(vsn_draw_file)
        return;
    end
    % randi is an Octave m-file that calls rand internally. Keep one
    % semantic record at the source call site.
    frames = dbstack();
    if any(strcmp({frames(3:end).name}, "randi"))
        return;
    end
    fprintf(vsn_draw_file, "%s", kind);
    for k = 1:numel(varargin)
        fprintf(vsn_draw_file, " %s", mat2str(varargin{k}));
    end
    fprintf(vsn_draw_file, ":");
    fprintf(vsn_draw_file, " %.17g", values(:));
    fprintf(vsn_draw_file, "\n");
end
