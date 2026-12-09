function run_script(script, monkey)
% RUN_SCRIPT  Run one analysis script for a figure driver.
%   run_script('Encoding_analysis/plot_scatter_all.m')
%   run_script('Encoding_analysis/glm_encoding_all_monkeys.m', "Pop")
%
%   The script runs in its own workspace, from the output folder of paths.txt,
%   so the figures it saves without a folder name are written there. MONKEY,
%   when given, replaces the default monkey set at the top of the script.
%   Everything the script prints is also written to <script>[_<monkey>].log in
%   the output folder (scripts that open their own diary write there instead).

root = fileparts(mfilename('fullpath'));
addpath(root, fullfile(root, 'Utils'));
[folder, name] = fileparts(fullfile(root, script));
addpath(folder);

label = name;
if nargin > 1, label = [name '_' char(monkey)]; end
outdir  = paths_config('output');
logfile = fullfile(outdir, [label '.log']);
if isfile(logfile), delete(logfile); end

here = cd(outdir);
diary(logfile);
fprintf('\n>> %s\n', label);
try
    if nargin > 1
        run_in_own_workspace(name, string(monkey));
    else
        run_in_own_workspace(name);
    end
catch err
    diary off; cd(here);
    rethrow(err);
end
diary off; cd(here);
end

function run_in_own_workspace(script_name, monkey) %#ok<INUSD> monkey is read by the script
% Only SCRIPT_NAME and (when given) MONKEY exist in this workspace when the
% script starts; the scripts clear everything else themselves.
eval(script_name);
end
