function out = paths_config(name)
% PATHS_CONFIG  Data and output folders, read from paths.txt in the repository root.
%   cfg = paths_config()       struct with every entry of paths.txt
%   f   = paths_config(name)   one folder as a character vector, e.g. paths_config('Pop')
%
%   Relative folders are taken relative to the repository root. The output
%   folder is created when it is requested and does not exist yet.

root = fileparts(mfilename('fullpath'));
txt  = regexp(fileread(fullfile(root, 'paths.txt')), '\r?\n', 'split');
txt{1} = regexprep(txt{1}, '^[^#\w]+', '');   % drop a byte-order mark added by some editors

cfg = struct();
for i = 1:numel(txt)
    s = strtrim(txt{i});
    if isempty(s) || s(1) == '#', continue; end
    k = find(s == '=', 1);
    if isempty(k), error('paths.txt: cannot read the line "%s".', s); end
    key = strtrim(s(1:k-1));
    val = strtrim(s(k+1:end));
    if ~isempty(val) && ~is_absolute(val), val = fullfile(root, val); end
    cfg.(key) = val;
end

if nargin == 0, out = cfg; return; end
name = char(name);
if ~isfield(cfg, name) || isempty(cfg.(name))
    error('Set "%s" in %s.', name, fullfile(root, 'paths.txt'));
end
out = cfg.(name);
if strcmp(name, 'output') && ~isfolder(out), mkdir(out); end
end

function tf = is_absolute(p)
% Starts with / or \ (Unix, UNC) or with a drive letter (C:).
tf = any(p(1) == '/\') || (numel(p) > 1 && p(2) == ':');
end
