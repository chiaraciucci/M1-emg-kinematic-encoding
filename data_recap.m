%% DATA_RECAP  Recap of the data used in the M1 encoding analyses
% -------------------------------------------------------------------------
% Produces, for every monkey / session that feeds the GLM encoding pipeline,
% a per-session summary of:
%   - task type
%   - bin size and number of bins
%   - DURATION of the analysed segment (s and min)
%   - number of EMG channels used
%   - number of recorded units, units >= 1 Hz, and units actually used (<=30)
%   - number of MOVEMENTS / trials  (center-out & random-target tasks only)
%
% It then prints a per-monkey aggregate (n sessions, total/mean duration,
% total/mean trials) and writes everything to CSV.
%
% The session lists, paths, bin/unit conventions and the duration formula
% (T = n_bins * bin_size) are taken directly from:
%   Codes_to_share/Encoding_analysis/glm_encoding_all_monkeys.m
%   Codes_to_share/Encoding_analysis/glm_encoding_chewie_mihili.m
%
% >>> EDIT the base_path of each monkey in get_recap_config() to match your
%     machine (the shared scripts use abbreviated "C:\Users\..\" paths).
%
% Movement counts for CO/RT are read from the trial information if it is
% present in the _proc.mat (xds-style fields). If it is NOT stored there,
% the script says so and leaves the count as NaN — see count_movements().
% Freeform grasp (Pop, Tot) is continuous and has no discrete trials, so its
% movement count is intentionally left as N/A (per your note: movements only
% for center-out / random-target).
% -------------------------------------------------------------------------

clear; clc;

thr_fr   = 1;    % Hz  (same threshold used by the encoders)
unit_num = 30;   % max units retained per session

cfgs = get_recap_config();

rows = {};   % accumulate result rows

for m = 1:numel(cfgs)
    cfg = cfgs(m);
    for s_idx = 1:numel(cfg.sessions)

        session = cfg.sessions{s_idx};
        fpath   = build_data_path(cfg, s_idx);

        fprintf('[%s] session %d/%d: %s\n', cfg.monkey, s_idx, numel(cfg.sessions), session);

        if exist(fpath, 'file') ~= 2
            warning('  file not found: %s  (skipped)', fpath);
            rows(end+1,:) = pack_row(cfg, session, nan, nan, nan, nan, nan, nan, nan, nan, nan, 'FILE NOT FOUND'); %#ok<AGROW>
            continue;
        end

        try
            data = importdata(fpath);
        catch ME
            warning('  could not load (%s)  (skipped)', ME.message);
            rows(end+1,:) = pack_row(cfg, session, nan, nan, nan, nan, nan, nan, nan, nan, nan, 'LOAD ERROR'); %#ok<AGROW>
            continue;
        end

        % ---- timing / duration -----------------------------------------
        bin_size = data.time_frame(2) - data.time_frame(1);
        n_bins   = size(data.spike_counts, 1);
        dur_s    = n_bins * bin_size;
        dur_min  = dur_s / 60;

        % ---- EMG channels ----------------------------------------------
        if isfield(data, 'EMG') && ~isempty(data.EMG)
            n_emg = size(data.EMG, 2);
        else
            n_emg = 0;
        end

        % ---- units ------------------------------------------------------
        n_units_tot = size(data.smoothed_spike_counts, 2);
        fr          = sum(data.smoothed_spike_counts) / dur_s;
        n_units_1hz = sum(fr >= thr_fr);
        n_units_use = min(unit_num, n_units_1hz);

        % ---- movements / trials (CO & RT only) -------------------------
        if ismember(cfg.task, {'reach_co', 'wrist_co', 'random_target'})
            [n_mov, n_mov_ok, mov_note] = count_movements(data);
        else
            n_mov = NaN; n_mov_ok = NaN; mov_note = 'N/A (continuous, no trials)';
        end

        rows(end+1,:) = pack_row(cfg, session, bin_size, n_bins, dur_s, dur_min, ...
            n_emg, n_units_tot, n_units_1hz, n_units_use, n_mov, mov_note); %#ok<AGROW>
        rows{end, 12} = n_mov_ok;   % keep successful-trial count too

        fprintf('   dur = %6.1f s (%5.2f min) | EMG = %2d | units: %d rec / %d>=1Hz / %d used | mov = %s\n', ...
            dur_s, dur_min, n_emg, n_units_tot, n_units_1hz, n_units_use, num2str(n_mov));
    end
end

%% ----------------------- Build table ------------------------------------
varNames = {'Monkey','Task','Session','BinSize_s','N_bins', ...
            'Duration_s','Duration_min','N_EMG_ch','N_units_rec', ...
            'N_units_1Hz','N_units_used','N_movements','Movements_note','N_movements_success'};

T = cell2table(rows(:, [1 2 3 4 5 6 7 8 9 10 11 13 14 12]), 'VariableNames', varNames);

disp(' ');
disp('================  PER-SESSION RECAP  ================');
disp(T);

%% ----------------------- Per-monkey aggregate ---------------------------
disp('================  PER-MONKEY AGGREGATE  ================');
[G, gMonkey] = findgroups(T.Monkey);
agg = table();
agg.Monkey        = gMonkey;
agg.N_sessions    = splitapply(@numel,             T.Duration_s, G);
agg.TotDur_min    = splitapply(@(x) sum(x,'omitnan'),  T.Duration_min, G);
agg.MeanDur_min   = splitapply(@(x) mean(x,'omitnan'), T.Duration_min, G);
agg.TotMovements  = splitapply(@(x) sum(x,'omitnan'),  T.N_movements,  G);
agg.MeanMovements = splitapply(@(x) mean(x,'omitnan'), T.N_movements,  G);
disp(agg);

%% ----------------------- Save -------------------------------------------
out_dir = fullfile(pwd, 'data_recap_output');
if ~exist(out_dir, 'dir'); mkdir(out_dir); end
writetable(T,   fullfile(out_dir, 'data_recap_per_session.csv'));
writetable(agg, fullfile(out_dir, 'data_recap_per_monkey.csv'));
fprintf('\nSaved:\n  %s\n  %s\n', ...
    fullfile(out_dir, 'data_recap_per_session.csv'), ...
    fullfile(out_dir, 'data_recap_per_monkey.csv'));

%% =====================  Local functions  ================================

function cfgs = get_recap_config()
% Mirrors the session lists / path formats of the encoding scripts.
% >>> Update base_path to the real folders on your machine.

    c = struct('monkey',{},'task',{},'path_fmt',{},'base_path',{},'sessions',{});

    % ---- Freeform grasp (movements = N/A) ------------------------------
    c(end+1) = mk("Pop","freeform","pop", ...
        "C:\Users\ciucci.chiara\Downloads\Pop", ...
        {'20211108','20210814','20211105','20210712'});

    c(end+1) = mk("Tot","freeform","tot", ...
        "C:\Users\ciucci.chiara\Downloads\Server_data", ...
        {'20240117','20240118','20240119'});

    % ---- Center-out reach (Arthur robot) -------------------------------
    c(end+1) = mk("Arthur_CO","reach_co","arthur_co", ...
        "C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO", ...
        {'053','058','068','076'});

    % ---- Center-out wrist (Greyson) ------------------------------------
    c(end+1) = mk("Greyson","wrist_co","greyson", ...
        "C:\Users\ciucci.chiara\Downloads\Greyson", ...
        {'20191216','20191217','20191218'});

    % ---- Center-out reach (Chewie, xds) --------------------------------
    c(end+1) = mk("Chewie","reach_co","fullname", ...
        "C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant'Anna\UNIPI\Master Thesis\Data\Chewie", ...
        {'Chewie_CO_VR_2016-10-06_proc.mat', ...
         'Chewie_CO_VR_2016-09-12_proc.mat', ...
         'Chewie_CO_VR_2016-09-14_proc.mat', ...
         'Chewie_CO_VR_2016-09-29_proc.mat'});

    % ---- Random target (Arthur robot RT) -------------------------------
    c(end+1) = mk("Arthur_RT","random_target","arthur_rt", ...
        "C:\Users\ciucci.chiara\Downloads\Arthur_proc", ...
        {'113','110','111','112'});

    % ---- Random target / random walk (Mihili, xds) ---------------------
    c(end+1) = mk("Mihili","random_target","fullname", ...
        "C:\Users\ciucci.chiara\Downloads\Mihili_random_walk_task\Mihili_random_walk_task", ...
        {'Mihili_M1_RT_FF_BL_02242014_001_proc.mat', ...
         'Mihili_M1_RT_FF_BL_02222014_001_proc.mat', ...
         'Mihili_M1_RT_FF_BL_01282014_001_proc.mat'});

    cfgs = c;
end

function s = mk(monkey, task, path_fmt, base_path, sessions)
    s.monkey = char(monkey); s.task = char(task);
    s.path_fmt = char(path_fmt); s.base_path = char(base_path);
    s.sessions = sessions;
end

function data_path = build_data_path(cfg, s_idx)
% Same filename conventions as the encoding scripts.
    session = cfg.sessions{s_idx};
    switch cfg.path_fmt
        case 'pop'
            data_path = fullfile(cfg.base_path, [session '_Pop_FR_001-s_proc.mat']);
        case 'tot'
            data_path = fullfile(cfg.base_path, ['Tot_' session '_FR_001'], ...
                                 ['Tot_' session '_FR_001_proc.mat']);
        case 'arthur_co'
            data_path = fullfile(cfg.base_path, session, ...
                                 ['arthur_robot' session '_s_proc.mat']);
        case 'arthur_rt'
            data_path = fullfile(cfg.base_path, session, ...
                                 ['arthur_robot' session '_s2_reorg_proc.mat']);
        case 'greyson'
            data_path = fullfile(cfg.base_path, session, ...
                                 [session '_Greyson_WM_001_s_proc.mat']);
        case 'fullname'                     % session IS the filename
            data_path = fullfile(cfg.base_path, session);
        otherwise
            error('Unknown path_fmt: %s', cfg.path_fmt);
    end
end

function [n_total, n_success, note] = count_movements(data)
% Count trials/movements for CO / RT sessions from whatever trial
% information is stored in the _proc struct. Handles the common
% Miller-lab xds field names, at top level or nested under .xds / .meta.
% Successful trials are those with result 'R'.

    n_total = NaN; n_success = NaN; note = 'no trial info in _proc';

    src = data;
    if isfield(data,'xds')  && isstruct(data.xds),  src = data.xds;  end

    % --- trial_info_table (a table with a 'result' column) --------------
    if isfield(src,'trial_info_table') && istable(src.trial_info_table)
        tab = src.trial_info_table;
        n_total = height(tab);
        note = 'from trial_info_table';
        vn = tab.Properties.VariableNames;
        if any(strcmpi(vn,'result'))
            n_success = count_R(tab.(vn{find(strcmpi(vn,'result'),1)}));
        end
        return;
    end

    % --- trial_result vector/cell  (+ optional trial_start_time) --------
    if isfield(src,'trial_result')
        r = src.trial_result;
        n_total   = numel(r);
        n_success = count_R(r);
        note = 'from trial_result';
        return;
    end

    % --- only start times available -------------------------------------
    for f = {'trial_start_time','trial_start_times','trialStart','tgt_on_time'}
        if isfield(src, f{1})
            n_total = numel(src.(f{1}));
            note = ['from ' f{1} ' (count only)'];
            return;
        end
    end
end

function n = count_R(r)
% Count entries whose result code is 'R' (reward/success).
% Accepts cell array of chars/strings, char matrix, string array, or categorical.
    if iscell(r)
        n = sum(cellfun(@(x) startsWith(upper(string(x)),"R"), r));
    elseif ischar(r)
        n = sum(upper(r(:,1)) == 'R');
    else   % string array / categorical / numeric-coded
        n = sum(startsWith(upper(string(r)), "R"));
    end
end

function row = pack_row(cfg, session, bin_size, n_bins, dur_s, dur_min, ...
                        n_emg, n_units_tot, n_units_1hz, n_units_use, n_mov, note)
% Column order: 1 monkey 2 task 3 session 4 bin 5 nbins 6 dur_s 7 dur_min
% 8 n_emg 9 units_tot 10 units_1hz 11 units_use 12 n_mov_success(placeholder)
% 13 n_mov 14 note
    row = {cfg.monkey, cfg.task, char(string(session)), bin_size, n_bins, ...
           dur_s, dur_min, n_emg, n_units_tot, n_units_1hz, n_units_use, ...
           NaN, n_mov, note};
end
