%% GLM Encoding Model — Unified Multi-Monkey Script
%  Fits Poisson GLM encoding models with cross-validation.
%
%  Model inputs depend on the task (see Extended Data Table 4):
%    Freeform grasp (Pop, Tot):
%      JA (24), JV (24), EMG (all available), JA_PCA (n_emg PCs), JV_PCA (n_emg PCs)
%      → No EMG channel selection; all channels in the session are used.
%      → Number of kinematic PCs matched to the number of EMG channels.
%    Center-out wrist (Greyson):
%      JA (2), JV (2), EMG_PCA (2)
%    Center-out reach (Arthur_CO):
%      JA (2), JV (2), EMG_PCA (2)
%      → Common EMG channels across sessions are identified first.
%      → Number of EMG PCs matched to the number of kinematic features.
%
%  Requirements: Unit_Modulation_Check.m, pseudoR2.m, compute_vaf.m
%  Output: saves results_all to <monkey>_encoding.mat

clearvars -except monkey; clc; close all;   % keeps monkey when set by a figure driver

%% ============================  Configuration  ===========================

if ~exist('monkey', 'var'), monkey = "Arthur_CO"; end   % OPTIONS: "Pop", "Tot", "Arthur_CO", "Greyson" (set by the figure drivers)

cfg = get_monkey_config(monkey);

% GLM parameters
thr_fr           = 1;          % minimum firing rate (Hz)
unit_num         = 30;         % max modulated units to retain
n_folds          = 4;          % cross-validation folds
glm_distribution = 'poisson';

metric = @(y, yhat, mu) pseudoR2(y', yhat', mu);
VAF    = @(y, yhat) compute_vaf(y, yhat);

%% ============  EMG Channel Selection (CO tasks only)  ===================
%  Freeform (Pop, Tot): skip — use all EMG channels present in each session.
%  CO tasks (Arthur_CO, Greyson): find common EMG channels across sessions.

common_emgs = [];   % empty means "use all" (freeform case)

if ismember(cfg.task, {'wrist_co', 'reach_co'})
    emg_names_all = cell(length(cfg.sessions), 1);
    for s_idx = 1:length(cfg.sessions)
        data = importdata(build_data_path(cfg, s_idx));
        assert(isfield(data, 'EMG_names'), 'Session %s: missing EMG_names.', cfg.sessions{s_idx});
        emg_names_all{s_idx} = data.EMG_names(:);
    end

    common_emgs = emg_names_all{1};
    for s_idx = 2:length(cfg.sessions)
        common_emgs = intersect(common_emgs, emg_names_all{s_idx}, 'stable');
    end

    if ~isempty(cfg.emg_exclude)
        common_emgs = setdiff(common_emgs, cfg.emg_exclude, 'stable');
    end

    fprintf('Common EMG channels (%d): %s\n', numel(common_emgs), strjoin(common_emgs', ', '));
end

%% =======================  Main Analysis Loop  ===========================

results_all = struct();

for s_idx = 1:length(cfg.sessions)
    fprintf('\n--- Session %d/%d: %s ---\n', s_idx, length(cfg.sessions), cfg.sessions{s_idx});
    data = importdata(build_data_path(cfg, s_idx));

    % --- EMG channel restriction (CO tasks only) ---
    if ~isempty(common_emgs)
        [found, idx_keep] = ismember(common_emgs, data.EMG_names);
        assert(all(found), 'Session %s: missing expected EMG channels.', cfg.sessions{s_idx});
        data.EMG       = data.EMG(:, idx_keep);
        data.EMG_names = common_emgs;
    end

    fprintf('  EMG channels this session: %d\n', size(data.EMG, 2));

    % --- Unit selection ---
    bin_size = data.time_frame(2) - data.time_frame(1);
    T        = size(data.spike_counts, 1) * bin_size;
    fr       = sum(data.smoothed_spike_counts) / T;
    valid    = fr >= thr_fr;

    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid);
    data.unit_names            = data.unit_names(valid);

    n_keep       = min(unit_num, sum(valid));
    mod_unit_idx = Unit_Modulation_Check(data, n_keep, 'Perc');
    mod_neu      = data.smoothed_spike_counts(:, mod_unit_idx);

    % --- Apply temporal lags ---
    [data, mod_neu] = apply_lags(data, mod_neu, cfg.lag_bins);

    % --- Build covariate struct based on task type ---
    X = build_covariates(data, cfg.task);

    input_keys = fieldnames(X)';
    n_units    = size(mod_neu, 2);

    fprintf('  Task: %s | Models: %s\n', cfg.task, strjoin(input_keys, ', '));
    for k = input_keys
        fprintf('    %-10s  %d features\n', k{1}, size(X.(k{1}), 2));
    end

    % --- Pre-allocate results ---
    results = struct();
    for k = input_keys
        key = k{1};
        results.(key).pR2 = zeros(n_folds, n_units);
        results.(key).VAF = zeros(n_folds, n_units);
    end

    % --- Cross-validated GLM fitting ---
    cv = cvpartition(size(mod_neu, 1), 'KFold', n_folds);

    for fold = 1:n_folds
        tr = training(cv, fold);
        te = test(cv, fold);

        for k = input_keys
            key = k{1};
            Xtr = X.(key)(tr, :);
            Xte = X.(key)(te, :);

            for u = 1:n_units
                mdl  = fitglm(Xtr, mod_neu(tr, u), 'distribution', glm_distribution);
                b    = mdl.Coefficients.Estimate;
                yhat = exp([ones(sum(te), 1), Xte] * b);

                results.(key).pR2(fold, u) = metric(mod_neu(te, u), yhat, mean(mod_neu(te, u)));
                results.(key).VAF(fold, u) = VAF(mod_neu(te, u), yhat);
            end
        end
    end

    results_all(s_idx).results = results;
    results_all(s_idx).session = cfg.sessions{s_idx};
end

%% ===========================  Save Results  =============================

save_file = fullfile(paths_config('output'), [char(monkey) '_encoding.mat']);   % read by plot_scatter_all.m
fprintf('\nSaving to %s\n', save_file);
save(save_file, 'results_all', 'cfg');

%% =====================  Figure: Scatter pR² Comparison  =================

mark_size = 6;
label_fs  = 14;
tick_fs   = 14;
min_pl    = 0;
max_pl    = 0.7;

% Define scatter pairs based on task
switch cfg.task
    case 'freeform'
        scatter_pairs = {
            'EMG',    'JA_PCA', 'EMG pR^2',    'JA PCs pR^2';
            'EMG',    'JV_PCA', 'EMG pR^2',    'JV PCs pR^2';
            'JV_PCA', 'JA_PCA', 'JV PCs pR^2', 'JA PCs pR^2';
        };
    case {'wrist_co', 'reach_co'}
        scatter_pairs = {
            'JV',      'JA',      'Velocity pR^2',  'Position pR^2';
            'EMG_PCA', 'JA',      'EMG PCs pR^2',   'Position pR^2';
            'EMG_PCA', 'JV',      'EMG PCs pR^2',   'Velocity pR^2';
        };
end

session_colors = lines(length(results_all));

fig2 = figure('units', 'centimeters', 'Position', [1 1 36 18]);

for p = 1:size(scatter_pairs, 1)
    ax = subplot(1, 3, p); hold on;
    axis equal;
    xlim([min_pl max_pl]); ylim([min_pl max_pl]);

    medi = refline([1 0]);
    medi.Color = [.7 .7 .7]; medi.LineStyle = '--'; medi.LineWidth = 1.5;

    set(ax, 'box', 'off', 'TickDir', 'out', 'TickLength', [0.025 0.025], ...
        'LineWidth', 1, 'FontSize', tick_fs);
    xticks([0 0.3 0.6]); yticks([0 0.3 0.6]);

    for s_idx = 1:length(results_all)
        R   = results_all(s_idx).results;
        x_k = scatter_pairs{p, 1};
        y_k = scatter_pairs{p, 2};

        plot(mean(R.(x_k).pR2, 1), mean(R.(y_k).pR2, 1), 'o', ...
            'MarkerEdgeColor', session_colors(s_idx,:), ...
            'MarkerFaceColor', session_colors(s_idx,:), ...
            'MarkerSize', mark_size);
    end

    xlabel(scatter_pairs{p, 3}, 'FontSize', label_fs);
    ylabel(scatter_pairs{p, 4}, 'FontSize', label_fs);
end

saveas(fig2, [char(monkey) '_scatter_pR2.pdf']);

%% =====================  Statistical Tests  ==============================

input_keys_all = fieldnames(results_all(1).results)';
n_models = numel(input_keys_all);

fprintf('\n=== Pairwise statistical comparisons ===\n');
for i = 1:n_models
    for j = (i+1):n_models
        k1 = input_keys_all{i};
        k2 = input_keys_all{j};

        vals1 = []; vals2 = [];
        for s_idx = 1:length(results_all)
            R = results_all(s_idx).results;
            vals1 = [vals1, mean(R.(k1).pR2, 1)];
            vals2 = [vals2, mean(R.(k2).pR2, 1)];
        end

        if adtest(vals1') || adtest(vals2')
            [p, ~] = signrank(vals1', vals2');
            test_name = 'Wilcoxon';
        else
            [~, p] = ttest(vals1', vals2');
            test_name = 't-test';
        end
        fprintf('  %-10s vs %-10s : %s, p = %.4e (%s)\n', ...
            k1, k2, test_name, p, sig_label(p));
    end
end

%% ==========================  Local Functions  ===========================

function cfg = get_monkey_config(monkey)
% GET_MONKEY_CONFIG  Return paths, sessions, lags, task type, EMG exclusions.
    cfg.monkey      = monkey;
    cfg.emg_exclude = {};

    switch monkey
        case "Pop"
            cfg.base_path = paths_config('Pop');
            cfg.sessions  = {'20211108','20210814','20211105','20210712'};
            cfg.lag_bins  = struct('JA', 6, 'JV', 2, 'EMG', 0);
            cfg.task      = 'freeform';
            cfg.path_fmt  = 'pop';

        case "Tot"
            cfg.base_path = paths_config('Tot');
            cfg.sessions  = {'20240117','20240118','20240119'};
            cfg.lag_bins  = struct('JA', 11, 'JV', 8, 'EMG', 3);
            cfg.task      = 'freeform';
            cfg.path_fmt  = 'tot';

        case "Arthur_CO"
            cfg.base_path = paths_config('Arthur_CO');
            cfg.sessions  = {'053','058','068','076'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 0, 'EMG', 0);
            cfg.task      = 'reach_co';
            cfg.path_fmt  = 'arthur_co';

        case "Greyson"
            cfg.base_path = paths_config('Greyson');
            cfg.sessions  = {'20191216','20191217','20191218'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 1, 'EMG', 0);
            cfg.task      = 'wrist_co';
            cfg.path_fmt  = 'greyson';
            cfg.emg_exclude = {'EMG_1DI', 'EMG_APB', 'EMG_FPB'};

        otherwise
            error('Unknown monkey: %s. Options: "Pop","Tot","Arthur_CO","Greyson".', monkey);
    end
end

function data_path = build_data_path(cfg, s_idx)
% BUILD_DATA_PATH  Construct full .mat path from config and session index.
    session = cfg.sessions{s_idx};
    switch cfg.path_fmt
        case 'pop'
            data_path = fullfile(cfg.base_path, [session '_Pop_FR_001-s_proc.mat']);
        case 'tot'
            data_path = fullfile(cfg.base_path, ...
                ['Tot_' session '_FR_001'], ['Tot_' session '_FR_001_proc.mat']);
        case 'arthur_co'
            data_path = fullfile(cfg.base_path, session, ...
                ['arthur_robot' session '_s_proc.mat']);
        case 'greyson'
            data_path = fullfile(cfg.base_path, session, ...
                [session '_Greyson_WM_001_s_proc.mat']);
    end
end

function X = build_covariates(data, task)
% BUILD_COVARIATES  Create the covariate struct appropriate for the task.
%
%   Freeform grasp:   JA(24), JV(24), EMG(all), JA_PCA(n_emg), JV_PCA(n_emg)
%     → All EMG channels in the session are used directly.
%     → PCs of kinematics are truncated to match the number of EMG channels.
%   Center-out wrist/reach: JA(2), JV(2), EMG_PCA(2)
%     → PCs of EMG are truncated to match the number of kinematic features.

    switch task
        case 'freeform'
            n_emg = size(data.EMG, 2);

            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.EMG = data.EMG;

            [~, score_ja] = pca(zscore(data.joint_angles));
            X.JA_PCA = score_ja(:, 1:n_emg);

            [~, score_jv] = pca(zscore(data.joint_velocity_filt));
            X.JV_PCA = score_jv(:, 1:n_emg);

            fprintf('    Freeform: %d EMG channels → JA_PCA & JV_PCA = %d PCs\n', n_emg, n_emg);

        case {'wrist_co', 'reach_co'}
            n_kin = size(data.joint_angles, 2);

            X.JA = data.joint_angles;
            X.JV = data.joint_velocity_filt;

            [~, score_emg] = pca(data.EMG);
            X.EMG_PCA = score_emg(:, 1:n_kin);

            fprintf('    CO: %d kinematic features → EMG_PCA = %d PCs\n', n_kin, n_kin);
    end
end

function [data, mod_neu] = apply_lags(data, mod_neu, lag_bins)
% APPLY_LAGS  Trim signals to account for temporal offsets.
%   A lag of N bins means the covariate leads the neural response by N bins.
%   We remove the first N-1 rows from the covariate (leading edge) and
%   the last N-1 rows from neural data (trailing edge), then equalise.

    % Trim leading samples from covariates
    if lag_bins.JA > 0
        data.joint_angles(1:lag_bins.JA-1, :) = [];
    end
    if lag_bins.JV > 0
        data.joint_velocity_filt(1:lag_bins.JV-1, :) = [];
    end
    if lag_bins.EMG > 0
        data.EMG(1:lag_bins.EMG-1, :) = [];
    end

    % Trim trailing samples from neural data (largest lag determines trim)
    max_lag = max([lag_bins.JA, lag_bins.JV, lag_bins.EMG]);
    if max_lag > 0
        n_trim = max_lag - 1;
        mod_neu(end-n_trim+1:end, :) = [];
        data.smoothed_spike_counts(end-n_trim+1:end, :) = [];
    end

    % Equalise all signal lengths to the shortest (neural data)
    n_target = size(data.smoothed_spike_counts, 1);
    fields_to_trim = {'joint_velocity_filt', 'EMG', 'joint_angles'};
    for f = fields_to_trim
        fld = f{1};
        n_excess = size(data.(fld), 1) - n_target;
        if n_excess > 0
            data.(fld)(end-n_excess+1:end, :) = [];
        end
    end

    % Verify alignment
    assert(size(data.joint_angles, 1)       == n_target, 'JA length mismatch');
    assert(size(data.joint_velocity_filt, 1) == n_target, 'JV length mismatch');
    assert(size(data.EMG, 1)                == n_target, 'EMG length mismatch');
    assert(size(mod_neu, 1)                 == n_target, 'mod_neu length mismatch');
end

function lbl = sig_label(p)
    if p < 0.001,     lbl = '***';
    elseif p < 0.01,  lbl = '**';
    elseif p < 0.05,  lbl = '*';
    else,              lbl = 'n.s.';
    end
end
