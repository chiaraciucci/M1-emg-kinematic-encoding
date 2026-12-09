%% Per-neuron model significance
%  Answers: "what proportion of neurons exhibited significant tuning / for
%  which did the fitted Poisson model produce significant outcomes?"
%
%  For EVERY unit above the firing-rate threshold (the whole recorded
%  population, not just the 30 selected) we fit the full Poisson GLM and test
%  it against an intercept-only model with a deviance (likelihood-ratio) test.
%  P-values are FDR-corrected across units. We report the fraction significant
%  per model and the union ("significant for at least one model").
%
%  Requirements: none beyond the Statistics & ML Toolbox (fitglm, devianceTest,
%                pca, zscore).
%  Run one monkey at a time via the `monkey` variable below.

clear; clc; close all;

%% ============================  Configuration  ===========================

monkey = "Tot";   % "Pop", "Tot", "Arthur_CO", "Greyson"
cfg = get_monkey_config(monkey);

thr_fr           = 1;        % minimum firing rate (Hz)
alpha_sig        = 0.05;     % significance level (FDR-corrected)
glm_distribution = 'poisson';

%% ============  EMG Channel Selection (CO tasks only)  ===================
common_emgs = [];
if ismember(cfg.task, {'wrist_co', 'reach_co'})
    emg_names_all = cell(length(cfg.sessions), 1);
    for s_idx = 1:length(cfg.sessions)
        data = importdata(build_data_path(cfg, s_idx));
        emg_names_all{s_idx} = data.EMG_names(:);
    end
    common_emgs = emg_names_all{1};
    for s_idx = 2:length(cfg.sessions)
        common_emgs = intersect(common_emgs, emg_names_all{s_idx}, 'stable');
    end
    if ~isempty(cfg.emg_exclude)
        common_emgs = setdiff(common_emgs, cfg.emg_exclude, 'stable');
    end
end

%% =======================  Main Analysis Loop  ===========================

sig_all = struct();

for s_idx = 1:length(cfg.sessions)
    fprintf('\n--- Session %d/%d: %s ---\n', s_idx, length(cfg.sessions), cfg.sessions{s_idx});
    data = importdata(build_data_path(cfg, s_idx));
    data = apply_greyson_fix(data, cfg.sessions{s_idx});

    % --- EMG restriction (CO tasks only) ---
    if ~isempty(common_emgs)
        [~, idx_keep] = ismember(common_emgs, data.EMG_names);
        data.EMG       = data.EMG(:, idx_keep);
        data.EMG_names = common_emgs;
    end

    % --- Keep all valid units (no modulation selection here) ---
    bin_size = data.time_frame(2) - data.time_frame(1);
    T        = size(data.spike_counts, 1) * bin_size;
    fr       = sum(data.smoothed_spike_counts) / T;
    valid    = fr >= thr_fr;
    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid);

    % --- Apply lags (use a dummy second matrix; we only need the neural one) ---
    dummy = zeros(size(data.smoothed_spike_counts, 1), 1);
    [data, ~] = apply_lags(data, dummy, cfg.lag_bins);
    all_neu = data.smoothed_spike_counts;          % all valid units, lag-aligned

    % --- Build covariates ---
    X = build_covariates_ext(data, cfg.task);
    switch cfg.task
        case 'freeform', sig_keys = {'JA','JV','EMG','KIN'};
        otherwise,       sig_keys = {'JA','JV','EMG_PCA','KIN'};
    end

    % --- Deviance / LR test per unit per model ---
    n_all = size(all_neu, 2);
    pmat  = nan(n_all, numel(sig_keys));
    for ki = 1:numel(sig_keys)
        Xk = X.(sig_keys{ki});
        for u = 1:n_all
            try
                mdl = fitglm(Xk, all_neu(:, u), 'distribution', glm_distribution);
                dt  = devianceTest(mdl);
                pmat(u, ki) = dt.pValue(end);
            catch
                pmat(u, ki) = NaN;
            end
        end
    end

    % --- FDR within each model, across units ---
    sig = false(n_all, numel(sig_keys));
    for ki = 1:numel(sig_keys)
        pv = pmat(:, ki); ok = ~isnan(pv);
        q  = bh_fdr(pv(ok));
        tmp = false(n_all, 1); tmp(ok) = q < alpha_sig;
        sig(:, ki) = tmp;
    end

    sig_all(s_idx).keys       = sig_keys;
    sig_all(s_idx).frac       = mean(sig, 1);
    sig_all(s_idx).frac_union = mean(any(sig, 2));
    sig_all(s_idx).n_units    = n_all;

    fprintf('  %d units | ', n_all);
    for ki = 1:numel(sig_keys)
        fprintf('%s %.0f%%  ', sig_keys{ki}, 100*sig_all(s_idx).frac(ki));
    end
    fprintf('| union %.0f%%\n', 100*sig_all(s_idx).frac_union);
end

%% =====================  Pooled summary + figure  =======================

keys_s = sig_all(1).keys;
nU = 0; wfrac = zeros(1, numel(keys_s)); wunion = 0;
for s_idx = 1:length(sig_all)
    nU     = nU + sig_all(s_idx).n_units;
    wfrac  = wfrac  + sig_all(s_idx).frac       * sig_all(s_idx).n_units;
    wunion = wunion + sig_all(s_idx).frac_union * sig_all(s_idx).n_units;
end
wfrac = wfrac / nU; wunion = wunion / nU;

fprintf('\n=== %s: fraction of population with significant Poisson fit (FDR<%.2f) ===\n', ...
    char(monkey), alpha_sig);
for ki = 1:numel(keys_s)
    fprintf('   %-8s : %.1f%%\n', keys_s{ki}, 100*wfrac(ki));
end
fprintf('   union    : %.1f%%   (N = %d units, %d sessions)\n', ...
    100*wunion, nU, length(sig_all));

figure('units','centimeters','Position',[1 1 18 10]);
bar(100*wfrac); hold on;
yline(100*wunion, '--', sprintf('union %.0f%%', 100*wunion), 'LineWidth', 1.2);
set(gca, 'XTickLabel', keys_s, 'box', 'off', 'TickDir', 'out');
ylabel('Neurons with significant fit (%)'); ylim([0 100]);
title(sprintf('%s — population fraction significantly encoded', char(monkey)));
saveas(gcf, sprintf('%s_R1a_fraction_significant.svg', char(monkey)));

%% ==========================  Local Functions  ===========================


function cfg = get_monkey_config(monkey)
    cfg.monkey = monkey; cfg.emg_exclude = {};
    switch monkey
        case "Pop"
            cfg.base_path = "C:\Users\ciucci.chiara\Downloads\Pop";
            cfg.sessions  = {'20211108','20210814','20211105','20210712'};
            cfg.lag_bins  = struct('JA', 6, 'JV', 2, 'EMG', 0);
            cfg.task = 'freeform'; cfg.path_fmt = 'pop';
        case "Tot"
            cfg.base_path = "C:/Users/ciucci.chiara/Downloads/Server_data/";
            cfg.sessions  = {'20240117','20240118','20240119'};
            cfg.lag_bins  = struct('JA', 11, 'JV', 8, 'EMG', 3);
            cfg.task = 'freeform'; cfg.path_fmt = 'tot';
        case "Arthur_CO"
            cfg.base_path = "C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO";
            cfg.sessions  = {'053','058','068','076'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 0, 'EMG', 0);
            cfg.task = 'reach_co'; cfg.path_fmt = 'arthur_co';
        case "Greyson"
            cfg.base_path = "C:\Users\ciucci.chiara\Downloads\Greyson";
            cfg.sessions  = {'20191216','20191217','20191218'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 1, 'EMG', 0);
            cfg.task = 'wrist_co'; cfg.path_fmt = 'greyson';
            cfg.emg_exclude = {'EMG_1DI', 'EMG_APB', 'EMG_FPB'};
        otherwise
            error('Unknown monkey: %s.', monkey);
    end
end

function data = apply_greyson_fix(data, session)
    % Greyson session 20191218: FCR EMG channel degrades after ~100 s; keep 100-800 s.
    % The regression signals (smoothed_spike_counts, joint_*, EMG) are binned at
    % ~33 ms, so they are cropped at bins 3001:24000 (= 100*30 : 800*30). The raw
    % spike_counts may be stored at 1 ms, so it is cropped by TIME to keep the
    % firing-rate normalisation (T) consistent.
    if ~strcmp(session, '20191218'), return; end
    t0 = 100; t1 = 800;
    Lr = size(data.smoothed_spike_counts, 1);
    i0 = 3001; i1 = min(24000, Lr);
    for f = {'smoothed_spike_counts','joint_angles','joint_velocity_filt','EMG'}
        fl = f{1};
        if isfield(data, fl) && size(data.(fl), 1) == Lr
            data.(fl) = data.(fl)(i0:i1, :);
        end
    end
    if isfield(data, 'spike_counts')
        if size(data.spike_counts, 1) == Lr
            data.spike_counts = data.spike_counts(i0:i1, :);
        else
            bsr = data.time_frame(2) - data.time_frame(1);
            j0 = round(t0/bsr) + 1; j1 = min(round(t1/bsr), size(data.spike_counts, 1));
            data.spike_counts = data.spike_counts(j0:j1, :);
        end
    end
    fprintf('  [Greyson fix] 20191218 kept %g-%g s (reg bins %d:%d, %d bins)\n', ...
        t0, t1, i0, i1, i1-i0+1);
end

function data_path = build_data_path(cfg, s_idx)
    session = cfg.sessions{s_idx};
    switch cfg.path_fmt
        case 'pop'
            data_path = fullfile(cfg.base_path, [session '_Pop_FR_001-s_proc.mat']);
        case 'tot'
            data_path = fullfile(cfg.base_path, ['Tot_' session '_FR_001'], ...
                ['Tot_' session '_FR_001_proc.mat']);
        case 'arthur_co'
            data_path = fullfile(cfg.base_path, session, ['arthur_robot' session '_s_proc.mat']);
        case 'greyson'
            data_path = fullfile(cfg.base_path, session, [session '_Greyson_WM_001_s_proc.mat']);
    end
end

function X = build_covariates_ext(data, task)
    switch task
        case 'freeform'
            n_emg = size(data.EMG, 2);
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.EMG = data.EMG;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
        case {'wrist_co', 'reach_co'}
            n_kin = size(data.joint_angles, 2);
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
            [~, se] = pca(data.EMG);
            X.EMG_PCA = se(:, 1:n_kin);
    end
end

function [data, mod_neu] = apply_lags(data, mod_neu, lag_bins)
    if lag_bins.JA  > 0, data.joint_angles(1:lag_bins.JA-1, :)        = []; end
    if lag_bins.JV  > 0, data.joint_velocity_filt(1:lag_bins.JV-1, :) = []; end
    if lag_bins.EMG > 0, data.EMG(1:lag_bins.EMG-1, :)                = []; end
    max_lag = max([lag_bins.JA, lag_bins.JV, lag_bins.EMG]);
    if max_lag > 0
        n_trim = max_lag - 1;
        mod_neu(end-n_trim+1:end, :) = [];
        data.smoothed_spike_counts(end-n_trim+1:end, :) = [];
    end
    n_target = size(data.smoothed_spike_counts, 1);
    for f = {'joint_velocity_filt', 'EMG', 'joint_angles'}
        fld = f{1};
        n_excess = size(data.(fld), 1) - n_target;
        if n_excess > 0, data.(fld)(end-n_excess+1:end, :) = []; end
    end
end

function q = bh_fdr(p)
    p = p(:); m = numel(p);
    [ps, idx] = sort(p);
    q_ord = ps .* m ./ (1:m)';
    q_ord = min(1, flipud(cummin(flipud(q_ord))));
    q = zeros(size(p)); q(idx) = q_ord;
end
