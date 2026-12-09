%% GLM Encoding Model — Lag Analysis with Best-Lag Histograms (Neuron-level)
%
% This script fits Poisson GLM encoding models at multiple temporal lags
% between neural activity and three covariate types (joint angles, joint
% velocities, EMG). For each neuron the lag maximising pseudo-R² is
% identified, and the distribution of best lags is visualised.
%
% Requirements: Unit_Modulation_Check.m, pseudoR2.m

clearvars -except monkey; clc; close all;   % keeps monkey when set by a figure driver

%% ============================  Settings  ================================

if ~exist('monkey', 'var'), monkey = "Pop"; end   % "Pop", "Tot", "Arthur_CO", "Greyson" (set by the figure drivers)

switch monkey
    case "Pop"
        base_path = paths_config('Pop');
        sessions  = {'20211108','20210814','20211105','20210712'};
    case "Tot"
        base_path = paths_config('Tot');
        sessions  = {'20240117','20240118','20240119'};
    case "Arthur_CO"
        base_path = paths_config('Arthur_CO');
        sessions  = {'053','058','068','076'};
    case "Greyson"
        base_path = paths_config('Greyson');
        sessions  = {'20191216','20191217','20191218'};
end

% GLM parameters
thr_fr           = 1;          % minimum firing rate (Hz)
unit_num         = 30;         % max units to keep after modulation check
n_folds          = 4;          % cross-validation folds
glm_distribution = 'poisson';
metric           = @(y, yhat, mu) pseudoR2(y', yhat', mu);

% Lag sweep
fs         = 30;               % sampling frequency (Hz)
lag_values = -30:1:30;         % lags in bins
n_lags     = length(lag_values);
lag_sec    = lag_values / fs;  % lags in seconds

% Covariate categories
categories = {'JA','JV','EMG'};
cat_labels = {'Joint Angles','Joint Velocities','EMG'};
cat_colors = [0.9290 0.6940 0.1250;   % JA  — amber
              0.8500 0.3250 0.0980;   % JV  — orange
              0.4940 0.1840 0.5560];  % EMG — purple

%% ==================  EMG Modulation Across Sessions  ====================

fprintf('\n=== EMG modulation across sessions ===\n');

emg_cv_all = [];
emg_names  = [];

for s_idx = 1:length(sessions)
    data = importdata(build_data_path(monkey, base_path, sessions{s_idx}));

    if isempty(emg_names)
        emg_names = data.EMG_names;
    end

    emg_cv_all(s_idx, :) = std(data.EMG, 0, 1) ./ mean(abs(data.EMG), 1);
end

mean_cv              = mean(emg_cv_all, 1);
[sorted_cv, sort_idx] = sort(mean_cv, 'descend');

fprintf('\nEMG modulation (mean CV across sessions):\n');
for i = 1:length(emg_names)
    fprintf('  %2d. %-10s  CV = %.4f\n', i, emg_names{sort_idx(i)}, sorted_cv(i));
end

figure;
bar(sorted_cv);
set(gca, 'XTick', 1:length(emg_names), ...
         'XTickLabel', emg_names(sort_idx), ...
         'XTickLabelRotation', 45);
ylabel('Mean CV');
title('EMG modulation (mean CV across sessions)');

%% ====================  GLM Lag Sweep (Main Loop)  =======================

% Pre-allocate storage: one cell per session for each category
pR2_all = struct();
for c = 1:length(categories)
    pR2_all.(categories{c}) = cell(1, length(sessions));
end

for s_idx = 1:length(sessions)
    fprintf('\nSession %d/%d: %s\n', s_idx, length(sessions), sessions{s_idx});
    data = importdata(build_data_path(monkey, base_path, sessions{s_idx}));

    % --- Unit selection ---
    bin_size    = data.time_frame(2) - data.time_frame(1);
    T           = size(data.spike_counts, 1) * bin_size;
    fr          = sum(data.smoothed_spike_counts) / T;
    valid_units = fr >= thr_fr;

    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid_units);
    data.unit_names            = data.unit_names(:, valid_units);

    n_keep       = min(unit_num, sum(valid_units)) - 1;
    mod_unit_idx = Unit_Modulation_Check(data, n_keep, 'Perc');
    mod_neu      = data.smoothed_spike_counts(:, mod_unit_idx);
    n_units      = size(mod_neu, 2);
    n_samples    = size(mod_neu, 1);

    % --- Build covariate struct (avoids eval) ---
    covariates.JA  = data.joint_angles;
    covariates.JV  = data.joint_velocity_filt;
    covariates.EMG = data.EMG;

    % Pre-allocate lag × unit matrices for this session
    pR2_session = struct();
    for c = 1:length(categories)
        pR2_session.(categories{c}) = NaN(n_lags, n_units);
    end

    % --- Lag loop ---
    for l_idx = 1:n_lags
        lag = lag_values(l_idx);

        % Temporal alignment
        if lag >= 0
            idx_in  = 1:(n_samples - lag);
            idx_out = (1 + lag):n_samples;
        else
            idx_in  = (1 - lag):n_samples;
            idx_out = 1:(n_samples + lag);
        end

        Y = mod_neu(idx_in, :);      % neural response
        cv = cvpartition(size(Y, 1), 'KFold', n_folds);

        for c = 1:length(categories)
            X   = covariates.(categories{c})(idx_out, :);
            pR2 = zeros(n_folds, n_units);

            for f = 1:n_folds
                tr = training(cv, f);
                te = test(cv, f);

                for u = 1:n_units
                    mdl  = fitglm(X(tr,:), Y(tr,u), 'distribution', glm_distribution);
                    b    = mdl.Coefficients.Estimate;
                    yhat = exp([ones(sum(te),1), X(te,:)] * b);
                    pR2(f, u) = metric(Y(te,u), yhat, mean(Y(te,u)));
                end
            end

            pR2_session.(categories{c})(l_idx, :) = mean(pR2, 1);
        end
    end

    % Store session results
    for c = 1:length(categories)
        pR2_all.(categories{c}){s_idx} = pR2_session.(categories{c});
    end
end

% Concatenate all sessions (neurons side by side)
for c = 1:length(categories)
    pR2_all.([categories{c} '_concat']) = horzcat(pR2_all.(categories{c}){:});
end

%% ==================  Best-Lag Summary Statistics  =======================

fprintf('\n=== Best-lag summary (mode [IQR]) ===\n');
for c = 1:length(categories)
    data_mat = pR2_all.([categories{c} '_concat']);   % [n_lags × n_units]
    [~, best_idx] = max(data_mat, [], 1);
    best_lags     = lag_values(best_idx);

    mode_ms = mode(best_lags)            / fs * 1000;
    Q1_ms   = quantile(best_lags, 0.25)  / fs * 1000;
    Q3_ms   = quantile(best_lags, 0.75)  / fs * 1000;

    fprintf('  %-18s  Mode = %+.0f ms  [IQR: %.0f – %.0f ms]\n', ...
            cat_labels{c}, mode_ms, Q1_ms, Q3_ms);
end

%% ================  Fig 1: Best-Lag Histograms (Full Range)  =============

figure('Position', [370 190 1200 400]);

for c = 1:length(categories)
    subplot(1, 3, c);

    data_mat = pR2_all.([categories{c} '_concat']);
    [~, best_idx] = max(data_mat, [], 1);
    best_sec = lag_sec(best_idx);

    histogram(best_sec, 'BinWidth', 0.1, ...
              'FaceColor', cat_colors(c,:), 'EdgeColor', 'k', 'LineWidth', 0.5);

    xlabel('Best lag (s)');
    if c == 1, ylabel('Number of neurons'); end
    title(cat_labels{c}, 'FontWeight', 'bold');
    xlim([min(lag_sec)-0.1, max(lag_sec)+0.1]);
    set(gca, 'FontSize', 14);
    box on;
end

saveas(gcf, [char(monkey) '_best_lag_histograms.pdf']);
saveas(gcf, [char(monkey) '_best_lag_histograms.fig']);



%% ========================  Local Functions  =============================

function data_path = build_data_path(monkey, base_path, session)
% BUILD_DATA_PATH  Construct the full .mat path for a given monkey/session.
    switch monkey
        case "Tot"
            data_path = fullfile(base_path, ...
                ['Tot_' session '_FR_001'], ['Tot_' session '_FR_001_proc.mat']);
        case "Pop"
            data_path = fullfile(base_path, ...
                [session '_Pop_FR_001-s_proc.mat']);
        case "Arthur"
            data_path = fullfile(base_path, session, ...
                ['arthur_robot' session '_s_reorg_proc.mat']);
        case "Arthur_CO"
            data_path = fullfile(base_path, session, ...
                ['arthur_robot' session '_s_proc.mat']);
        case "Greyson"
            data_path = fullfile(base_path, session, ...
                [session '_Greyson_WM_001_s_proc.mat']);
    end
end