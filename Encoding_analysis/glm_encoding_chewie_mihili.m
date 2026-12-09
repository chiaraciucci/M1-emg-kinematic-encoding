%% GLM Encoding Model — Chewie & Mihili (Position vs Velocity only)
%  Center-out reach, no EMG implants.
%  Models: Hand positions (2), Hand velocities (2)
%  Lags: 0 for both.
%
%  Requirements: Unit_Modulation_Check.m, pseudoR2.m, compute_vaf.m
%  Output: saves results_all to <monkey>_encoding.mat

clearvars -except monkey; clc; close all;   % keeps monkey when set by a figure driver

%% ============================  Configuration  ===========================

if ~exist('monkey', 'var'), monkey = "Chewie"; end   % OPTIONS: "Chewie", "Mihili" (set by the figure drivers)

cfg = get_monkey_config(monkey);

% GLM parameters
thr_fr           = 1;
unit_num         = 30;
n_folds          = 4;
glm_distribution = 'poisson';

metric = @(y, yhat, mu) pseudoR2(y', yhat', mu);
VAF    = @(y, yhat) compute_vaf(y, yhat);

%% =======================  Main Analysis Loop  ===========================

results_all = struct();

for s_idx = 1:length(cfg.sessions)
    session = cfg.sessions{s_idx};
    fprintf('\n--- Session %d/%d: %s ---\n', s_idx, length(cfg.sessions), session);

    data = importdata(fullfile(cfg.base_path, session));

    % --- Unit selection ---
    bin_size = data.time_frame(2) - data.time_frame(1);
    T        = size(data.spike_counts, 1) * bin_size;
    fr       = sum(data.smoothed_spike_counts) / T;
    valid    = fr >= thr_fr;

    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid);
    data.unit_names            = data.unit_names(valid);

    mod_unit_idx = Unit_Modulation_Check(data, unit_num, 'Perc');
    mod_neu      = data.smoothed_spike_counts(:, mod_unit_idx);

    % --- Covariates (no lag, no EMG) ---
    X.JA = data.joint_angles;
    X.JV = data.joint_velocity_filt;

    input_keys = fieldnames(X)';
    n_units    = size(mod_neu, 2);

    fprintf('  Models: %s | %d features each | %d units\n', ...
        strjoin(input_keys, ', '), size(X.JA, 2), n_units);

    % --- Pre-allocate ---
    results = struct();
    for k = input_keys
        key = k{1};
        results.(key).pR2  = zeros(n_folds, n_units);
        results.(key).VAF  = zeros(n_folds, n_units);
        results.(key).yhat = zeros(size(mod_neu));
    end

    % --- Cross-validated GLM ---
    cv = cvpartition(size(X.JA, 1), 'KFold', n_folds);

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

                results.(key).pR2(fold, u)  = metric(mod_neu(te, u), yhat, mean(mod_neu(te, u)));
                results.(key).VAF(fold, u)  = VAF(mod_neu(te, u), yhat);
                results.(key).yhat(te, u)   = yhat;
            end
        end
    end

    results_all(s_idx).results = results;
    results_all(s_idx).session = session;
end

%% ===========================  Save Results  =============================

save_file = fullfile(paths_config('output'), [char(monkey) '_encoding.mat']);   % read by plot_scatter_all.m
fprintf('\nSaving to %s\n', save_file);
save(save_file, 'results_all', 'cfg');

%% ==================  Figure: JV vs JA Scatter Plot  =====================

session_colors = {
    [0.4660 0.6740 0.1880], ...
    [0.1500 0.3800 0.6100], ...
    [0.6800 0.8500 0.9000], ...
    [0.8500 0.3250 0.0980]  ...
};

mark_size = 8;
max_pl    = 0.2;

figure('units', 'centimeters', 'Position', [1 1 20 20]);
hold on;

for s_idx = 1:length(results_all)
    R = results_all(s_idx).results;
    c = session_colors{min(s_idx, numel(session_colors))};
    plot(mean(R.JV.pR2, 1), mean(R.JA.pR2, 1), 'o', ...
        'MarkerEdgeColor', c, 'MarkerFaceColor', c, 'MarkerSize', mark_size);
end

axis equal;
xlim([0 max_pl]); ylim([0 max_pl]);
medi = refline([1 0]);
medi.Color = [.7 .7 .7]; medi.LineStyle = '--'; medi.LineWidth = 1;

xlabel('Velocity pR^2');
ylabel('Position pR^2');
title(sprintf('%s — Velocity vs Position', char(monkey)), 'FontSize', 18, 'FontWeight', 'bold');
set(gca, 'box', 'off', 'TickDir', 'out');
set(findall(gcf, '-property', 'FontSize'), 'FontSize', 16);

saveas(gcf, [char(monkey) '_JV_vs_JA.pdf']);

%% ================  Figure: Time Series (Last Session)  ==================

R = results_all(end).results;
unit_to_plot = 1;
time = (0:size(R.JA.yhat, 1)-1) * bin_size;
win  = 20;
idx  = time <= win;

labels = struct('JA', 'Position', 'JV', 'Velocity');

for k = {'JA', 'JV'}
    key = k{1};
    figure('units', 'centimeters', 'Position', [2 2 25 12]);

    subplot(2,1,1);
    plot(time(idx), X.(key)(idx, 1), 'k', 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel(sprintf('Input (%s)', labels.(key)));
    title(sprintf('%s — Input', labels.(key)));
    set(gca, 'FontSize', 14);

    subplot(2,1,2); hold on;
    plot(time(idx), mod_neu(idx, unit_to_plot), 'b', 'LineWidth', 1.2);
    plot(time(idx), R.(key).yhat(idx, unit_to_plot), 'r--', 'LineWidth', 1.2);
    xlabel('Time (s)'); ylabel('Firing rate');
    legend('Observed', 'Predicted');
    title(sprintf('%s — Prediction (unit %d)', labels.(key), unit_to_plot));
    set(gca, 'FontSize', 14);

    saveas(gcf, sprintf('%s_%s_timeseries.pdf', char(monkey), key));
end

%% =====================  Statistical Test: JV vs JA  =====================

jv_all = []; ja_all = [];
for s_idx = 1:length(results_all)
    R = results_all(s_idx).results;
    jv_all = [jv_all, mean(R.JV.pR2, 1)];
    ja_all = [ja_all, mean(R.JA.pR2, 1)];
end

fprintf('\n=== Statistical comparison: Velocity vs Position ===\n');
if adtest(jv_all') || adtest(ja_all')
    [p, ~] = signrank(jv_all', ja_all');
    test_name = 'Wilcoxon signed-rank';
else
    [~, p] = ttest(jv_all', ja_all');
    test_name = 'Paired t-test';
end
fprintf('  %s: p = %.4e (%s)\n', test_name, p, sig_label(p));
fprintf('  Velocity: mean=%.4f, std=%.4f | Position: mean=%.4f, std=%.4f | N=%d\n', ...
    mean(jv_all), std(jv_all), mean(ja_all), std(ja_all), length(jv_all));

%% ==========================  Local Functions  ===========================

function cfg = get_monkey_config(monkey)
    cfg.monkey = monkey;
    switch monkey
        case "Chewie"
            cfg.base_path = paths_config('Chewie');
            cfg.sessions  = {'Chewie_CO_VR_2016-10-06_proc.mat', ...
                             'Chewie_CO_VR_2016-09-12_proc.mat', ...
                             'Chewie_CO_VR_2016-09-14_proc.mat', ...
                             'Chewie_CO_VR_2016-09-29_proc.mat'};
        case "Mihili"
            cfg.base_path = paths_config('Mihili');
            cfg.sessions  = {'Mihili_M1_RT_FF_BL_02242014_001_proc.mat', ...
                             'Mihili_M1_RT_FF_BL_02222014_001_proc.mat', ...
                             'Mihili_M1_RT_FF_BL_01282014_001_proc.mat'};
        otherwise
            error('Unknown monkey: %s. Options: "Chewie", "Mihili".', monkey);
    end
end

function lbl = sig_label(p)
    if p < 0.001,     lbl = '***';
    elseif p < 0.01,  lbl = '**';
    elseif p < 0.05,  lbl = '*';
    else,              lbl = 'n.s.';
    end
end
