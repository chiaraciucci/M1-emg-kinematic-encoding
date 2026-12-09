%% Combined kinematic (position + velocity) encoding
%  Adds a GLM that uses position AND velocity together to predict firing rate,
%  plus a dimensionality-matched EMG comparison.
%
%  Why this is a fair comparison: pR2 is cross-validated, so adding velocity to
%  position (or vice versa) only raises held-out pR2 if it carries non-redundant
%  predictive information; CV penalises useless inputs. The "unequal number of
%  inputs" concern applies only to EMG-vs-kinematic (very different DOF counts),
%  which is handled here by matching the number of EMG PCs to the combined
%  kinematic dimensionality. Each variable enters at its own optimal lag
%  (apply_lags aligns position and velocity separately).
%
%  Requirements: pseudoR2.m, compute_vaf.m, Unit_Modulation_Check.m

clearvars -except monkey; clc; close all;   % keeps monkey when set by a figure driver

%% ============================  Configuration  ===========================

if ~exist('monkey', 'var'), monkey = "Pop"; end   % "Pop", "Tot", "Arthur_CO", "Greyson" (set by the figure drivers)
cfg = get_monkey_config(monkey);

thr_fr           = 1;
unit_num         = 30;
n_folds          = 4;
glm_distribution = 'poisson';

metric = @(y, yhat, mu) pseudoR2(y', yhat', mu);
VAF    = @(y, yhat) compute_vaf(y, yhat);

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

results_all = struct();

for s_idx = 1:length(cfg.sessions)
    fprintf('\n--- Session %d/%d: %s ---\n', s_idx, length(cfg.sessions), cfg.sessions{s_idx});
    data = importdata(build_data_path(cfg, s_idx));
    data = apply_greyson_fix(data, cfg.sessions{s_idx});

    if ~isempty(common_emgs)
        [~, idx_keep] = ismember(common_emgs, data.EMG_names);
        data.EMG       = data.EMG(:, idx_keep);
        data.EMG_names = common_emgs;
    end

    % --- Unit selection: top-30 most modulated (as in the main paper) ---
    bin_size = data.time_frame(2) - data.time_frame(1);
    T        = size(data.spike_counts, 1) * bin_size;
    fr       = sum(data.smoothed_spike_counts) / T;
    valid    = fr >= thr_fr;
    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid);
    data.unit_names            = data.unit_names(valid);

    n_keep       = min(unit_num, sum(valid));
    mod_unit_idx = Unit_Modulation_Check(data, n_keep, 'Perc');
    mod_neu      = data.smoothed_spike_counts(:, mod_unit_idx);

    [data, mod_neu] = apply_lags(data, mod_neu, cfg.lag_bins);
    X = build_covariates_ext(data, cfg.task);

    input_keys = fieldnames(X)';
    n_units    = size(mod_neu, 2);

    % --- Cross-validated GLM for every model (incl. KIN and matched variants) ---
    results = struct();
    for k = input_keys
        results.(k{1}).pR2 = zeros(n_folds, n_units);
        results.(k{1}).VAF = zeros(n_folds, n_units);
    end

    cv = cvpartition(size(mod_neu, 1), 'KFold', n_folds);
    for fold = 1:n_folds
        tr = training(cv, fold); te = test(cv, fold);
        for k = input_keys
            key = k{1};
            Xtr = X.(key)(tr, :); Xte = X.(key)(te, :);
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

%% =====================  Stats (pooled neurons)  ========================

fprintf('\n=== %s: combined-kinematic pairwise comparisons ===\n', char(monkey));
switch cfg.task
    case 'freeform'
        cmp_pairs = {
            'JV','JA',      'velocity vs position';
            'KIN','JA',     'pos+vel vs position';
            'KIN','JV',     'pos+vel vs velocity';
            'EMG','KIN_PCA','EMG vs pos+vel PCs (matched)'};
    otherwise
        cmp_pairs = {
            'JV','JA',           'velocity vs position';
            'KIN','JA',          'pos+vel vs position';
            'KIN','JV',          'pos+vel vs velocity';
            'EMG_PCA_KIN','KIN', 'EMG PCs vs pos+vel (matched)'};
end
for c = 1:size(cmp_pairs, 1)
    [v1, v2] = pool_pair(results_all, cmp_pairs{c,1}, cmp_pairs{c,2});
    print_comparison(cmp_pairs{c,1}, cmp_pairs{c,2}, cmp_pairs{c,3}, v1, v2);
end

%% =====================  Figure: combined scatter  =====================

combo = cmp_pairs(2:4, :);
figure('units','centimeters','Position',[1 1 36 12]);
for p = 1:3
    subplot(1,3,p); hold on; axis equal;
    xlim([0 0.7]); ylim([0 0.7]);
    rl = refline([1 0]); rl.Color=[.7 .7 .7]; rl.LineStyle='--'; rl.LineWidth=1.2;
    [vx, vy] = pool_pair(results_all, combo{p,1}, combo{p,2});
    plot(vx, vy, 'o', 'MarkerFaceColor', [.2 .4 .7], ...
        'MarkerEdgeColor', [.2 .4 .7], 'MarkerSize', 5);
    xlabel(sprintf('%s pR^2', combo{p,1})); ylabel(sprintf('%s pR^2', combo{p,2}));
    title(combo{p,3}, 'FontWeight','normal');
    set(gca, 'box','off', 'TickDir','out');
end
sgtitle(sprintf('%s — combined kinematic (pos+vel) encoding', char(monkey)));
saveas(gcf, sprintf('%s_R2_combined_kinematic.svg', char(monkey)));

%% ==========================  Local Functions  ===========================

function cfg = get_monkey_config(monkey)
    cfg.monkey = monkey; cfg.emg_exclude = {};
    switch monkey
        case "Pop"
            cfg.base_path = paths_config('Pop');
            cfg.sessions  = {'20211108','20210814','20211105','20210712'};
            cfg.lag_bins  = struct('JA', 6, 'JV', 2, 'EMG', 0);
            cfg.task = 'freeform'; cfg.path_fmt = 'pop';
        case "Tot"
            cfg.base_path = paths_config('Tot');
            cfg.sessions  = {'20240117','20240118','20240119'};
            cfg.lag_bins  = struct('JA', 11, 'JV', 8, 'EMG', 3);
            cfg.task = 'freeform'; cfg.path_fmt = 'tot';
        case "Arthur_CO"
            cfg.base_path = paths_config('Arthur_CO');
            cfg.sessions  = {'053','058','068','076'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 0, 'EMG', 0);
            cfg.task = 'reach_co'; cfg.path_fmt = 'arthur_co';
        case "Greyson"
            cfg.base_path = paths_config('Greyson');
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
% Adds the combined kinematic model KIN = [position, velocity] and the matched
% variants for the EMG comparison.
    switch task
        case 'freeform'
            n_emg = size(data.EMG, 2);
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.EMG = data.EMG;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
            [~, sk] = pca(zscore(X.KIN));   X.KIN_PCA = sk(:, 1:n_emg);  % matched to #EMG
        case {'wrist_co', 'reach_co'}
            n_kin = size(data.joint_angles, 2);
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
            [~, se] = pca(data.EMG);
            X.EMG_PCA     = se(:, 1:n_kin);
            X.EMG_PCA_KIN = se(:, 1:size(X.KIN, 2));   % matched to combined KIN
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
    assert(size(data.joint_angles, 1)        == n_target, 'JA length mismatch');
    assert(size(data.joint_velocity_filt, 1) == n_target, 'JV length mismatch');
    assert(size(mod_neu, 1)                  == n_target, 'mod_neu length mismatch');
end

function [v1, v2] = pool_pair(results_all, k1, k2)
    v1 = []; v2 = [];
    for s = 1:length(results_all)
        R = results_all(s).results;
        if isfield(R, k1) && isfield(R, k2)
            v1 = [v1, mean(R.(k1).pR2, 1)];
            v2 = [v2, mean(R.(k2).pR2, 1)];
        end
    end
end

function print_comparison(k1, k2, label, v1, v2)
    if isempty(v1) || isempty(v2)
        fprintf('   %-32s : (models not present)\n', label); return;
    end
    if adtest(v1') || adtest(v2')
        p = signrank(v1', v2'); test = 'Wilcoxon';
    else
        [~, p] = ttest(v1', v2'); test = 't-test';
    end
    rrb = rank_biserial(v1', v2');
    fprintf('   %-32s : %-9s p=%.3e  rrb=%+.2f  [%s %.4f vs %s %.4f, N=%d] %s\n', ...
        label, test, p, rrb, k1, mean(v1), k2, mean(v2), numel(v1), sig_label(p));
end

function r = rank_biserial(x, y)
    d = x - y; d = d(d ~= 0);
    if isempty(d), r = 0; return; end
    ar = tiedrank(abs(d));
    Wp = sum(ar(d > 0)); Wm = sum(ar(d < 0));
    r = (Wp - Wm) / (Wp + Wm);
end

function lbl = sig_label(p)
    if     p < 0.001, lbl = '***';
    elseif p < 0.01,  lbl = '**';
    elseif p < 0.05,  lbl = '*';
    else,             lbl = 'n.s.';
    end
end
