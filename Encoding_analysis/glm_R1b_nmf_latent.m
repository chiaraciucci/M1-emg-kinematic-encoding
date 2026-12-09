%% NMF latent encoding
%  Engages the "population dynamics" framing: instead of (only) single neurons,
%  we factorize the non-negative firing-rate matrix of the SAME top-30
%  most-modulated units used throughout the paper with NMF, and fit the SAME
%  encoding models to the resulting latent components. If the paper's
%  conclusions survive here, the encoding result is a property of the
%  (selected) population structure rather than of individual neurons.
%
%  Rank K is chosen by reconstruction VAF (NMF components are non-negative,
%  non-orthogonal and NOT ordered, so the rank is the quantity to choose; once
%  chosen, ALL K components are kept and predicted). Latent components are
%  non-negative, so the Poisson GLM with log link stays appropriate.
%
%  Requirements: pseudoR2.m, compute_vaf.m, Unit_Modulation_Check.m

clear; clc; close all;

%% ============================  Configuration  ===========================

monkey = "Tot";   % "Pop", "Tot", "Arthur_CO", "Greyson"
cfg = get_monkey_config(monkey);

thr_fr           = 1;
unit_num         = 30;     % top-modulated units to keep (as in the main paper)
n_folds          = 4;
glm_distribution = 'poisson';

% NMF settings
nmf_vaf_thresh = 0.80;     % keep smallest K reaching this reconstruction VAF
nmf_Kmax       = 100;
nmf_reps_sweep = 5;
nmf_reps_final = 20;

metric = @(y, yhat, mu) pseudoR2(y', yhat', mu);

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

    % --- Select the top-30 most-modulated units (same set as the main paper) ---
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
    all_neu = mod_neu;          % T x 30, lag-aligned (best-modulated units)

    X = build_covariates_ext(data, cfg.task);
    input_keys = fieldnames(X)';

    % --- NMF on the soft max-normalised population matrix ---
    Fn = all_neu ./ (max(all_neu, [], 1) + eps);
    [K, vaf_curve] = choose_nmf_rank(Fn, nmf_Kmax, nmf_vaf_thresh, nmf_reps_sweep);
    fprintf('  NMF rank K = %d (reconstruction VAF >= %.2f)\n', K, nmf_vaf_thresh);
    [W, ~] = nnmf(Fn, K, 'replicates', nmf_reps_final, 'algorithm', 'als');

    % --- Cross-validated GLM on each latent component ---
    latent = struct();
    for k = input_keys, latent.(k{1}).pR2 = zeros(n_folds, K); end

    cv = cvpartition(size(W, 1), 'KFold', n_folds);
    for fold = 1:n_folds
        tr = training(cv, fold); te = test(cv, fold);
        for k = input_keys
            key = k{1};
            Xtr = X.(key)(tr, :); Xte = X.(key)(te, :);
            for c = 1:K
                yte = W(te, c);
                % A near-constant latent component in this test fold makes the
                % Poisson pseudo-R2 degenerate (0/0 -> 1); skip it (NaN).
                if var(yte) < 1e-6 || var(W(tr, c)) < 1e-6
                    latent.(key).pR2(fold, c) = NaN; continue;
                end
                mdl  = fitglm(Xtr, W(tr, c), 'distribution', glm_distribution);
                b    = mdl.Coefficients.Estimate;
                yhat = exp([ones(sum(te), 1), Xte] * b);
                latent.(key).pR2(fold, c) = metric(yte, yhat, mean(yte));
            end
        end
    end

    results_all(s_idx).latent  = latent;
    results_all(s_idx).session = cfg.sessions{s_idx};
    results_all(s_idx).nmf_K   = K;
    results_all(s_idx).nmf_vaf = vaf_curve;
end

%% =====================  Stats (pooled components)  =====================

fprintf('\n=== %s: NMF latent-component pairwise comparisons ===\n', char(monkey));
switch cfg.task
    case 'freeform'
        pairs = {'JV','JA','velocity vs position'; ...
                 'EMG','JA_PCA','EMG vs position PCs'; ...
                 'EMG','JV_PCA','EMG vs velocity PCs'};
    otherwise
        pairs = {'JV','JA','velocity vs position'; ...
                 'EMG_PCA','JA','EMG PCs vs position'; ...
                 'EMG_PCA','JV','EMG PCs vs velocity'};
end
for c = 1:size(pairs, 1)
    [v1, v2] = pool_pair(results_all, pairs{c,1}, pairs{c,2});
    print_comparison(pairs{c,1}, pairs{c,2}, pairs{c,3}, v1, v2);
end
fprintf('   NMF ranks per session: %s\n', mat2str([results_all.nmf_K]));

%% =====================  Figures  =======================================

% --- Latent encoding scatter (population version of the paper's Fig 5 row) ---
all_vals = [];
for c = 1:size(pairs, 1)
    [vx, vy] = pool_pair(results_all, pairs{c,1}, pairs{c,2});
    all_vals = [all_vals, vx, vy];
end
hi = max(0.2, ceil(max(all_vals)*10)/10);

figure('units','centimeters','Position',[1 1 36 12]);
for c = 1:size(pairs, 1)
    subplot(1,3,c); hold on; axis equal;
    xlim([0 hi]); ylim([0 hi]);
    rl = refline([1 0]); rl.Color=[.7 .7 .7]; rl.LineStyle='--'; rl.LineWidth=1.2;
    [vx, vy] = pool_pair(results_all, pairs{c,1}, pairs{c,2});
    plot(vx, vy, 'o', 'MarkerFaceColor', [.85 .4 .1], ...
        'MarkerEdgeColor', [.85 .4 .1], 'MarkerSize', 6);
    xlabel(sprintf('%s pR^2', pairs{c,1})); ylabel(sprintf('%s pR^2', pairs{c,2}));
    title(pairs{c,3}, 'FontWeight','normal');
    set(gca, 'box','off', 'TickDir','out');
end
sgtitle(sprintf('%s — NMF latent-component encoding', char(monkey)));
saveas(gcf, sprintf('%s_R1b_nmf_latent_encoding.svg', char(monkey)));

% --- Rank-selection curve (session 1, illustrative) ---
figure('units','centimeters','Position',[1 1 16 10]);
vc = results_all(1).nmf_vaf;
plot(1:numel(vc), vc, '-o', 'LineWidth', 1.2); hold on;
yline(nmf_vaf_thresh, '--');
xline(results_all(1).nmf_K, ':', sprintf('K=%d', results_all(1).nmf_K));
xlabel('NMF rank K'); ylabel('Reconstruction VAF'); ylim([0 1]);
title(sprintf('%s — NMF rank selection (session 1)', char(monkey)));
set(gca, 'box','off', 'TickDir','out');
saveas(gcf, sprintf('%s_R1b_nmf_rank_selection.svg', char(monkey)));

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
            [~, sja] = pca(zscore(data.joint_angles));        X.JA_PCA = sja(:, 1:n_emg);
            [~, sjv] = pca(zscore(data.joint_velocity_filt)); X.JV_PCA = sjv(:, 1:n_emg);
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
            [~, sk] = pca(zscore(X.KIN));                     X.KIN_PCA = sk(:, 1:n_emg);
        case {'wrist_co', 'reach_co'}
            n_kin = size(data.joint_angles, 2);
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];
            [~, se] = pca(data.EMG);
            X.EMG_PCA     = se(:, 1:n_kin);
            X.EMG_PCA_KIN = se(:, 1:size(X.KIN, 2));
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

function [K, vaf_curve] = choose_nmf_rank(Fn, Kmax, thresh, reps)
    Kmax = min(Kmax, size(Fn, 2) - 1);
    vaf_curve = zeros(1, Kmax);
    for k = 1:Kmax
        [W, H] = nnmf(Fn, k, 'replicates', reps, 'algorithm', 'als');
        vaf_curve(k) = compute_vaf(Fn, W*H);
    end
    K = find(vaf_curve >= thresh, 1, 'first');
    if isempty(K), K = Kmax; end
end

function [v1, v2] = pool_pair(results_all, k1, k2)
    v1 = []; v2 = [];
    for s = 1:length(results_all)
        R = results_all(s).latent;
        if isfield(R, k1) && isfield(R, k2)
            v1 = [v1, mean(R.(k1).pR2, 1, 'omitnan')];
            v2 = [v2, mean(R.(k2).pR2, 1, 'omitnan')];
        end
    end
    ok = ~(isnan(v1) | isnan(v2));   % drop components degenerate in every fold
    v1 = v1(ok); v2 = v2(ok);
end

function print_comparison(k1, k2, label, v1, v2)
    if isempty(v1) || isempty(v2)
        fprintf('   %-30s : (models not present)\n', label); return;
    end
    if adtest(v1') || adtest(v2')
        p = signrank(v1', v2'); test = 'Wilcoxon';
    else
        [~, p] = ttest(v1', v2'); test = 't-test';
    end
    rrb = rank_biserial(v1', v2');
    fprintf('   %-30s : %-9s p=%.3e  rrb=%+.2f  [%s %.4f vs %s %.4f, N=%d] %s\n', ...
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
