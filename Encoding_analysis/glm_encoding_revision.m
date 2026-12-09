%% GLM Encoding — population significance, NMF latent and combined-kinematic analyses
%  Built on top of glm_encoding_all_monkeys.m. In a single pass over sessions
%  it computes three complementary analyses:
%
%  (R1a) PER-NEURON MODEL SIGNIFICANCE  -> answers "what proportion of neurons
%        exhibited significant tuning / significant Poisson fits?"
%        For every unit above the firing-rate threshold (the WHOLE recorded
%        population, not just the 30 selected), we test the full Poisson GLM
%        against an intercept-only model with a deviance (likelihood-ratio)
%        test, FDR-correct across units, and report the fraction significant
%        per model and the union across models.
%
%  (R1b) NMF LATENT ENCODING -> engages the "population" framing.
%        We factorize the non-negative population firing-rate matrix with NMF,
%        choose the rank K by reconstruction VAF, and fit the SAME encoding
%        models to the K latent components. Conclusions at the latent/
%        population level can then be compared to the single-neuron ones.
%
%  (R2)  COMBINED KINEMATIC MODEL (position + velocity) + dimensionality-
%        matched EMG comparison. Cross-validated pR2 makes the combined-vs-
%        single comparison fair w.r.t. overfitting (CV penalises useless
%        inputs); the EMG-vs-combined comparison is kept fair by matching the
%        number of EMG PCs to the combined kinematic dimensionality.
%
%  Requirements: Unit_Modulation_Check.m, pseudoR2.m, compute_vaf.m
%                (Statistics & Machine Learning Toolbox: fitglm, devianceTest,
%                 cvpartition, pca, nnmf, adtest, signrank)

clear; clc; close all;
addpath(genpath("C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant'Anna\UNIPI\Master Thesis\Codes\Codes_to_share"))
%% ============================  Configuration  ===========================

monkey = "Pop";   % OPTIONS: "Pop", "Tot", "Arthur_CO", "Greyson"
cfg = get_monkey_config(monkey);

% GLM / selection parameters (same as the main pipeline)
thr_fr           = 1;           % minimum firing rate (Hz)
unit_num         = 30;          % max modulated units for the main comparisons
n_folds          = 4;           % cross-validation folds
glm_distribution = 'poisson';
alpha_sig        = 0.05;        % significance level (FDR-corrected)

% NMF settings  (see choose_nmf_rank for the rationale of K selection)
nmf_vaf_thresh   = 0.90;        % keep smallest K reaching this reconstruction VAF
nmf_Kmax         = 20;          % upper bound on the rank sweep
nmf_reps_sweep   = 5;           % replicates while sweeping K (speed)
nmf_reps_final   = 20;          % replicates for the final factorisation (stability)

metric = @(y, yhat, mu) pseudoR2(y', yhat', mu);
VAF    = @(y, yhat) compute_vaf(y, yhat);

%% ============  EMG Channel Selection (CO tasks only)  ===================
common_emgs = [];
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

results_all = struct();      % per-session container

for s_idx = 1:length(cfg.sessions)
    fprintf('\n========== Session %d/%d: %s ==========\n', ...
        s_idx, length(cfg.sessions), cfg.sessions{s_idx});
    data = importdata(build_data_path(cfg, s_idx));

    % --- EMG channel restriction (CO tasks only) ---
    if ~isempty(common_emgs)
        [found, idx_keep] = ismember(common_emgs, data.EMG_names);
        assert(all(found), 'Session %s: missing expected EMG channels.', cfg.sessions{s_idx});
        data.EMG       = data.EMG(:, idx_keep);
        data.EMG_names = common_emgs;
    end

    % --- Unit selection (keep ALL valid units; also pick the top-30 modulated) ---
    bin_size = data.time_frame(2) - data.time_frame(1);
    T        = size(data.spike_counts, 1) * bin_size;
    fr       = sum(data.smoothed_spike_counts) / T;
    valid    = fr >= thr_fr;

    data.smoothed_spike_counts = data.smoothed_spike_counts(:, valid);
    data.unit_names            = data.unit_names(valid);

    n_keep       = min(unit_num, sum(valid));
    mod_unit_idx = Unit_Modulation_Check(data, n_keep, 'Perc');
    mod_neu      = data.smoothed_spike_counts(:, mod_unit_idx);   % 30 selected units

    % --- Apply temporal lags (aligns covariates AND the full neural matrix) ---
    [data, mod_neu] = apply_lags(data, mod_neu, cfg.lag_bins);
    all_neu = data.smoothed_spike_counts;        % ALL valid units, lag-aligned

    % --- Build covariates (extended: adds KIN and matched variants) ---
    X = build_covariates_ext(data, cfg.task);

    fprintf('  Units: %d valid (%d selected) | covariates: %s\n', ...
        size(all_neu, 2), size(mod_neu, 2), strjoin(fieldnames(X)', ', '));

    %% ----------------------------------------------------------------
    %  (R1a) Per-neuron model significance over the WHOLE population
    %  ----------------------------------------------------------------
    switch cfg.task
        case 'freeform', sig_keys = {'JA','JV','EMG','KIN'};
        otherwise,       sig_keys = {'JA','JV','EMG_PCA','KIN'};
    end

    n_all = size(all_neu, 2);
    pmat  = nan(n_all, numel(sig_keys));
    for ki = 1:numel(sig_keys)
        Xk = X.(sig_keys{ki});
        for u = 1:n_all
            try
                mdl = fitglm(Xk, all_neu(:, u), 'distribution', glm_distribution);
                dt  = devianceTest(mdl);          % full model vs intercept-only
                pmat(u, ki) = dt.pValue(end);     % LR test p-value
            catch
                pmat(u, ki) = NaN;
            end
        end
    end

    sig = false(n_all, numel(sig_keys));
    for ki = 1:numel(sig_keys)
        pv = pmat(:, ki); ok = ~isnan(pv);
        q  = bh_fdr(pv(ok));
        tmp = false(n_all, 1); tmp(ok) = q < alpha_sig;
        sig(:, ki) = tmp;
    end

    sig_session.keys       = sig_keys;
    sig_session.frac       = mean(sig, 1);          % fraction significant per model
    sig_session.frac_union = mean(any(sig, 2));     % significant for >=1 model
    sig_session.n_units    = n_all;
    results_all(s_idx).sig = sig_session;

    fprintf('  Significant fits (FDR<%.2f, all %d units): ', alpha_sig, n_all);
    for ki = 1:numel(sig_keys)
        fprintf('%s %.0f%%  ', sig_keys{ki}, 100*sig_session.frac(ki));
    end
    fprintf('| union %.0f%%\n', 100*sig_session.frac_union);

    %% ----------------------------------------------------------------
    %  (R2) Cross-validated pR2 for the 30 selected units, ALL models
    %       (single variables, combined KIN, and matched comparisons)
    %  ----------------------------------------------------------------
    input_keys = fieldnames(X)';
    n_units    = size(mod_neu, 2);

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

    %% ----------------------------------------------------------------
    %  (R1b) NMF latent encoding
    %  ----------------------------------------------------------------
    % Soft max-normalisation so high-rate units do not dominate the
    % factorisation (keeps non-negativity required by NMF).
    Fn = all_neu ./ (max(all_neu, [], 1) + eps);

    [K, vaf_curve] = choose_nmf_rank(Fn, nmf_Kmax, nmf_vaf_thresh, nmf_reps_sweep);
    fprintf('  NMF rank chosen: K = %d (reconstruction VAF >= %.2f)\n', K, nmf_vaf_thresh);

    [W, ~] = nnmf(Fn, K, 'replicates', nmf_reps_final, 'algorithm', 'als');
    % W is T x K: the non-negative latent time series we now predict.

    latent = struct();
    for k = input_keys
        latent.(k{1}).pR2 = zeros(n_folds, K);
    end
    cvL = cvpartition(size(W, 1), 'KFold', n_folds);
    for fold = 1:n_folds
        tr = training(cvL, fold); te = test(cvL, fold);
        for k = input_keys
            key = k{1};
            Xtr = X.(key)(tr, :); Xte = X.(key)(te, :);
            for c = 1:K
                mdl  = fitglm(Xtr, W(tr, c), 'distribution', glm_distribution);
                b    = mdl.Coefficients.Estimate;
                yhat = exp([ones(sum(te), 1), Xte] * b);
                latent.(key).pR2(fold, c) = metric(W(te, c), yhat, mean(W(te, c)));
            end
        end
    end
    results_all(s_idx).latent    = latent;
    results_all(s_idx).nmf_K     = K;
    results_all(s_idx).nmf_vaf   = vaf_curve;
end

%% =====================  Pooled statistics  =============================
%  Pool neurons (or latent components) across all sessions, exactly as in the
%  main paper. For each pair we report the paired test, p-value and the
%  rank-biserial effect size (rrb), matching the paper's methodology.

fprintf('\n================  REBUTTAL SUMMARY  ================\n');

% ---- (R1a) population fraction significant, pooled across sessions ----
keys_s = results_all(1).sig.keys;
fprintf('\n[R1a] Fraction of the recorded population with a significant Poisson fit\n');
fprintf('      (deviance/LR test vs intercept-only, FDR-corrected, alpha=%.2f):\n', alpha_sig);
nU = 0; wfrac = zeros(1, numel(keys_s)); wunion = 0;
for s_idx = 1:length(results_all)
    nU     = nU + results_all(s_idx).sig.n_units;
    wfrac  = wfrac  + results_all(s_idx).sig.frac       * results_all(s_idx).sig.n_units;
    wunion = wunion + results_all(s_idx).sig.frac_union * results_all(s_idx).sig.n_units;
end
wfrac = wfrac / nU; wunion = wunion / nU;
for ki = 1:numel(keys_s)
    fprintf('        %-8s : %.1f%%\n', keys_s{ki}, 100*wfrac(ki));
end
fprintf('        union    : %.1f%%   (N = %d units across %d sessions)\n', ...
    100*wunion, nU, length(results_all));

% ---- (R2) combined-kinematic comparisons on selected-unit pR2 ----
switch cfg.task
    case 'freeform'
        cmp_pairs = {                                  % {x, y, label}
            'JV','JA',      'velocity vs position';
            'KIN','JA',     'pos+vel vs position';
            'KIN','JV',     'pos+vel vs velocity';
            'EMG','KIN_PCA','EMG vs pos+vel PCs (matched)';
            'EMG','JA_PCA', 'EMG vs position PCs';
            'EMG','JV_PCA', 'EMG vs velocity PCs'};
    otherwise
        cmp_pairs = {
            'JV','JA',              'velocity vs position';
            'KIN','JA',             'pos+vel vs position';
            'KIN','JV',             'pos+vel vs velocity';
            'EMG_PCA','JA',         'EMG PCs vs position';
            'EMG_PCA','JV',         'EMG PCs vs velocity';
            'EMG_PCA_KIN','KIN',    'EMG PCs vs pos+vel (matched)'};
end

fprintf('\n[R2] Pairwise comparisons of neuron pR2 (mean over folds, pooled units):\n');
for c = 1:size(cmp_pairs, 1)
    [v1, v2] = pool_pair(results_all, 'results', cmp_pairs{c,1}, cmp_pairs{c,2});
    print_comparison(cmp_pairs{c,1}, cmp_pairs{c,2}, cmp_pairs{c,3}, v1, v2);
end

% ---- (R1b) latent-level comparison (does the encoding hold on the population?) ----
fprintf('\n[R1b] NMF latent components — pairwise comparisons (pooled components):\n');
switch cfg.task
    case 'freeform'
        lat_pairs = {'JV','JA','velocity vs position'; 'EMG','JA','EMG vs position'};
    otherwise
        lat_pairs = {'JV','JA','velocity vs position'; 'EMG_PCA','JV','EMG PCs vs velocity'};
end
for c = 1:size(lat_pairs, 1)
    [v1, v2] = pool_pair(results_all, 'latent', lat_pairs{c,1}, lat_pairs{c,2});
    print_comparison(lat_pairs{c,1}, lat_pairs{c,2}, lat_pairs{c,3}, v1, v2);
end
fprintf('      NMF ranks per session: %s\n', mat2str([results_all.nmf_K]));

%% =====================  Figures  =======================================

% --- Fig 1: fraction significant (bar) ---
figure('units','centimeters','Position',[1 1 18 10]);
bar(100*wfrac); hold on;
yline(100*wunion, '--', sprintf('union %.0f%%', 100*wunion), 'LineWidth', 1.2);
set(gca, 'XTickLabel', keys_s, 'box', 'off', 'TickDir', 'out');
ylabel('Neurons with significant fit (%)');
title(sprintf('%s — population fraction significantly encoded', char(monkey)));
ylim([0 100]);
saveas(gcf, sprintf('%s_fraction_significant.pdf', char(monkey)));

% --- Fig 2: combined kinematic model scatter (KIN vs JA, KIN vs JV, EMG vs matched) ---
figure('units','centimeters','Position',[1 1 36 12]);
combo = cmp_pairs(2:4, :);                 % the three combined-relevant pairs
for p = 1:3
    subplot(1,3,p); hold on; axis equal;
    xlim([0 0.7]); ylim([0 0.7]);
    rl = refline([1 0]); rl.Color=[.7 .7 .7]; rl.LineStyle='--'; rl.LineWidth=1.2;
    [vx, vy] = pool_pair(results_all, 'results', combo{p,1}, combo{p,2});
    plot(vx, vy, 'o', 'MarkerFaceColor', [.2 .4 .7], 'MarkerEdgeColor', [.2 .4 .7], 'MarkerSize', 5);
    xlabel(sprintf('%s pR^2', combo{p,1})); ylabel(sprintf('%s pR^2', combo{p,2}));
    title(combo{p,3}, 'FontWeight','normal');
    set(gca, 'box','off', 'TickDir','out');
end
sgtitle(sprintf('%s — combined kinematic (pos+vel) encoding', char(monkey)));
saveas(gcf, sprintf('%s_combined_kinematic_scatter.pdf', char(monkey)));

% --- Fig 3: NMF rank-selection curve (first session, illustrative) ---
figure('units','centimeters','Position',[1 1 16 10]);
vc = results_all(1).nmf_vaf;
plot(1:numel(vc), vc, '-o', 'LineWidth', 1.2); hold on;
yline(nmf_vaf_thresh, '--');
xline(results_all(1).nmf_K, ':', sprintf('K=%d', results_all(1).nmf_K));
xlabel('NMF rank K'); ylabel('Reconstruction VAF');
title(sprintf('%s — NMF rank selection (session 1)', char(monkey)));
set(gca, 'box','off', 'TickDir','out'); ylim([0 1]);
saveas(gcf, sprintf('%s_nmf_rank_selection.pdf', char(monkey)));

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
            cfg.base_path ='C:/Users/ciucci.chiara/Downloads/Server_data/';
            cfg.sessions  = {'20240117','20240118','20240119'};
            cfg.lag_bins  = struct('JA', 11, 'JV', 8, 'EMG', 3);
            cfg.task = 'freeform'; cfg.path_fmt = 'tot';
        case "Arthur_CO"
            cfg.base_path = "C:\Users\ciucci.chiara\..\Arthur_proc\CO";
            cfg.sessions  = {'053','058','068','076'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 0, 'EMG', 0);
            cfg.task = 'reach_co'; cfg.path_fmt = 'arthur_co';
        case "Greyson"
            cfg.base_path = "C:\Users\ciucci.chiara\..\Greyson";
            cfg.sessions  = {'20191216','20191217','20191218'};
            cfg.lag_bins  = struct('JA', 10, 'JV', 1, 'EMG', 0);
            cfg.task = 'wrist_co'; cfg.path_fmt = 'greyson';
            cfg.emg_exclude = {'EMG_1DI', 'EMG_APB', 'EMG_FPB'};
        otherwise
            error('Unknown monkey: %s.', monkey);
    end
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
% Extended covariate builder. In addition to the original models it adds:
%   KIN          = [position, velocity]   (each already at its own optimal lag)
%   KIN_PCA      = PCs of [pos,vel] truncated to #EMG channels (freeform)
%   EMG_PCA_KIN  = EMG PCs truncated to the combined-kinematic dim (CO)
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
            n_kin = size(data.joint_angles, 2);               % = 2
            X.JA  = data.joint_angles;
            X.JV  = data.joint_velocity_filt;
            X.KIN = [data.joint_angles, data.joint_velocity_filt];   % 4 dims
            [~, se] = pca(data.EMG);
            X.EMG_PCA     = se(:, 1:n_kin);                   % matched to JA/JV (2)
            X.EMG_PCA_KIN = se(:, 1:size(X.KIN, 2));          % matched to KIN  (4)
    end
end

function [data, mod_neu] = apply_lags(data, mod_neu, lag_bins)
% Same alignment logic as the main pipeline: each covariate leads the neural
% response by its own lag, so a combined [JA JV] model uses each variable at
% its optimal lag automatically.
    if lag_bins.JA  > 0, data.joint_angles(1:lag_bins.JA-1, :)         = []; end
    if lag_bins.JV  > 0, data.joint_velocity_filt(1:lag_bins.JV-1, :)  = []; end
    if lag_bins.EMG > 0, data.EMG(1:lag_bins.EMG-1, :)                 = []; end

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
    assert(size(data.EMG, 1)                 == n_target, 'EMG length mismatch');
    assert(size(mod_neu, 1)                  == n_target, 'mod_neu length mismatch');
end

function [K, vaf_curve] = choose_nmf_rank(Fn, Kmax, thresh, reps)
% Sweep the NMF rank and pick the smallest K whose reconstruction VAF reaches
% the threshold. NMF components are not ordered/nested (unlike PCA), so the
% rank itself is the quantity to choose; once chosen, ALL K components are
% kept and predicted. (A cross-validated reconstruction error could be used
% instead of in-sample VAF for a more conservative K.)
    Kmax = min(Kmax, size(Fn, 2) - 1);
    vaf_curve = zeros(1, Kmax);
    for k = 1:Kmax
        [W, H] = nnmf(Fn, k, 'replicates', reps, 'algorithm', 'als');
        vaf_curve(k) = compute_vaf(Fn, W*H);
    end
    K = find(vaf_curve >= thresh, 1, 'first');
    if isempty(K), K = Kmax; end
end

function [v1, v2] = pool_pair(results_all, field, k1, k2)
% Pool the mean-over-folds pR2 of two models across all sessions.
    v1 = []; v2 = [];
    for s = 1:length(results_all)
        R = results_all(s).(field);
        if isfield(R, k1) && isfield(R, k2)
            v1 = [v1, mean(R.(k1).pR2, 1)];
            v2 = [v2, mean(R.(k2).pR2, 1)];
        end
    end
end

function print_comparison(k1, k2, label, v1, v2)
% Paired test (AD-normality -> t-test or Wilcoxon) + rank-biserial effect size.
    if isempty(v1) || isempty(v2)
        fprintf('   %-30s : (models not present)\n', label); return;
    end
    if adtest(v1') || adtest(v2')
        p = signrank(v1', v2'); test = 'Wilcoxon';
    else
        [~, p] = ttest(v1', v2'); test = 't-test';
    end
    rrb = rank_biserial(v1', v2');
    fprintf('   %-30s : %-9s p=%.3e  rrb=%+.2f  [%s>%s by mean: %.4f vs %.4f, N=%d] %s\n', ...
        label, test, p, rrb, k1, k2, mean(v1), mean(v2), numel(v1), sig_label(p));
end

function r = rank_biserial(x, y)
% Rank-biserial correlation for the paired Wilcoxon signed-rank test, matching
% the paper: r = (W+ - W-) / (W+ + W-).
    d = x - y; d = d(d ~= 0);
    if isempty(d), r = 0; return; end
    ar = tiedrank(abs(d));
    Wp = sum(ar(d > 0)); Wm = sum(ar(d < 0));
    r = (Wp - Wm) / (Wp + Wm);
end

function q = bh_fdr(p)
% Benjamini-Hochberg FDR-adjusted p-values.
    p = p(:); m = numel(p);
    [ps, idx] = sort(p);
    q_ord = ps .* m ./ (1:m)';
    q_ord = min(1, flipud(cummin(flipud(q_ord))));
    q = zeros(size(p)); q(idx) = q_ord;
end

function lbl = sig_label(p)
    if     p < 0.001, lbl = '***';
    elseif p < 0.01,  lbl = '**';
    elseif p < 0.05,  lbl = '*';
    else,             lbl = 'n.s.';
    end
end
