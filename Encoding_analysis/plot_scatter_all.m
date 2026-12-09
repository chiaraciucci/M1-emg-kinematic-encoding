%% Multi-Monkey Scatter Plot — Loads Pre-Computed Encoding Results
%  Generates a 3×3 scatter grid (rows = body segment, cols = comparisons)
%  and a separate Chewie/Mihili CO panel.
%
%  Grid layout:
%    Row 1 (Arm):  Arthur_CO — center-out reach
%    Row 2 (Wrist): Greyson  — center-out wrist
%    Row 3 (Hand):  Pop, Tot — freeform grasp
%
%  Column layout depends on row:
%    Arm/Wrist (CO tasks):  Vel vs Pos | EMG PCs vs Pos | EMG PCs vs Vel
%    Hand (Freeform):       JV vs JA   | EMG vs JA PCs  | EMG vs JV PCs

clear; clc; close all;

%% ============================  Data Paths  ==============================

results_dir = paths_config('output');   % where glm_encoding_all_monkeys.m and glm_encoding_chewie_mihili.m save

task_paths.CO = { fullfile(results_dir, "Arthur_CO_encoding.mat") };
task_paths.WM = { fullfile(results_dir, "Greyson_encoding.mat") };
task_paths.FR = { fullfile(results_dir, "Pop_encoding.mat"), ...
                  fullfile(results_dir, "Tot_encoding.mat") };

chewie_mihili_paths = {
    fullfile(results_dir, "Mihili_encoding.mat"), ...
    fullfile(results_dir, "Chewie_encoding.mat")  ...
};

%% ==========================  Visual Settings  ===========================

monkey_colors = struct( ...
    'Pop',     [228  26  28]/255, ...
    'Tot',     [ 77 175  74]/255, ...
    'Arthur',  [ 55 126 184]/255, ...
    'Greyson', [152  78 163]/255, ...
    'Chewie',  [ 78  20 140]/255, ...
    'Mihili',  [129 178 154]/255, ...
    'Unknown', [0.4 0.4 0.4]);

mark_size = 6;
label_fs  = 14;
tick_fs   = 14;
min_pl    = -0.015;
max_pl    = 0.6;

%% ====================  Figure 1: 3×3 Grid  =============================
% Skipped until glm_encoding_all_monkeys.m has saved the results of all four monkeys.
if all(cellfun(@isfile, [task_paths.CO, task_paths.WM, task_paths.FR]))

% Row mapping: CO→1 (Arm), WM→2 (Wrist), FR→3 (Hand)
tasks      = {'CO', 'WM', 'FR'};
row_labels = {'Arm', 'Wrist', 'Hand'};

fig1 = figure('units', 'centimeters', 'Position', [1 1 36 40]);

% --- Initialise all 9 subplots ---
for r = 1:3
    for c = 1:3
        ax = subplot(3, 3, (r-1)*3 + c); hold on;
        axis equal;
        xlim([min_pl max_pl]); ylim([min_pl max_pl]);

        medi = refline([1 0]);
        medi.Color = [.7 .7 .7]; medi.LineStyle = '--'; medi.LineWidth = 1.5;

        set(ax, 'box', 'off', 'TickDir', 'out', 'TickLength', [0.025 0.025], ...
            'LineWidth', 1, 'FontSize', tick_fs);
        xticks([0 0.3 0.6]); yticks([0 0.3 0.6]);
    end
end

% --- Plot data ---
monkey_entries = {};
monkey_handles = [];

for t = 1:numel(tasks)
    task = tasks{t};
    row  = t;

    if ~isfield(task_paths, task), continue; end
    paths = task_paths.(task);

    for s = 1:numel(paths)
        loaded = load(paths{s});
        monkey = identify_monkey(paths{s});
        color  = monkey_colors.(monkey);

        % Track legend entries
        if ~ismember(monkey, monkey_entries)
            monkey_entries{end+1} = monkey;
            subplot(3, 3, 1);
            monkey_handles(end+1) = plot(NaN, NaN, 'o', ...
                'MarkerEdgeColor', color, 'MarkerFaceColor', color, ...
                'MarkerSize', mark_size*2);
        end

        for rr = 1:numel(loaded.results_all)
            R = loaded.results_all(rr).results;

            % --- Column 1: Velocity vs Position ---
            subplot(3, 3, (row-1)*3 + 1);
            plot(mean(R.JV.pR2, 1), mean(R.JA.pR2, 1), 'o', ...
                'MarkerEdgeColor', color, 'MarkerFaceColor', color, 'MarkerSize', mark_size);

            % --- Column 2: EMG(-variant) vs Position(-variant) ---
            subplot(3, 3, (row-1)*3 + 2);
            [x2, y2] = get_scatter_pair(R, task, 'emg_vs_pos');
            if ~isempty(x2)
                plot(x2, y2, 'o', 'MarkerEdgeColor', color, ...
                    'MarkerFaceColor', color, 'MarkerSize', mark_size);
            end

            % --- Column 3: EMG(-variant) vs Velocity(-variant) ---
            subplot(3, 3, (row-1)*3 + 3);
            [x3, y3] = get_scatter_pair(R, task, 'emg_vs_vel');
            if ~isempty(x3)
                plot(x3, y3, 'o', 'MarkerEdgeColor', color, ...
                    'MarkerFaceColor', color, 'MarkerSize', mark_size);
            end
        end
    end
end

% --- Axis labels ---
% Arm (row 1, CO task)
subplot(3,3,1);
xlabel('Velocity', 'FontSize', label_fs);
ylabel(sprintf('\\bf%s pR^2\\rm\nPosition', row_labels{1}), 'FontSize', label_fs, 'Interpreter', 'tex');
subplot(3,3,2);
xlabel('EMG PCs', 'FontSize', label_fs);
ylabel('Position', 'FontSize', label_fs);
subplot(3,3,3);
xlabel('EMG PCs', 'FontSize', label_fs);
ylabel('Velocity', 'FontSize', label_fs);

% Wrist (row 2, WM task)
subplot(3,3,4);
xlabel('Velocity', 'FontSize', label_fs);
ylabel(sprintf('\\bf%s pR^2\\rm\nPosition', row_labels{2}), 'FontSize', label_fs, 'Interpreter', 'tex');
subplot(3,3,5);
xlabel('EMG PCs', 'FontSize', label_fs);
ylabel('Position', 'FontSize', label_fs);
subplot(3,3,6);
xlabel('EMG PCs', 'FontSize', label_fs);
ylabel('Velocity', 'FontSize', label_fs);

% Hand (row 3, FR task)
subplot(3,3,7);
xlabel('Joint velocity', 'FontSize', label_fs);
ylabel(sprintf('\\bf%s pR^2\\rm\nJoint angles', row_labels{3}), 'FontSize', label_fs, 'Interpreter', 'tex');
subplot(3,3,8);
xlabel('EMG', 'FontSize', label_fs);
ylabel('Joint angle PCs', 'FontSize', label_fs);
subplot(3,3,9);
xlabel('EMG', 'FontSize', label_fs);
ylabel('Joint velocity PCs', 'FontSize', label_fs);

% --- Apply tick styling to all axes ---
all_axes = findall(gcf, 'Type', 'axes');
for ax = all_axes'
    ax.TickDir    = 'out';
    ax.TickLength = [0.025 0.025];
    ax.LineWidth  = 1;
    xticks(ax, [0.0 0.3 0.6]);
    yticks(ax, [0.0 0.3 0.6]);
    ax.Layer    = 'bottom';
    ax.FontSize = tick_fs;
end

% --- Legend ---
ax_leg = axes('Position', [0.35 0.96 0.4 0.03], 'Visible', 'off'); hold on;
legend(ax_leg, monkey_handles, monkey_entries, ...
    'Orientation', 'horizontal', 'FontSize', label_fs, 'Box', 'off');
title(ax_leg, 'Monkey', 'FontWeight', 'bold');

saveas(fig1, 'scatter_grid_3x3.pdf');
else, warning('3x3 grid skipped: run glm_encoding_all_monkeys.m for all four monkeys first.');
end

%% ================  Figure 2: Chewie & Mihili (CO only)  =================
% Skipped until glm_encoding_chewie_mihili.m has saved the results of both monkeys.
if all(cellfun(@isfile, chewie_mihili_paths))

figure('units', 'centimeters', 'Position', [5 5 12 12]);
ax = axes; hold on;
axis equal;
xlim([min_pl max_pl]); ylim([min_pl max_pl]);

medi = refline([1 0]);
medi.Color = [.7 .7 .7]; medi.LineStyle = '--'; medi.LineWidth = 1.5;
set(ax, 'box', 'off', 'TickDir', 'out', 'TickLength', [0.025 0.025], ...
    'LineWidth', 1, 'FontSize', tick_fs);
xticks([0 0.3 0.6]); yticks([0 0.3 0.6]);

leg_h = []; leg_names = {};

for s = 1:numel(chewie_mihili_paths)
    loaded = load(chewie_mihili_paths{s});
    monkey = identify_monkey(chewie_mihili_paths{s});
    color  = monkey_colors.(monkey);

    for rr = 1:numel(loaded.results_all)
        R = loaded.results_all(rr).results;
        plot(mean(R.JV.pR2, 1), mean(R.JA.pR2, 1), 'o', ...
            'MarkerEdgeColor', color, 'MarkerFaceColor', color, 'MarkerSize', mark_size);
    end

    leg_h(end+1) = plot(NaN, NaN, 'o', ...
        'MarkerEdgeColor', color, 'MarkerFaceColor', color, 'MarkerSize', mark_size*2);
    leg_names{end+1} = monkey;
end

xlabel('Velocity', 'FontSize', label_fs);
ylabel(sprintf('\\bfCO pR^2\\rm\nPosition'), 'FontSize', label_fs, 'Interpreter', 'tex');

ax_leg = axes('Position', [0.15 0.9 0.7 0.05], 'Visible', 'off'); hold on;
legend(ax_leg, leg_h, leg_names, 'Orientation', 'horizontal', 'FontSize', label_fs, 'Box', 'off');
title(ax_leg, 'Monkey', 'FontWeight', 'bold');

saveas(gcf, 'scatter_chewie_mihili_CO.pdf');
else, warning('Chewie/Mihili panel skipped: run glm_encoding_chewie_mihili.m for both monkeys first.');
end

%% ==========================  Local Functions  ===========================

function monkey = identify_monkey(fpath)
% IDENTIFY_MONKEY  Infer monkey name from file path string.
    [~, fpath] = fileparts(string(fpath));   % file name only, so folder names cannot match
    if     contains(fpath, 'Pop',     'IgnoreCase', true), monkey = 'Pop';
    elseif contains(fpath, 'Tot',     'IgnoreCase', true), monkey = 'Tot';
    elseif contains(fpath, 'Arthur',  'IgnoreCase', true), monkey = 'Arthur';
    elseif contains(fpath, 'Greyson', 'IgnoreCase', true), monkey = 'Greyson';
    elseif contains(fpath, 'Chewie',  'IgnoreCase', true), monkey = 'Chewie';
    elseif contains(fpath, 'Mihili',  'IgnoreCase', true), monkey = 'Mihili';
    else,  monkey = 'Unknown';
    end
end

function [x, y] = get_scatter_pair(R, task, comparison)
% GET_SCATTER_PAIR  Return x/y vectors for the appropriate scatter column.
%   FR (freeform): EMG vs JA_PCA / JV_PCA (raw EMG vs truncated kin PCs)
%   CO/WM:         EMG_PCA vs JA / JV     (truncated EMG PCs vs raw kin)
    x = []; y = [];
    switch comparison
        case 'emg_vs_pos'
            if strcmp(task, 'FR')
                if isfield(R, 'EMG') && isfield(R, 'JA_PCA')
                    x = mean(R.EMG.pR2, 1);
                    y = mean(R.JA_PCA.pR2, 1);
                end
            else
                if isfield(R, 'EMG_PCA') && isfield(R, 'JA')
                    x = mean(R.EMG_PCA.pR2, 1);
                    y = mean(R.JA.pR2, 1);
                end
            end
        case 'emg_vs_vel'
            if strcmp(task, 'FR')
                if isfield(R, 'EMG') && isfield(R, 'JV_PCA')
                    x = mean(R.EMG.pR2, 1);
                    y = mean(R.JV_PCA.pR2, 1);
                end
            else
                if isfield(R, 'EMG_PCA') && isfield(R, 'JV')
                    x = mean(R.EMG_PCA.pR2, 1);
                    y = mean(R.JV.pR2, 1);
                end
            end
    end
end
