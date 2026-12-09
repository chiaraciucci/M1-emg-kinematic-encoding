%% Figure 5 — encoding accuracy (pR2) of the different inputs, by task
%  Rows: grasp (PO, TO), wrist (GR), reach (AR). Columns: position vs velocity,
%  position vs EMG, velocity vs EMG (PCs of the higher-dimensional input).
%
%  1. Encoding_analysis/glm_encoding_all_monkeys.m for each monkey:
%       <monkey>_encoding.mat (pR2 of every model), <monkey>_scatter_pR2.pdf,
%       glm_encoding_all_monkeys_<monkey>.log (pairwise tests)
%  2. Encoding_analysis/plot_scatter_all.m: scatter_grid_3x3.pdf, the nine panels
%       (rows ordered arm, wrist, hand). Its Chewie/Mihili panel is Extended
%       Data Figure 2 and is skipped until ed_fig2_chewie_mihili.m has been run.
%  3. Encoding_analysis/singleneuron_recompute.m: SingleNeuron_recompute_results.txt,
%       the Wilcoxon p and rank-biserial r quoted in the Results. Unlike step 1,
%       it limits Greyson session 20191218 to 100-800 s.
%  All files are written to the output folder of paths.txt.

for m = ["Pop", "Tot", "Greyson", "Arthur_CO"]
    run_script('Encoding_analysis/glm_encoding_all_monkeys.m', m);
end
run_script('Encoding_analysis/plot_scatter_all.m');
run_script('Encoding_analysis/singleneuron_recompute.m');
