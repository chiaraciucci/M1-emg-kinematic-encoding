%% Extended Data Figure 2 — position vs velocity encoding in monkeys CH and MH
%  Reach-task monkeys without EMG implants (CH = "Chewie", MH = "Mihili").
%
%  1. Encoding_analysis/glm_encoding_chewie_mihili.m for each monkey:
%       <monkey>_encoding.mat, <monkey>_JV_vs_JA.pdf, <monkey>_JA/JV_timeseries.pdf,
%       glm_encoding_chewie_mihili_<monkey>.log (velocity vs position test)
%  2. Encoding_analysis/plot_scatter_all.m: scatter_chewie_mihili_CO.pdf, both
%       monkeys in one panel. It also redraws the Figure 5 grid if the results of
%       fig5_encoding_accuracy.m are present, and skips it otherwise.
%  All files are written to the output folder of paths.txt.

for m = ["Chewie", "Mihili"]
    run_script('Encoding_analysis/glm_encoding_chewie_mihili.m', m);
end
run_script('Encoding_analysis/plot_scatter_all.m');
