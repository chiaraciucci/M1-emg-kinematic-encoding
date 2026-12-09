%% Extended Data Figure 1 — fraction of neurons significantly fit by each input
%  Poisson GLM vs intercept-only model (deviance test, FDR < 0.05), for the whole
%  population above 1 Hz and for the 30 most modulated units used in the paper.
%
%  Runs Encoding_analysis/r1a_pop_vs_top30.m. Written to the output folder of paths.txt:
%    R1a_pop_vs_top30.svg            the figure
%    R1a_pop_vs_top30_results.txt    percentages per monkey and input (quoted in the Results)

run_script('Encoding_analysis/r1a_pop_vs_top30.m');
