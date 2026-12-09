%% Figure 4 — optimal lag distributions for each signal type and task
%  Grasp (PO = "Pop", TO = "Tot"), wrist (GR = "Greyson") and reach
%  (AR = "Arthur_CO"); joint angles, joint velocities and EMG.
%
%  Runs Lag_analysis/Best_lags_computation.m for each monkey. Written to the
%  output folder of paths.txt:
%    <monkey>_best_lag_histograms.pdf/.fig   histograms of the best lag per neuron
%    Best_lags_computation_<monkey>.log       mode [IQR] of each distribution; the
%                                             modes are the lags used in all later analyses

for m = ["Pop", "Tot", "Greyson", "Arthur_CO"]
    run_script('Lag_analysis/Best_lags_computation.m', m);
end
