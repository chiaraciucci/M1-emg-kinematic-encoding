%% Results text — conditional dispersion phi of the GLM residuals
%  "phi diverged only slightly from 1 in our data (median 0.80-1.15 across datasets)".
%  phi = sum((y - mu).^2 ./ mu) / (n - k) for each neuron and model; the script also
%  reports Fano factors and the fraction of significant fits with a quasi-Poisson
%  correction. All units >= 1 Hz; Greyson session 20191218 limited to 100-800 s.
%
%  Runs Dispersion_analysis/disp_core.m. Written to the output folder of paths.txt:
%    Dispersion_core_results.txt                    median phi per monkey and model
%    Fig_windowed_Fano.svg/.pdf, Fig_dispersion_vs_rate.svg/.pdf

run_script('Dispersion_analysis/disp_core.m');
