%% Extended Data Figure 4 — EMG vs a combined position + velocity model
%  Kinematic model with position and velocity together, each at its own optimal
%  lag, compared with EMG (number of EMG PCs matched to the kinematic inputs).
%
%  Runs Encoding_analysis/glm_R2_combined_kinematic.m for each monkey. Written to
%  the output folder of paths.txt:
%    <monkey>_R2_combined_kinematic.svg        scatter plots
%    glm_R2_combined_kinematic_<monkey>.log    tests
%  This script limits Greyson session 20191218 to 100-800 s.

for m = ["Pop", "Tot", "Greyson", "Arthur_CO"]
    run_script('Encoding_analysis/glm_R2_combined_kinematic.m', m);
end
