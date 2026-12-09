%% Extended Data Tables 1-2 — summary of the recorded data
%  Per session and per monkey: task, duration, number of EMG channels, recorded
%  units, units >= 1 Hz, units used and, for the reach and wrist tasks, the number
%  of movements. Implant sites (Table 1) and muscle names (Table 2) are not
%  computed by any code.
%
%  Runs data_recap.m (all six monkeys and Arthur's random-target sessions). Written
%  to <output folder of paths.txt>/data_recap_output:
%    data_recap_per_session.csv, data_recap_per_monkey.csv

run_script('data_recap.m');
