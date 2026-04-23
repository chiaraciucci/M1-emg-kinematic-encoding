function [spike_counts,new_xds] = bin_spikes_camera33_EMG(xds, bin_size, varargin)
%funzione uguale a bin_spikes con aggiunta del confronto tra lunghezza
%vettori
optargin = numel(varargin);
mode = 'center';
if optargin > 0
    mode = 'left';
end
disp(['The new bin size is ', num2str(bin_size), ' s']) 
spike_counts = [];       
if mode == 'center'
    bins = xds.time_frame(1) - bin_size/2:bin_size:xds.time_frame(end) + bin_size/2;
elseif mode == 'left'
    bins = xds.time_frame(1):bin_size:xds.time_frame(end);
end
for i=1:length(xds.spikes)
    bb = xds.spikes{i};
    [out,edges] = histcounts(bb,bins);
    spike_counts = [spike_counts, out'];
end

time_frame = bins(2:end)';
new_xds=xds;
new_xds.bin_width=bin_size;
new_xds.time_frame=time_frame;
new_xds.spike_counts=spike_counts;

if xds.has_EMG==true && length(spike_counts)> length(xds.EMG)
    n_rem=length(spike_counts)-length(xds.EMG);
    new_xds.spike_counts(length(spike_counts)-n_rem+1:length(spike_counts),:)=[];
    spike_counts=new_xds.spike_counts;
    
end 

if isfield(xds, 'has_kin') &&  xds.has_kin==true && length(spike_counts)> length(xds.joint_angle_time_frame)
    n_rem=length(spike_counts)-length(xds.joint_angle_time_frame);
    new_xds.spike_counts(length(spike_counts)-n_rem+1:length(spike_counts),:)=[];
    spike_counts=new_xds.spike_counts;
end
end