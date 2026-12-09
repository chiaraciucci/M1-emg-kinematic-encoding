%% R1a combined — how many neurons of the whole population correlate with the task
%  For every unit above the firing-rate threshold (whole population, not the 30):
%    1) fit the full Poisson GLM (firing ~ movement covariates)
%    2) compare it to the intercept-only (mean-firing) model with devianceTest
%    3) FDR-correct across units; a unit "correlates" if q < 0.05
%  Runs all 4 monkeys and makes ONE combined figure + a results table.

clear; clc; close all;
base   = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\NMF_top30_clean';
if ~exist(outdir,'dir'), mkdir(outdir); end

thr_fr=1; alpha_sig=0.05;

Mk = struct('name',{},'base',{},'sess',{},'lag',{},'task',{},'fmt',{},'exc',{});
Mk(1)=mk("Pop","C:\Users\ciucci.chiara\Downloads\Pop",{'20211108','20210814','20211105','20210712'},struct('JA',6,'JV',2,'EMG',0),"freeform","pop",{});
Mk(2)=mk("Tot","C:\Users\ciucci.chiara\Downloads\Server_data",{'20240117','20240118','20240119'},struct('JA',11,'JV',8,'EMG',3),"freeform","tot",{});
Mk(3)=mk("Arthur","C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO",{'053','058','068','076'},struct('JA',10,'JV',0,'EMG',0),"reach_co","arthur_co",{});
Mk(4)=mk("Greyson","C:\Users\ciucci.chiara\Downloads\Greyson",{'20191216','20191217','20191218'},struct('JA',10,'JV',1,'EMG',0),"wrist_co","greyson",{'EMG_1DI','EMG_APB','EMG_FPB'});

slots = {'Position','Velocity','EMG','Combined'};    % display names
FRAC  = nan(numel(Mk),4);   % monkey x [pos vel emg combined]
UNION = nan(numel(Mk),1); NTOT = nan(numel(Mk),1);

diary(fullfile(outdir,'R1a_combined_results.txt'));
fprintf('How many neurons of the whole population correlate with the task (Poisson GLM vs mean, FDR<%.2f)\n%s\n',alpha_sig,datestr(now));

for k=1:numel(Mk)
    cfg=Mk(k);
    common_emgs=[];
    if ismember(cfg.task,{'wrist_co','reach_co'})
        en=cell(numel(cfg.sess),1);
        for s=1:numel(cfg.sess), d=importdata(bp(cfg,s)); en{s}=d.EMG_names(:); end
        common_emgs=en{1}; for s=2:numel(cfg.sess), common_emgs=intersect(common_emgs,en{s},'stable'); end
        if ~isempty(cfg.exc), common_emgs=setdiff(common_emgs,cfg.exc,'stable'); end
    end
    if strcmp(cfg.task,'freeform'), keys={'JA','JV','EMG','KIN'}; else, keys={'JA','JV','EMG_PCA','KIN'}; end

    sig_pool=[]; % rows=units, cols=4 models (logical significant)
    for s=1:numel(cfg.sess)
        data=importdata(bp(cfg,s));
        if ~isempty(common_emgs), [~,ik]=ismember(common_emgs,data.EMG_names); data.EMG=data.EMG(:,ik); data.EMG_names=common_emgs; end
        bin=data.time_frame(2)-data.time_frame(1); T=size(data.spike_counts,1)*bin;
        fr=sum(data.smoothed_spike_counts)/T; valid=fr>=thr_fr;
        data.smoothed_spike_counts=data.smoothed_spike_counts(:,valid);
        dummy=zeros(size(data.smoothed_spike_counts,1),1);
        [data,~]=lags(data,dummy,cfg.lag); neu=data.smoothed_spike_counts;
        X=covs(data,cfg.task);
        nU=size(neu,2); pmat=nan(nU,4);
        for ki=1:4
            Xk=X.(keys{ki});
            for u=1:nU
                try
                    mdl=fitglm(Xk,neu(:,u),'distribution','poisson');
                    dt=devianceTest(mdl); pmat(u,ki)=dt.pValue(end);
                catch, pmat(u,ki)=NaN; end
            end
        end
        sig=false(nU,4);
        for ki=1:4
            pv=pmat(:,ki); ok=~isnan(pv); q=bh_fdr(pv(ok));
            tmp=false(nU,1); tmp(ok)=q<alpha_sig; sig(:,ki)=tmp;
        end
        sig_pool=[sig_pool; sig]; %#ok
    end
    FRAC(k,:)=100*mean(sig_pool,1); UNION(k)=100*mean(any(sig_pool,2)); NTOT(k)=size(sig_pool,1);
    fprintf('  %-8s (N=%d): Pos %.0f%%  Vel %.0f%%  EMG %.0f%%  Comb %.0f%%  | union %.1f%%\n',...
        char(cfg.name),NTOT(k),FRAC(k,1),FRAC(k,2),FRAC(k,3),FRAC(k,4),UNION(k));
end
diary off;

%% ===================== Combined figure =====================
mcol=[.85 .62 .15; .20 .50 .78; .82 .33 .22; .45 .45 .45];  % pos vel emg combined
figure('units','centimeters','Position',[1 1 30 15]);
hold on;
b=bar(FRAC,'grouped','EdgeColor','none');
for i=1:4, b(i).FaceColor=mcol(i,:); end
ng=numel(Mk); nb=4; gw=0.8;
for k=1:ng
    % union marker (black diamond + short line spanning the group)
    xl=k-gw/2; xr=k+gw/2;
    plot([xl xr],[UNION(k) UNION(k)],'k--','LineWidth',1.1);
    plot(k,UNION(k),'kd','MarkerFaceColor','k','MarkerSize',7);
    text(k,UNION(k)+2.5,sprintf('union %.0f%%',UNION(k)),'HorizontalAlignment','center','FontSize',9,'FontWeight','bold');
end
ylim([0 110]); yticks(0:20:100);
set(gca,'XTick',1:ng,'XTickLabel',arrayfun(@(k) sprintf('%s (N=%d)',char(Mk(k).name),NTOT(k)),1:ng,'uni',0),...
    'box','off','TickDir','out','FontSize',11);
ylabel('Neurons with significant fit (%)','FontSize',12);
legend(b,slots,'Location','southoutside','Orientation','horizontal','Box','off');
title({'How many neurons of the whole population correlate with the task?',...
    'Full Poisson GLM vs intercept-only (mean) model, deviance test, FDR<0.05'},'FontSize',12,'FontWeight','normal');
saveas(gcf,fullfile(outdir,'R1a_combined_population_significance.svg'));
disp('R1A_COMBINED_DONE');

%% helpers
function s=mk(n,b,se,l,t,f,e), s=struct('name',n,'base',b,'sess',{se},'lag',l,'task',t,'fmt',f,'exc',{e}); end
function dp=bp(cfg,s)
    ss=cfg.sess{s};
    switch char(cfg.fmt)
        case 'pop', dp=fullfile(cfg.base,[ss '_Pop_FR_001-s_proc.mat']);
        case 'tot', dp=fullfile(cfg.base,['Tot_' ss '_FR_001'],['Tot_' ss '_FR_001_proc.mat']);
        case 'arthur_co', dp=fullfile(cfg.base,ss,['arthur_robot' ss '_s_proc.mat']);
        case 'greyson', dp=fullfile(cfg.base,ss,[ss '_Greyson_WM_001_s_proc.mat']);
    end
end
function X=covs(data,task)
    switch char(task)
        case 'freeform'
            X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; X.EMG=data.EMG;
            X.KIN=[data.joint_angles, data.joint_velocity_filt];
        otherwise
            nk=size(data.joint_angles,2); X.JA=data.joint_angles; X.JV=data.joint_velocity_filt;
            [~,e]=pca(data.EMG); X.EMG_PCA=e(:,1:nk); X.KIN=[data.joint_angles, data.joint_velocity_filt];
    end
end
function [data,neu]=lags(data,neu,l)
    if l.JA>0,data.joint_angles(1:l.JA-1,:)=[];end
    if l.JV>0,data.joint_velocity_filt(1:l.JV-1,:)=[];end
    if l.EMG>0,data.EMG(1:l.EMG-1,:)=[];end
    ml=max([l.JA,l.JV,l.EMG]);
    if ml>0,nt=ml-1; neu(end-nt+1:end,:)=[]; data.smoothed_spike_counts(end-nt+1:end,:)=[]; end
    n=size(data.smoothed_spike_counts,1);
    for f={'joint_velocity_filt','EMG','joint_angles'}, fl=f{1}; ex=size(data.(fl),1)-n; if ex>0,data.(fl)(end-ex+1:end,:)=[];end; end
end
function q=bh_fdr(p)
    p=p(:); m=numel(p); [ps,idx]=sort(p);
    q_ord=ps.*m./(1:m)'; q_ord=min(1,flipud(cummin(flipud(q_ord))));
    q=zeros(size(p)); q(idx)=q_ord;
end
