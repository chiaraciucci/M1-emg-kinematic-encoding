%% Single-neuron encoding recomputed on CURRENT data (verify Arthur etc.)
%  Reproduces the single-neuron pipeline (top-30 modulated units, Poisson GLM,
%  pseudo-R^2, 4-fold CV) on the current _proc.mat files, then runs the same
%  paired comparisons (Wilcoxon + rank-biserial) as Plot\Stats.m.
%  Grouping matches Stats.m:  FR = Pop+Tot | CO = Arthur | WM = Greyson.
%
%  Requirements: pseudoR2.m, Unit_Modulation_Check.m (Utils).

clear; clc; close all;
base   = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\NMF_top30_clean';
if ~exist(outdir,'dir'), mkdir(outdir); end

thr_fr=1; unit_num=30; n_folds=4;
metric = @(y,yhat,mu) pseudoR2(y',yhat',mu);

Mk = struct('name',{},'group',{},'base',{},'sess',{},'lag',{},'task',{},'fmt',{},'exc',{});
Mk(1)=mk("Pop","FR","C:\Users\ciucci.chiara\Downloads\Pop",{'20211108','20210814','20211105','20210712'},struct('JA',6,'JV',2,'EMG',0),"freeform","pop",{});
Mk(2)=mk("Tot","FR","C:\Users\ciucci.chiara\Downloads\Server_data",{'20240117','20240118','20240119'},struct('JA',11,'JV',8,'EMG',3),"freeform","tot",{});
Mk(3)=mk("Arthur","CO","C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO",{'053','058','068','076'},struct('JA',10,'JV',0,'EMG',0),"reach_co","arthur_co",{});
Mk(4)=mk("Greyson","WM","C:\Users\ciucci.chiara\Downloads\Greyson",{'20191216','20191217','20191218'},struct('JA',10,'JV',1,'EMG',0),"wrist_co","greyson",{'EMG_1DI','EMG_APB','EMG_FPB'});

diary(fullfile(outdir,'SingleNeuron_recompute_results.txt'));
fprintf('Single-neuron encoding (top-30, Poisson pR2) recomputed on current data | %s\n', datestr(now));

acc = struct();   % acc.(GROUP).(model) = pooled per-unit pR2
for k=1:numel(Mk)
    cfg=Mk(k); g=char(cfg.group);
    common_emgs=[];
    if ismember(cfg.task,{'wrist_co','reach_co'})
        en=cell(numel(cfg.sess),1);
        for s=1:numel(cfg.sess), d=importdata(bp(cfg,s)); en{s}=d.EMG_names(:); end
        common_emgs=en{1}; for s=2:numel(cfg.sess), common_emgs=intersect(common_emgs,en{s},'stable'); end
        if ~isempty(cfg.exc), common_emgs=setdiff(common_emgs,cfg.exc,'stable'); end
    end
    for s=1:numel(cfg.sess)
        data=importdata(bp(cfg,s));
        data=gfix(data,cfg.sess{s});
        if ~isempty(common_emgs), [~,ik]=ismember(common_emgs,data.EMG_names); data.EMG=data.EMG(:,ik); data.EMG_names=common_emgs; end
        bin=data.time_frame(2)-data.time_frame(1); T=size(data.spike_counts,1)*bin;
        fr=sum(data.smoothed_spike_counts)/T; valid=fr>=thr_fr;
        data.smoothed_spike_counts=data.smoothed_spike_counts(:,valid); data.unit_names=data.unit_names(valid);
        nk=min(unit_num,sum(valid)); idxm=Unit_Modulation_Check(data,nk,'Perc');
        mod_neu=data.smoothed_spike_counts(:,idxm);
        [data,mod_neu]=lags(data,mod_neu,cfg.lag);
        X=covs(data,cfg.task); keys=fieldnames(X)'; nU=size(mod_neu,2);
        r2=struct(); for kk=keys, r2.(kk{1})=zeros(1,nU); end
        cv=cvpartition(size(mod_neu,1),'KFold',n_folds);
        for f=1:n_folds
            tr=training(cv,f); te=test(cv,f);
            for kk=keys
                key=kk{1}; Xtr=X.(key)(tr,:); Xte=X.(key)(te,:);
                for u=1:nU
                    mdl=fitglm(Xtr,mod_neu(tr,u),'distribution','poisson');
                    b=mdl.Coefficients.Estimate; yhat=exp([ones(sum(te),1),Xte]*b);
                    r2.(key)(u)=r2.(key)(u)+metric(mod_neu(te,u),yhat,mean(mod_neu(te,u)))/n_folds;
                end
            end
        end
        for kk=keys
            key=kk{1};
            if ~isfield(acc,g)||~isfield(acc.(g),key), acc.(g).(key)=[]; end
            acc.(g).(key)=[acc.(g).(key), r2.(key)];
        end
    end
    fprintf('  %s done (%s)\n', cfg.name, g);
end

cmp.FR={{'JA','JV'},{'JA_PCA','EMG'},{'JV_PCA','EMG'}};
cmp.CO={{'JA','JV'},{'JA','EMG_PCA'},{'JV','EMG_PCA'}};
cmp.WM={{'JA','JV'},{'JA','EMG_PCA'},{'JV','EMG_PCA'}};
groups=fieldnames(cmp);
for gi=1:numel(groups)
    g=groups{gi};
    fprintf('\n========== Task: %s ==========\n', g);
    fprintf('%-12s vs %-12s | %8s | %6s | %8s | %-10s | %s\n','Model 1','Model 2','p','Signif','r_rb','Effect','Direction');
    for c=1:numel(cmp.(g))
        f1=cmp.(g){c}{1}; f2=cmp.(g){c}{2};
        if ~isfield(acc.(g),f1)||~isfield(acc.(g),f2), fprintf('%-12s vs %-12s | missing\n',f1,f2); continue; end
        x=acc.(g).(f1)'; y=acc.(g).(f2)'; n=min(numel(x),numel(y)); x=x(1:n); y=y(1:n);
        ok=~(isnan(x)|isnan(y)); x=x(ok); y=y(ok);
        p=signrank(x,y); [r,dir]=rrb(x,y);
        fprintf('%-12s vs %-12s | %8.4f | %6s | %+8.3f | %-10s | %s  [%s %.4f vs %s %.4f, N=%d]\n',...
            f1,f2,p,sl(p),r,eff(r),dir,f1,mean(x),f2,mean(y),numel(x));
    end
end
diary off; disp('SN_RECOMPUTE_DONE');

%% helpers
function s=mk(n,g,b,se,l,t,f,e), s=struct('name',n,'group',g,'base',b,'sess',{se},'lag',l,'task',t,'fmt',f,'exc',{e}); end
function dp=bp(cfg,s)
    ss=cfg.sess{s};
    switch char(cfg.fmt)
        case 'pop', dp=fullfile(cfg.base,[ss '_Pop_FR_001-s_proc.mat']);
        case 'tot', dp=fullfile(cfg.base,['Tot_' ss '_FR_001'],['Tot_' ss '_FR_001_proc.mat']);
        case 'arthur_co', dp=fullfile(cfg.base,ss,['arthur_robot' ss '_s_proc.mat']);
        case 'greyson', dp=fullfile(cfg.base,ss,[ss '_Greyson_WM_001_s_proc.mat']);
    end
end
function data=gfix(data,session)
    % Greyson session 20191218: FCR EMG channel degrades after ~100 s; keep 100-800 s.
    % Regression signals (smoothed_spike_counts, joint_*, EMG) are at ~33 ms ->
    % crop bins 3001:24000. Raw spike_counts may be 1 ms -> crop by time.
    if ~strcmp(session,'20191218'), return; end
    t0=100; t1=800; Lr=size(data.smoothed_spike_counts,1); i0=3001; i1=min(24000,Lr);
    for f={'smoothed_spike_counts','joint_angles','joint_velocity_filt','EMG'}
        fl=f{1}; if isfield(data,fl)&&size(data.(fl),1)==Lr, data.(fl)=data.(fl)(i0:i1,:); end
    end
    if isfield(data,'spike_counts')
        if size(data.spike_counts,1)==Lr, data.spike_counts=data.spike_counts(i0:i1,:);
        else, bsr=data.time_frame(2)-data.time_frame(1); j0=round(t0/bsr)+1; j1=min(round(t1/bsr),size(data.spike_counts,1)); data.spike_counts=data.spike_counts(j0:j1,:); end
    end
    fprintf('  [Greyson fix] 20191218 kept %g-%g s (reg bins %d:%d, %d bins)\n',t0,t1,i0,i1,i1-i0+1);
end
function X=covs(data,task)
    switch char(task)
        case 'freeform'
            ne=size(data.EMG,2); X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; X.EMG=data.EMG;
            [~,a]=pca(zscore(data.joint_angles)); X.JA_PCA=a(:,1:ne);
            [~,v]=pca(zscore(data.joint_velocity_filt)); X.JV_PCA=v(:,1:ne);
        otherwise
            nk=size(data.joint_angles,2); X.JA=data.joint_angles; X.JV=data.joint_velocity_filt;
            [~,e]=pca(data.EMG); X.EMG_PCA=e(:,1:nk);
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
function [r,dir]=rrb(x,y)
    d=x-y; d=d(d~=0); ar=tiedrank(abs(d)); Wp=sum(ar(d>0)); Wm=sum(ar(d<0));
    r=(Wp-Wm)/(Wp+Wm); if r>0,dir='X > Y'; elseif r<0,dir='Y > X'; else,dir='='; end
end
function e=eff(r), r=abs(r); if r<0.1,e='Negligible';elseif r<0.3,e='Small';elseif r<0.5,e='Medium';else,e='Large';end; end
function l=sl(p), if p<0.001,l='***';elseif p<0.01,l='**';elseif p<0.05,l='*';else,l='n.s.';end; end
