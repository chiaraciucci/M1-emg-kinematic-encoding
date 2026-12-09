%% PCA + linear encoding on the whole population (fr >= 1 Hz, first 30 PCs)
%  Population latent analysis WITHOUT modulation selection: PCA is applied to
%  every unit above the firing-rate threshold, the first 30 principal components
%  are kept, and the SAME encoding models are fit to each PC with a LINEAR model
%  (ordinary cross-validated R^2 -- appropriate because PCs are signed).
%
%  Pop and Tot are analysed together as one "Hand" group (both are hand
%  movements); in the scatter their PCs are drawn in two different colours.
%  Arthur (reach) and Greyson (wrist) are analysed separately.
%
%  Requirements: none beyond the Statistics & ML Toolbox (pca, zscore, fitlm-free).

clear; clc; close all;

base   = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\NMF_top30_clean';
if ~exist(outdir,'dir'), mkdir(outdir); end

thr_fr = 1;      % minimum firing rate (Hz)
n_pcs  = 30;     % first N principal components
n_folds = 4;

R2 = @(y,yhat) 1 - sum((y-yhat).^2) / sum((y-mean(y)).^2);   % ordinary R^2

% --- monkeys (name, group, plot colour, base, sessions, lags, task, fmt, emg_exclude) ---
Mk = struct('name',{},'group',{},'col',{},'base',{},'sess',{},'lag',{},'task',{},'fmt',{},'exc',{});
Mk(1) = m("Pop","Hand",[.20 .45 .75],"C:\Users\ciucci.chiara\Downloads\Pop",{'20211108','20210814','20211105','20210712'},struct('JA',6,'JV',2,'EMG',0),"freeform","pop",{});
Mk(2) = m("Tot","Hand",[.90 .50 .10],"C:\Users\ciucci.chiara\Downloads\Server_data",{'20240117','20240118','20240119'},struct('JA',11,'JV',8,'EMG',3),"freeform","tot",{});
Mk(3) = m("Arthur","Arthur",[.85 .40 .10],"C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO",{'053','058','068','076'},struct('JA',10,'JV',0,'EMG',0),"reach_co","arthur_co",{});
Mk(4) = m("Greyson","Greyson",[.85 .40 .10],"C:\Users\ciucci.chiara\Downloads\Greyson",{'20191216','20191217','20191218'},struct('JA',10,'JV',1,'EMG',0),"wrist_co","greyson",{'EMG_1DI','EMG_APB','EMG_FPB'});

%% ===================== Per-monkey computation =====================
res = struct('name',{},'group',{},'col',{},'task',{},'sess',{});
diary(fullfile(outdir,'PCA_linear_results.txt'));
fprintf('PCA + linear encoding | all units (fr>=%g Hz), first %d PCs | generated %s\n', thr_fr, n_pcs, datestr(now));

for k = 1:numel(Mk)
    cfg = Mk(k);
    fprintf('\n================= %s (%s) =================\n', cfg.name, cfg.task);

    common_emgs = [];
    if ismember(cfg.task, {'wrist_co','reach_co'})
        en = cell(numel(cfg.sess),1);
        for s=1:numel(cfg.sess), d=importdata(build_path(cfg,s)); en{s}=d.EMG_names(:); end
        common_emgs = en{1};
        for s=2:numel(cfg.sess), common_emgs=intersect(common_emgs,en{s},'stable'); end
        if ~isempty(cfg.exc), common_emgs=setdiff(common_emgs,cfg.exc,'stable'); end
    end

    S = struct('R2',{},'npc',{},'vexp',{},'nunits',{});
    for s = 1:numel(cfg.sess)
        data = importdata(build_path(cfg,s));
        if ~isempty(common_emgs)
            [~,ik]=ismember(common_emgs,data.EMG_names); data.EMG=data.EMG(:,ik); data.EMG_names=common_emgs;
        end
        bin=data.time_frame(2)-data.time_frame(1); T=size(data.spike_counts,1)*bin;
        fr=sum(data.smoothed_spike_counts)/T; valid=fr>=thr_fr;
        data.smoothed_spike_counts=data.smoothed_spike_counts(:,valid);
        neu=data.smoothed_spike_counts;
        [data,neu]=apply_lags(data,neu,cfg.lag);
        X=build_covariates_ext(data,cfg.task);

        % --- PCA on all units (z-scored so no single neuron dominates) ---
        Z=zscore(neu); Z=Z(:,all(isfinite(Z),1));           % drop any constant column
        [~,score,~,~,explained]=pca(Z);
        npc=min(n_pcs,size(score,2));
        vexp=sum(explained(1:npc));
        Sc=score(:,1:npc);

        % --- linear CV encoding of each PC ---
        keys=fieldnames(X)';
        r2=struct(); for kk=keys, r2.(kk{1})=nan(1,npc); end
        cv=cvpartition(size(Sc,1),'KFold',n_folds);
        for pc=1:npc
            y=Sc(:,pc);
            for kk=keys
                key=kk{1}; Xk=X.(key); rf=nan(n_folds,1);
                for f=1:n_folds
                    tr=training(cv,f); te=test(cv,f);
                    b=[ones(sum(tr),1) Xk(tr,:)]\y(tr);
                    yhat=[ones(sum(te),1) Xk(te,:)]*b;
                    rf(f)=R2(y(te),yhat);
                end
                r2.(key)(pc)=mean(rf);
            end
        end
        S(s).R2=r2; S(s).npc=npc; S(s).vexp=vexp; S(s).nunits=size(neu,2);
        fprintf('  %-9s | units=%d | PCs=%d | variance explained by %d PCs = %.1f%%\n',...
            cfg.sess{s}, size(neu,2), npc, npc, vexp);
    end
    ve=[S.vexp];
    fprintf('  --> %s: variance explained by first %d PCs = %.1f%% (%.1f-%.1f across sessions)\n',...
        cfg.name, n_pcs, mean(ve), min(ve), max(ve));
    res(k).name=char(cfg.name); res(k).group=char(cfg.group); res(k).col=cfg.col; res(k).task=char(cfg.task); res(k).sess=S;
end

%% ===================== Group stats + plots =====================
groups = unique({res.group},'stable');
for g = 1:numel(groups)
    gi = find(strcmp({res.group},groups{g}));
    task = res(gi(1)).task;
    if strcmp(task,'freeform')
        pairs = {'JV','JA','velocity vs position'; 'EMG','JA_PCA','EMG vs position PCs'; 'EMG','JV_PCA','EMG vs velocity PCs'};
    else
        pairs = {'JV','JA','velocity vs position'; 'EMG_PCA','JA','EMG vs position'; 'EMG_PCA','JV','EMG vs velocity'};
    end

    fprintf('\n=================== GROUP: %s ===================\n', groups{g});

    % gather all vals for axis scaling
    allv=[];
    for c=1:size(pairs,1)
        [vx,vy,~]=pool_pair(res(gi),pairs{c,1},pairs{c,2});
        allv=[allv, vx, vy]; %#ok
    end
    hi=max(0.2, ceil(max(allv)*10)/10); lo=min(0, floor(min(allv)*10)/10);

    figure('units','centimeters','Position',[1 1 36 12]);
    for c=1:size(pairs,1)
        [vx,vy,cols]=pool_pair(res(gi),pairs{c,1},pairs{c,2});
        subplot(1,3,c); hold on; axis equal; xlim([lo hi]); ylim([lo hi]);
        rl=refline([1 0]); rl.Color=[.7 .7 .7]; rl.LineStyle='--'; rl.LineWidth=1.2;
        scatter(vx,vy,26,cols,'filled','MarkerEdgeColor','none');
        xlabel(sprintf('%s R^2',pairs{c,1})); ylabel(sprintf('%s R^2',pairs{c,2}));
        title(pairs{c,3},'FontWeight','normal'); set(gca,'box','off','TickDir','out');
        [p,test,rrb,m1,m2,N]=cmp(vx,vy);
        fprintf('   %-28s : %-9s p=%.3e rrb=%+.2f [%s %.4f vs %s %.4f, N=%d] %s\n',...
            pairs{c,3},test,p,rrb,pairs{c,1},m1,pairs{c,2},m2,N,siglab(p));
    end
    % 2-colour legend for the pooled Hand group
    if numel(gi)>1
        hleg=gobjects(numel(gi),1);
        for j=1:numel(gi), hleg(j)=plot(nan,nan,'o','MarkerFaceColor',res(gi(j)).col,'MarkerEdgeColor','none'); end
        legend(hleg,{res(gi).name},'Location','northwest','Box','off');
    end
    sgtitle(sprintf('%s — PCA (first %d PCs) + linear encoding', groups{g}, n_pcs));
    saveas(gcf, fullfile(outdir, sprintf('%s_PCA_linear_encoding.svg', groups{g})));
end
diary off;
disp('PCA_LINEAR_DONE');

%% ===================== local functions =====================
function s=m(name,group,col,base,sess,lag,task,fmt,exc)
    s=struct('name',name,'group',group,'col',col,'base',base,'sess',{sess},'lag',lag,'task',task,'fmt',fmt,'exc',{exc});
end
function dp=build_path(cfg,s)
    ss=cfg.sess{s};
    switch char(cfg.fmt)
        case 'pop',       dp=fullfile(cfg.base,[ss '_Pop_FR_001-s_proc.mat']);
        case 'tot',       dp=fullfile(cfg.base,['Tot_' ss '_FR_001'],['Tot_' ss '_FR_001_proc.mat']);
        case 'arthur_co', dp=fullfile(cfg.base,ss,['arthur_robot' ss '_s_proc.mat']);
        case 'greyson',   dp=fullfile(cfg.base,ss,[ss '_Greyson_WM_001_s_proc.mat']);
    end
end
function X=build_covariates_ext(data,task)
    switch char(task)
        case 'freeform'
            n_emg=size(data.EMG,2);
            X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; X.EMG=data.EMG;
            [~,sja]=pca(zscore(data.joint_angles));        X.JA_PCA=sja(:,1:n_emg);
            [~,sjv]=pca(zscore(data.joint_velocity_filt)); X.JV_PCA=sjv(:,1:n_emg);
        otherwise
            n_kin=size(data.joint_angles,2);
            X.JA=data.joint_angles; X.JV=data.joint_velocity_filt;
            [~,se]=pca(data.EMG);   X.EMG_PCA=se(:,1:n_kin);
    end
end
function [data,neu]=apply_lags(data,neu,lag)
    if lag.JA>0,  data.joint_angles(1:lag.JA-1,:)=[]; end
    if lag.JV>0,  data.joint_velocity_filt(1:lag.JV-1,:)=[]; end
    if lag.EMG>0, data.EMG(1:lag.EMG-1,:)=[]; end
    ml=max([lag.JA,lag.JV,lag.EMG]);
    if ml>0, nt=ml-1; neu(end-nt+1:end,:)=[]; data.smoothed_spike_counts(end-nt+1:end,:)=[]; end
    n=size(data.smoothed_spike_counts,1);
    for f={'joint_velocity_filt','EMG','joint_angles'}
        fl=f{1}; ex=size(data.(fl),1)-n; if ex>0, data.(fl)(end-ex+1:end,:)=[]; end
    end
end
function [v1,v2,cols]=pool_pair(rg,k1,k2)
    v1=[]; v2=[]; cols=[];
    for i=1:numel(rg)
        for s=1:numel(rg(i).sess)
            R=rg(i).sess(s).R2;
            if isfield(R,k1)&&isfield(R,k2)
                v1=[v1, R.(k1)]; v2=[v2, R.(k2)]; %#ok
                cols=[cols; repmat(rg(i).col,numel(R.(k1)),1)]; %#ok
            end
        end
    end
end
function [p,test,rrb,m1,m2,N]=cmp(v1,v2)
    v1=v1(:); v2=v2(:); N=numel(v1);
    if adtest(v1)||adtest(v2), p=signrank(v1,v2); test='Wilcoxon'; else, [~,p]=ttest(v1,v2); test='t-test'; end
    d=v1-v2; d=d(d~=0); ar=tiedrank(abs(d));
    rrb=(sum(ar(d>0))-sum(ar(d<0)))/sum(ar); m1=mean(v1); m2=mean(v2);
end
function l=siglab(p)
    if p<0.001,l='***';elseif p<0.01,l='**';elseif p<0.05,l='*';else,l='n.s.';end
end
