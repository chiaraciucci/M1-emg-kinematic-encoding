%% NMF (Poisson) latent encoding — two classes, Hand-grouped, 3 comparisons
%  Completes the 4-way recap by producing the two NMF classes with the SAME
%  grouping as the PCA scripts (Hand = Pop+Tot):
%     class 1: NMF on ALL units (fr>=1Hz),  fixed 30 components
%     class 2: NMF on the TOP-30 modulated, components up to >=80% VAF
%  Latent components are non-negative -> Poisson GLM + pseudo-R^2 (with a guard
%  that skips degenerate near-constant components). Pop/Tot drawn in 2 colours.
%
%  Requirements: pseudoR2.m, compute_vaf.m, Unit_Modulation_Check.m (Utils).

clear; clc; close all;
base   = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\NMF_top30_clean';
if ~exist(outdir,'dir'), mkdir(outdir); end

thr_fr=1; unit_num=30; n_folds=4; nmf_reps=10; sweep_reps=3;
metric = @(y,yhat,mu) pseudoR2(y',yhat',mu);

Mk = struct('name',{},'group',{},'col',{},'base',{},'sess',{},'lag',{},'task',{},'fmt',{},'exc',{});
Mk(1)=mk("Pop","Hand",[.20 .45 .75],"C:\Users\ciucci.chiara\Downloads\Pop",{'20211108','20210814','20211105','20210712'},struct('JA',6,'JV',2,'EMG',0),"freeform","pop",{});
Mk(2)=mk("Tot","Hand",[.90 .50 .10],"C:\Users\ciucci.chiara\Downloads\Server_data",{'20240117','20240118','20240119'},struct('JA',11,'JV',8,'EMG',3),"freeform","tot",{});
Mk(3)=mk("Arthur","Arthur",[.85 .40 .10],"C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO",{'053','058','068','076'},struct('JA',10,'JV',0,'EMG',0),"reach_co","arthur_co",{});
Mk(4)=mk("Greyson","Greyson",[.85 .40 .10],"C:\Users\ciucci.chiara\Downloads\Greyson",{'20191216','20191217','20191218'},struct('JA',10,'JV',1,'EMG',0),"wrist_co","greyson",{'EMG_1DI','EMG_APB','EMG_FPB'});

classes = {'NMF_all30','all','fixed30'; 'NMF_top80','top30','var80'};

diary(fullfile(outdir,'NMF_2classes_recap_results.txt'));
fprintf('NMF (Poisson) latent encoding | 2 classes | Hand=Pop+Tot | generated %s\n', datestr(now));

for cl = 1:size(classes,1)
    clname=classes{cl,1}; nset=classes{cl,2}; rule=classes{cl,3};
    fprintf('\n########################## CLASS: %s  (%s units, %s) ##########################\n', clname, nset, rule);
    res = struct('name',{},'group',{},'col',{},'task',{},'sess',{});

    for k = 1:numel(Mk)
        cfg=Mk(k);
        common_emgs=[];
        if ismember(cfg.task,{'wrist_co','reach_co'})
            en=cell(numel(cfg.sess),1);
            for s=1:numel(cfg.sess), d=importdata(bp(cfg,s)); en{s}=d.EMG_names(:); end
            common_emgs=en{1}; for s=2:numel(cfg.sess), common_emgs=intersect(common_emgs,en{s},'stable'); end
            if ~isempty(cfg.exc), common_emgs=setdiff(common_emgs,cfg.exc,'stable'); end
        end
        S=struct('R2',{},'K',{},'vaf',{});
        for s=1:numel(cfg.sess)
            data=importdata(bp(cfg,s));
            if ~isempty(common_emgs), [~,ik]=ismember(common_emgs,data.EMG_names); data.EMG=data.EMG(:,ik); data.EMG_names=common_emgs; end
            bin=data.time_frame(2)-data.time_frame(1); T=size(data.spike_counts,1)*bin;
            fr=sum(data.smoothed_spike_counts)/T; valid=fr>=thr_fr;
            data.smoothed_spike_counts=data.smoothed_spike_counts(:,valid);
            data.unit_names=data.unit_names(valid);
            if strcmp(nset,'top30')
                nk=min(unit_num,sum(valid)); idxm=Unit_Modulation_Check(data,nk,'Perc');
                neu=data.smoothed_spike_counts(:,idxm);
            else
                neu=data.smoothed_spike_counts;
            end
            [data,neu]=lags(data,neu,cfg.lag);
            X=covs(data,cfg.task);

            Fn=neu./(max(neu,[],1)+eps);
            if strcmp(rule,'fixed30')
                K=min(30,size(Fn,2)-1);
            else
                K=choose_nmf_rank(Fn,100,0.80,sweep_reps);
            end
            [W,H]=nnmf(Fn,K,'replicates',nmf_reps,'algorithm','als');
            vaf=100*compute_vaf(Fn,W*H);

            keys=fieldnames(X)'; r2=struct(); for kk=keys, r2.(kk{1})=nan(1,K); end
            cv=cvpartition(size(W,1),'KFold',n_folds);
            for c=1:K
                for kk=keys
                    key=kk{1}; Xk=X.(key); rf=nan(n_folds,1);
                    for f=1:n_folds
                        tr=training(cv,f); te=test(cv,f); yte=W(te,c);
                        if var(yte)<1e-6||var(W(tr,c))<1e-6, continue; end
                        mdl=fitglm(Xk(tr,:),W(tr,c),'distribution','poisson');
                        b=mdl.Coefficients.Estimate; yhat=exp([ones(sum(te),1),Xk(te,:)]*b);
                        rf(f)=metric(yte,yhat,mean(yte));
                    end
                    r2.(key)(c)=mean(rf,'omitnan');
                end
            end
            S(s).R2=r2; S(s).K=K; S(s).vaf=vaf;
            fprintf('  %-7s %-9s | K=%d | VAF=%.1f%%\n', cfg.name, cfg.sess{s}, K, vaf);
        end
        res(k).name=char(cfg.name); res(k).group=char(cfg.group); res(k).col=cfg.col; res(k).task=char(cfg.task); res(k).sess=S;
    end

    % --- group stats + figures ---
    groups=unique({res.group},'stable');
    for g=1:numel(groups)
        gi=find(strcmp({res.group},groups{g})); task=res(gi(1)).task;
        if strcmp(task,'freeform')
            pairs={'JV','JA','velocity vs position';'EMG','JA_PCA','EMG vs position PCs';'EMG','JV_PCA','EMG vs velocity PCs'};
        else
            pairs={'JV','JA','velocity vs position';'EMG_PCA','JA','EMG vs position';'EMG_PCA','JV','EMG vs velocity'};
        end
        fprintf('\n=================== %s | GROUP: %s ===================\n', clname, groups{g});
        allv=[]; for c=1:3, [vx,vy,~]=pp(res(gi),pairs{c,1},pairs{c,2}); allv=[allv,vx,vy]; end %#ok
        hi=max(0.2,ceil(max(allv)*10)/10); lo=min(0,floor(min(allv)*10)/10);
        figure('units','centimeters','Position',[1 1 36 12]);
        for c=1:3
            [vx,vy,cols]=pp(res(gi),pairs{c,1},pairs{c,2});
            subplot(1,3,c); hold on; axis equal; xlim([lo hi]); ylim([lo hi]);
            rl=refline([1 0]); rl.Color=[.7 .7 .7]; rl.LineStyle='--'; rl.LineWidth=1.2;
            scatter(vx,vy,26,cols,'filled','MarkerEdgeColor','none');
            xlabel(sprintf('%s pR^2',pairs{c,1})); ylabel(sprintf('%s pR^2',pairs{c,2}));
            title(pairs{c,3},'FontWeight','normal'); set(gca,'box','off','TickDir','out');
            [p,test,rrb,m1,m2,N]=st(vx,vy);
            fprintf('   %-28s : %-9s p=%.3e rrb=%+.2f [%s %.4f vs %s %.4f, N=%d] %s\n',pairs{c,3},test,p,rrb,pairs{c,1},m1,pairs{c,2},m2,N,sl(p));
        end
        if numel(gi)>1
            h=gobjects(numel(gi),1); for j=1:numel(gi), h(j)=plot(nan,nan,'o','MarkerFaceColor',res(gi(j)).col,'MarkerEdgeColor','none'); end
            legend(h,{res(gi).name},'Location','northwest','Box','off');
        end
        sgtitle(sprintf('%s — %s', groups{g}, clname));
        saveas(gcf,fullfile(outdir,sprintf('%s_%s_encoding.svg',groups{g},clname)));
    end
end
diary off; disp('NMF_2CLASSES_DONE');

%% helpers
function s=mk(n,g,c,b,se,l,t,f,e), s=struct('name',n,'group',g,'col',c,'base',b,'sess',{se},'lag',l,'task',t,'fmt',f,'exc',{e}); end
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
function [v1,v2,cols]=pp(rg,k1,k2)
    v1=[];v2=[];cols=[];
    for i=1:numel(rg), for s=1:numel(rg(i).sess)
        R=rg(i).sess(s).R2;
        if isfield(R,k1)&&isfield(R,k2), v1=[v1,R.(k1)]; v2=[v2,R.(k2)]; cols=[cols;repmat(rg(i).col,numel(R.(k1)),1)]; end
    end; end
    ok=~(isnan(v1)|isnan(v2)); v1=v1(ok); v2=v2(ok); cols=cols(ok,:);
end
function [p,test,rrb,m1,m2,N]=st(v1,v2)
    v1=v1(:);v2=v2(:);N=numel(v1);
    if adtest(v1)||adtest(v2),p=signrank(v1,v2);test='Wilcoxon';else,[~,p]=ttest(v1,v2);test='t-test';end
    d=v1-v2;d=d(d~=0);ar=tiedrank(abs(d));rrb=(sum(ar(d>0))-sum(ar(d<0)))/sum(ar);m1=mean(v1);m2=mean(v2);
end
function l=sl(p), if p<0.001,l='***';elseif p<0.01,l='**';elseif p<0.05,l='*';else,l='n.s.';end; end
function K=choose_nmf_rank(Fn,Kmax,thresh,reps)
    Kmax=min(Kmax,size(Fn,2)-1); vc=zeros(1,Kmax);
    for k=1:Kmax, [W,H]=nnmf(Fn,k,'replicates',reps,'algorithm','als'); vc(k)=compute_vaf(Fn,W*H); end
    K=find(vc>=thresh,1,'first'); if isempty(K),K=Kmax; end
end
