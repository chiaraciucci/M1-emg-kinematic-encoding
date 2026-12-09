%% R1a — whole population vs the top-30 selected units: fraction significant
%  Same significance test (full Poisson GLM vs intercept-only, devianceTest,
%  FDR<0.05) applied to (a) all units above threshold and (b) the top-30
%  most-modulated units actually used in the paper's analyses.
%  Answers: do the selected 30 always reach ~100%?

clear; clc; close all;
base   = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir = 'C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\NMF_top30_clean';
if ~exist(outdir,'dir'), mkdir(outdir); end
thr_fr=1; unit_num=30; alpha_sig=0.05;

Mk=struct('name',{},'base',{},'sess',{},'lag',{},'task',{},'fmt',{},'exc',{});
Mk(1)=mk("Pop","C:\Users\ciucci.chiara\Downloads\Pop",{'20211108','20210814','20211105','20210712'},struct('JA',6,'JV',2,'EMG',0),"freeform","pop",{});
Mk(2)=mk("Tot","C:\Users\ciucci.chiara\Downloads\Server_data",{'20240117','20240118','20240119'},struct('JA',11,'JV',8,'EMG',3),"freeform","tot",{});
Mk(3)=mk("Arthur","C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO",{'053','058','068','076'},struct('JA',10,'JV',0,'EMG',0),"reach_co","arthur_co",{});
Mk(4)=mk("Greyson","C:\Users\ciucci.chiara\Downloads\Greyson",{'20191216','20191217','20191218'},struct('JA',10,'JV',1,'EMG',0),"wrist_co","greyson",{'EMG_1DI','EMG_APB','EMG_FPB'});

slots={'Position','Velocity','EMG','Combined'};
FRp=nan(4,4); Up=nan(4,1); Np=nan(4,1);   % population
FRt=nan(4,4); Ut=nan(4,1); Nt=nan(4,1);   % top-30

diary(fullfile(outdir,'R1a_pop_vs_top30_results.txt'));
fprintf('Fraction significant: whole population vs top-30 selected (Poisson GLM vs mean, FDR<%.2f)\n%s\n',alpha_sig,datestr(now));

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

    Pp=[]; Pt=[];   % pooled p-values: all units / top-30 units
    for s=1:numel(cfg.sess)
        data=importdata(bp(cfg,s));
        if ~isempty(common_emgs), [~,ik]=ismember(common_emgs,data.EMG_names); data.EMG=data.EMG(:,ik); data.EMG_names=common_emgs; end
        bin=data.time_frame(2)-data.time_frame(1); T=size(data.spike_counts,1)*bin;
        fr=sum(data.smoothed_spike_counts)/T; valid=fr>=thr_fr;
        data.smoothed_spike_counts=data.smoothed_spike_counts(:,valid);
        data.unit_names=data.unit_names(valid);
        nk=min(unit_num,sum(valid)); idxm=Unit_Modulation_Check(data,nk,'Perc');  % top-30 indices into valid set
        dummy=zeros(size(data.smoothed_spike_counts,1),1);
        [data,~]=lags(data,dummy,cfg.lag); neu=data.smoothed_spike_counts;
        X=covs(data,cfg.task);
        nU=size(neu,2); pmat=nan(nU,4);
        for ki=1:4
            Xk=X.(keys{ki});
            for u=1:nU
                try mdl=fitglm(Xk,neu(:,u),'distribution','poisson'); dt=devianceTest(mdl); pmat(u,ki)=dt.pValue(end);
                catch, pmat(u,ki)=NaN; end
            end
        end
        Pp=[Pp; pmat];             %#ok  all units
        Pt=[Pt; pmat(idxm,:)];     %#ok  top-30 units
    end
    [FRp(k,:),Up(k)]=fracsig(Pp,alpha_sig); Np(k)=size(Pp,1);
    [FRt(k,:),Ut(k)]=fracsig(Pt,alpha_sig); Nt(k)=size(Pt,1);
    fprintf('  %-8s | POP  (N=%3d): Pos %.0f Vel %.0f EMG %.0f Comb %.0f union %.1f  ||  TOP30 (N=%d): Pos %.0f Vel %.0f EMG %.0f Comb %.0f union %.1f\n',...
        char(cfg.name),Np(k),FRp(k,1),FRp(k,2),FRp(k,3),FRp(k,4),Up(k),Nt(k),FRt(k,1),FRt(k,2),FRt(k,3),FRt(k,4),Ut(k));
end
diary off;

%% ===================== figure: population vs top-30 =====================
mcol=[.85 .62 .15; .20 .50 .78; .82 .33 .22; .45 .45 .45];
figure('units','centimeters','Position',[1 1 34 15]);
DAT={FRp,Up,Np,'Whole population'; FRt,Ut,Nt,'Top-30 selected'};
for pnl=1:2
    subplot(1,2,pnl); hold on;
    FR=DAT{pnl,1}; UN=DAT{pnl,2}; NN=DAT{pnl,3};
    b=bar(FR,'grouped','EdgeColor','none'); for i=1:4, b(i).FaceColor=mcol(i,:); end
    for kk=1:4
        plot([kk-0.4 kk+0.4],[UN(kk) UN(kk)],'k--','LineWidth',1);
        text(kk,UN(kk)+2,sprintf('%.0f%%',UN(kk)),'HorizontalAlignment','center','FontSize',8,'FontWeight','bold');
    end
    ylim([0 112]); yticks(0:20:100);
    set(gca,'XTick',1:4,'XTickLabel',arrayfun(@(k) sprintf('%s (N=%d)',char(Mk(k).name),NN(k)),1:4,'uni',0),...
        'box','off','TickDir','out','FontSize',10);
    ylabel('Neurons with significant fit (%)'); title(DAT{pnl,4},'FontWeight','normal');
    if pnl==2, legend(b,slots,'Location','southoutside','Orientation','horizontal','Box','off'); end
end
sgtitle('Fraction significantly encoding: whole population vs top-30 selected (deviance test, FDR<0.05)','FontSize',12);
saveas(gcf,fullfile(outdir,'R1a_pop_vs_top30.svg'));
print(gcf,'C:/Users/CIUCCI~1.CHI/AppData/Local/Temp/claude/C--Users-ciucci-chiara-OneDrive---Scuola-Superiore-Sant-Anna-UNIPI-Master-Thesis-Codes-Codes-to-share/943e453f-e7c6-4ce7-8938-f2d190087cf9/scratchpad/r1a_pop_vs_top30_preview.png','-dpng','-r120');
disp('POP_VS_TOP30_DONE');

%% helpers
function s=mk(n,b,se,l,t,f,e), s=struct('name',n,'base',b,'sess',{se},'lag',l,'task',t,'fmt',f,'exc',{e}); end
function [frac,uni]=fracsig(P,alpha)
    n=size(P,1); sig=false(n,4);
    for ki=1:4, pv=P(:,ki); ok=~isnan(pv); q=bh_fdr(pv(ok)); tmp=false(n,1); tmp(ok)=q<alpha; sig(:,ki)=tmp; end
    frac=100*mean(sig,1); uni=100*mean(any(sig,2));
end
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
            X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; X.EMG=data.EMG; X.KIN=[data.joint_angles,data.joint_velocity_filt];
        otherwise
            nk=size(data.joint_angles,2); X.JA=data.joint_angles; X.JV=data.joint_velocity_filt;
            [~,e]=pca(data.EMG); X.EMG_PCA=e(:,1:nk); X.KIN=[data.joint_angles,data.joint_velocity_filt];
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
    q_ord=ps.*m./(1:m)'; q_ord=min(1,flipud(cummin(flipud(q_ord)))); q=zeros(size(p)); q(idx)=q_ord;
end
