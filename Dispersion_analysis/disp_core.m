base='C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir='C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\Dispersion_analysis';
if ~exist(outdir,'dir'), mkdir(outdir); end
thr_fr=1; binT=1/30; alpha=0.05; W2=round(2/binT);
M(1)=struct('name','Pop','base','C:\Users\ciucci.chiara\Downloads\Pop','sess',{{'20211108','20210814','20211105','20210712'}},'lag',struct('JA',6,'JV',2,'EMG',0),'task','freeform','fmt','pop','exc',{{}});
M(2)=struct('name','Tot','base','C:\Users\ciucci.chiara\Downloads\Server_data','sess',{{'20240117','20240118','20240119'}},'lag',struct('JA',11,'JV',8,'EMG',3),'task','freeform','fmt','tot','exc',{{}});
M(3)=struct('name','Arthur','base','C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO','sess',{{'053','058','068','076'}},'lag',struct('JA',10,'JV',0,'EMG',0),'task','reach_co','fmt','arthur','exc',{{}});
M(4)=struct('name','Greyson','base','C:\Users\ciucci.chiara\Downloads\Greyson','sess',{{'20191216','20191217','20191218'}},'lag',struct('JA',10,'JV',1,'EMG',0),'task','wrist_co','fmt','greyson','exc',{{'EMG_1DI','EMG_APB','EMG_FPB'}});
diary(fullfile(outdir,'Dispersion_core_results.txt'));
fprintf('DISPERSION ANALYSIS (with Greyson 20191218 FCR fix: keep 100-800 s) | %s\n',datestr(now));
RATE=struct(); PHIK=struct(); WF=struct();
for k=1:numel(M)
  cfg=M(k);
  if strcmp(cfg.task,'freeform'), keys={'JA','JV','EMG','KIN'}; else, keys={'JA','JV','EMG_PCA','KIN'}; end
  common=[];
  if ~strcmp(cfg.task,'freeform')
    en=cell(numel(cfg.sess),1); for s=1:numel(cfg.sess), d=importdata(bp(cfg,s)); en{s}=d.EMG_names(:); end
    common=en{1}; for s=2:numel(cfg.sess), common=intersect(common,en{s},'stable'); end
    if ~isempty(cfg.exc), common=setdiff(common,cfg.exc,'stable'); end
  end
  FM=[]; WFa=[]; rt=[]; phikin=[];
  PHI=struct(); PU=struct(); PC=struct(); for i=1:numel(keys), PHI.(keys{i})=[]; PU.(keys{i})=[]; PC.(keys{i})=[]; end
  for s=1:numel(cfg.sess)
    ss=cfg.sess{s}; d=importdata(bp(cfg,s));
    if ~isempty(common), [~,ik]=ismember(common,d.EMG_names); d.EMG=d.EMG(:,ik); d.EMG_names=common; end
    bs=d.time_frame(2)-d.time_frame(1); factor=max(1,round(binT/bs));
    sc=double(d.spike_counts);
    if factor>1, nb=floor(size(sc,1)/factor); y33=squeeze(sum(reshape(sc(1:nb*factor,:),factor,nb,size(sc,2)),1));
    else, y33=sc; end
    Ts=size(d.smoothed_spike_counts,1); L=min(size(y33,1),Ts); y33=y33(1:L,:);
    smo=d.smoothed_spike_counts(1:L,:);
    % ---- Greyson FCR fix: session 20191218 keep 100-800 s (bins 3001:24000) ----
    if strcmp(ss,'20191218')
      i0=3001; i1=min(24000,L);
      y33=y33(i0:i1,:); smo=smo(i0:i1,:);
      d.joint_angles=d.joint_angles(i0:min(i1,end),:);
      d.joint_velocity_filt=d.joint_velocity_filt(i0:min(i1,end),:);
      d.EMG=d.EMG(i0:min(i1,end),:);
      fprintf('  [fix] Greyson 20191218 cropped to bins %d:%d\n',i0,i1);
    end
    Tt=size(y33,1)*binT; fr=sum(y33)/Tt; valid=fr>=thr_fr;
    d.smoothed_spike_counts=y33(:,valid); d.unit_names=d.unit_names(valid);
    neu=d.smoothed_spike_counts;
    [d,neu]=lags(d,neu,cfg.lag);
    X=covs(d,cfg.task);
    nU=size(neu,2);
    for u=1:nU
      y=neu(:,u); y=y(:); n=numel(y); yb=mean(y); if yb<=0, continue; end
      FM(end+1)=var(y)/yb; rt(end+1)=yb/binT;
      % windowed Fano 2s
      nw=floor(n/W2); fw=[]; for w=1:nw, seg=y((w-1)*W2+1:w*W2); m=mean(seg); if m>0, fw(end+1)=var(seg)/m; end; end
      WFa(end+1)=median(fw,'omitnan');
      for ci=1:numel(keys)
        key=keys{ci}; Xk=X.(key);
        try
          mdl=fitglm(Xk,y,'distribution','poisson'); mu=mdl.Fitted.Response; kc=mdl.NumCoefficients;
          nz=y>0; nulldev=2*sum(y(nz).*log(y(nz)/yb)); Dlr=nulldev-mdl.Deviance; df=kc-1;
          phi=sum((y-mu).^2./max(mu,eps))/(n-kc);
          pu=1-chi2cdf(max(Dlr,0),df); F=(Dlr/df)/max(phi,eps); pc=1-fcdf(max(F,0),df,n-kc);
          PHI.(key)(end+1)=phi; PU.(key)(end+1)=pu; PC.(key)(end+1)=pc;
          if strcmp(key,'KIN'), phikin(end+1)=phi; end
        catch
          PHI.(key)(end+1)=NaN; PU.(key)(end+1)=NaN; PC.(key)(end+1)=NaN; if strcmp(key,'KIN'), phikin(end+1)=NaN; end
        end
      end
    end
  end
  RATE.(cfg.name)=rt; PHIK.(cfg.name)=phikin; WF.(cfg.name)=WFa;
  fprintf('\n=== %s (N=%d) ===\n',cfg.name,numel(FM));
  fprintf('  Fano: marginal median=%.2f | windowed-2s median=%.2f\n',median(FM),median(WFa,'omitnan'));
  for ci=1:numel(keys)
    key=keys{ci};
    fprintf('  %-8s | phi=%.2f | %%sig uncorrected=%.0f%% -> quasi-Poisson=%.0f%%\n',key,median(PHI.(key),'omitnan'),fracsig(PU.(key),alpha),fracsig(PC.(key),alpha));
  end
end
diary off;

nm=fieldnames(RATE); col=[.20 .45 .75];
% Fig 1: windowed Fano
figure('units','centimeters','Position',[1 1 26 20]);
for k=1:4, subplot(2,2,k); F=WF.(nm{k}); histogram(F,linspace(0,2,40),'FaceColor',col,'EdgeColor','none'); hold on; xline(1,'r--','LineWidth',1.3);
  xlabel('windowed Fano (2 s)'); ylabel('neurons'); title(sprintf('%s (median=%.2f)',nm{k},median(F,'omitnan')),'FontWeight','normal','FontSize',9); set(gca,'box','off','TickDir','out'); end
sgtitle('Windowed Fano factor (2 s, removes slow drift)'); saveas(gcf,fullfile(outdir,'Fig_windowed_Fano.svg')); print(gcf,fullfile(outdir,'Fig_windowed_Fano.pdf'),'-dpdf','-bestfit');
% Fig 2: dispersion vs rate
figure('units','centimeters','Position',[1 1 26 20]);
for k=1:4, subplot(2,2,k); x=RATE.(nm{k}); y=PHIK.(nm{k}); ok=~isnan(y);
  scatter(x(ok),y(ok),14,col,'filled','MarkerFaceAlpha',.5); hold on; yline(1,'r--','LineWidth',1.3);
  xlabel('mean firing rate (Hz)'); ylabel('conditional \phi (KIN)'); ylim([0 2]);
  title(sprintf('%s (median \\phi=%.2f)',nm{k},median(y,'omitnan')),'FontWeight','normal','FontSize',9); set(gca,'box','off','TickDir','out'); end
sgtitle('Conditional dispersion \phi vs firing rate (red = Poisson)'); saveas(gcf,fullfile(outdir,'Fig_dispersion_vs_rate.svg')); print(gcf,fullfile(outdir,'Fig_dispersion_vs_rate.pdf'),'-dpdf','-bestfit');
disp('CORE_DONE');

function f=fracsig(p,a), ok=~isnan(p); q=bh(p(ok)); f=100*mean(q<a); end
function dp=bp(cfg,s)
  ss=cfg.sess{s};
  switch cfg.fmt
    case 'pop', dp=fullfile(cfg.base,[ss '_Pop_FR_001-s_proc.mat']);
    case 'tot', dp=fullfile(cfg.base,['Tot_' ss '_FR_001'],['Tot_' ss '_FR_001_proc.mat']);
    case 'arthur', dp=fullfile(cfg.base,ss,['arthur_robot' ss '_s_proc.mat']);
    case 'greyson', dp=fullfile(cfg.base,ss,[ss '_Greyson_WM_001_s_proc.mat']);
  end
end
function X=covs(data,task)
  switch char(task)
    case 'freeform', X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; X.EMG=data.EMG; X.KIN=[data.joint_angles data.joint_velocity_filt];
    otherwise, nk=size(data.joint_angles,2); X.JA=data.joint_angles; X.JV=data.joint_velocity_filt; [~,e]=pca(data.EMG); X.EMG_PCA=e(:,1:nk); X.KIN=[data.joint_angles data.joint_velocity_filt];
  end
end
function [data,neu]=lags(data,neu,l)
  if l.JA>0,data.joint_angles(1:l.JA-1,:)=[];end
  if l.JV>0,data.joint_velocity_filt(1:l.JV-1,:)=[];end
  if l.EMG>0,data.EMG(1:l.EMG-1,:)=[];end
  ml=max([l.JA,l.JV,l.EMG]); if ml>0,nt=ml-1; neu(end-nt+1:end,:)=[]; data.smoothed_spike_counts(end-nt+1:end,:)=[]; end
  n=size(data.smoothed_spike_counts,1);
  for f={'joint_velocity_filt','EMG','joint_angles'}, fl=f{1}; ex=size(data.(fl),1)-n; if ex>0,data.(fl)(end-ex+1:end,:)=[];end; end
end
function q=bh(p), p=p(:); m=numel(p); [ps,idx]=sort(p); qo=ps.*m./(1:m)'; qo=min(1,flipud(cummin(flipud(qo)))); q=zeros(size(p)); q(idx)=qo; end
