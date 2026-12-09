% COM-Poisson sensitivity check (constant nu), MATLAB MLE. Inputs reduced to 4 PCs
% each (fair, fast). Confirms within-neuron winner unchanged vs Poisson. Greyson fix applied.
base='C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Codes\Codes_to_share';
addpath(fullfile(base,'Utils'));
outdir='C:\Users\ciucci.chiara\OneDrive - Scuola Superiore Sant''Anna\UNIPI\Master Thesis\Preliminary Results\2026June\Dispersion_analysis';
thr_fr=1; unit_num=30; binT=1/30; nPC=4;
M(1)=struct('name','Pop','base','C:\Users\ciucci.chiara\Downloads\Pop','sess',{{'20211108','20210814','20211105','20210712'}},'lag',struct('JA',6,'JV',2,'EMG',0),'task','freeform','fmt','pop','exc',{{}});
M(2)=struct('name','Tot','base','C:\Users\ciucci.chiara\Downloads\Server_data','sess',{{'20240117','20240118','20240119'}},'lag',struct('JA',11,'JV',8,'EMG',3),'task','freeform','fmt','tot','exc',{{}});
M(3)=struct('name','Arthur','base','C:\Users\ciucci.chiara\Downloads\Arthur_proc\CO','sess',{{'053','058','068','076'}},'lag',struct('JA',10,'JV',0,'EMG',0),'task','reach_co','fmt','arthur','exc',{{}});
M(4)=struct('name','Greyson','base','C:\Users\ciucci.chiara\Downloads\Greyson','sess',{{'20191216','20191217','20191218'}},'lag',struct('JA',10,'JV',1,'EMG',0),'task','wrist_co','fmt','greyson','exc',{{'EMG_1DI','EMG_APB','EMG_FPB'}});
diary(fullfile(outdir,'COMPoisson_results.txt'));
fprintf('COM-Poisson (constant nu) sensitivity | inputs=4 PCs | Greyson fix | %s\n',datestr(now));
pairs={'vel','pos';'emg','pos';'emg','vel'};
NUm=struct();
for k=1:numel(M)
  cfg=M(k); common=[];
  if ~strcmp(cfg.task,'freeform')
    en=cell(numel(cfg.sess),1); for s=1:numel(cfg.sess), d=importdata(bp(cfg,s)); en{s}=d.EMG_names(:); end
    common=en{1}; for s=2:numel(cfg.sess), common=intersect(common,en{s},'stable'); end
    if ~isempty(cfg.exc), common=setdiff(common,cfg.exc,'stable'); end
  end
  LLp=struct('pos',[],'vel',[],'emg',[]); LLc=struct('pos',[],'vel',[],'emg',[]); NU=struct('pos',[],'vel',[],'emg',[]);
  for s=1:numel(cfg.sess)
    ss=cfg.sess{s}; d=importdata(bp(cfg,s));
    if ~isempty(common), [~,ik]=ismember(common,d.EMG_names); d.EMG=d.EMG(:,ik); d.EMG_names=common; end
    bs=d.time_frame(2)-d.time_frame(1); factor=max(1,round(binT/bs)); sc=double(d.spike_counts);
    if factor>1, nb=floor(size(sc,1)/factor); y33=squeeze(sum(reshape(sc(1:nb*factor,:),factor,nb,size(sc,2)),1)); else, y33=sc; end
    Ts=size(d.smoothed_spike_counts,1); L=min(size(y33,1),Ts); y33=y33(1:L,:); d.smoothed_spike_counts=d.smoothed_spike_counts(1:L,:);
    if strcmp(ss,'20191218'), i0=3001; i1=min(24000,L); y33=y33(i0:i1,:); d.smoothed_spike_counts=d.smoothed_spike_counts(i0:i1,:);
      d.joint_angles=d.joint_angles(i0:min(i1,end),:); d.joint_velocity_filt=d.joint_velocity_filt(i0:min(i1,end),:); d.EMG=d.EMG(i0:min(i1,end),:); end
    Tt=size(y33,1)*binT; fr=sum(y33)/Tt; valid=fr>=thr_fr; vg=find(valid);
    d.smoothed_spike_counts=d.smoothed_spike_counts(:,valid); d.unit_names=d.unit_names(valid);
    idxm=Unit_Modulation_Check(d,min(unit_num,sum(valid)),'Perc'); sel=vg(idxm);
    neu=y33(:,sel); d.smoothed_spike_counts=neu;
    [d,neu]=lags(d,neu,cfg.lag);
    % reduced inputs (4 PCs each, zscored)
    P=pcred(d.joint_angles,nPC); V=pcred(d.joint_velocity_filt,nPC); E=pcred(d.EMG,nPC);
    IN=struct('pos',P,'vel',V,'emg',E);
    for u=1:size(neu,2)
      y=neu(:,u); y=y(:); if mean(y)<=0, continue; end
      for f={'pos','vel','emg'}
        key=f{1}; Xd=[ones(numel(y),1) IN.(key)];
        % Poisson in-sample LL
        try mdl=fitglm(IN.(key),y,'distribution','poisson'); mu=mdl.Fitted.Response; llp=sum(-mu+y.*log(max(mu,eps))-gammaln(y+1)); catch, llp=NaN; end
        % COM-Poisson constant nu
        [llc,nu]=fitcomp(Xd,y);
        LLp.(key)(end+1)=llp; LLc.(key)(end+1)=llc; NU.(key)(end+1)=nu;
      end
    end
  end
  NUm.(cfg.name)=NU;
  fprintf('\n=== %s (N=%d neurons) ===\n',cfg.name,numel(LLp.pos));
  fprintf('  median nu: pos=%.2f vel=%.2f emg=%.2f   (nu>1 sub-Poisson, <1 over)\n',median(NU.pos,'omitnan'),median(NU.vel,'omitnan'),median(NU.emg,'omitnan'));
  for c=1:3
    a=pairs{c,1}; b=pairs{c,2};
    dp=LLp.(a)-LLp.(b); dc=LLc.(a)-LLc.(b); ok=~isnan(dp)&~isnan(dc);
    agree=100*mean(sign(dp(ok))==sign(dc(ok)));
    winP=100*mean(dp(ok)>0); winC=100*mean(dc(ok)>0);
    fprintf('  %-8s vs %-8s | Poisson %s-wins=%.0f%% | COM-P %s-wins=%.0f%% | winner AGREEMENT=%.0f%%\n',a,b,a,winP,a,winC,agree);
  end
end
diary off;
% figure: nu distributions per monkey
nm=fieldnames(NUm); figure('units','centimeters','Position',[1 1 26 10]);
for k=1:4, subplot(1,4,k); hold on;
  nu=[NUm.(nm{k}).pos NUm.(nm{k}).vel NUm.(nm{k}).emg]; histogram(nu,linspace(0,2.5,30),'FaceColor',[.2 .45 .75],'EdgeColor','none');
  xline(1,'r--','LineWidth',1.2); xlabel('COM-Poisson \nu'); ylabel('fits'); title(nm{k},'FontWeight','normal','FontSize',9); set(gca,'box','off','TickDir','out'); end
sgtitle('COM-Poisson dispersion \nu (>1 sub-Poisson, <1 over, =1 Poisson)');
saveas(gcf,fullfile(outdir,'Fig_COMPoisson_nu.svg')); print(gcf,fullfile(outdir,'Fig_COMPoisson_nu.pdf'),'-dpdf','-bestfit');
disp('COMP_DONE');

function Z=pcred(A,n)
  A=zscore(A); [~,sc]=pca(A); Z=sc(:,1:min(n,size(sc,2)));
end
function [ll,nu]=fitcomp(Xd,y)
  Jmax=max(y)+10; J=0:Jmax; gl=gammaln(J+1);
  p0=[Xd\log(max(y,0.3)); 0];
  f=@(p) comnll(p,Xd,y,J,gl);
  try
    o=optimoptions('fminunc','Display','off','Algorithm','quasi-newton','MaxIterations',200,'MaxFunctionEvaluations',3000);
    [ph,nll]=fminunc(f,p0,o);
  catch
    o=optimset('Display','off','MaxIter',800,'MaxFunEvals',4000); [ph,nll]=fminsearch(f,p0,o);
  end
  ll=-nll; nu=exp(ph(end));
end
function nll=comnll(p,Xd,y,J,gl)
  b=p(1:end-1); nu=exp(p(end)); eta=Xd*b;
  LT=eta*J - nu*gl;              % n x (Jmax+1)
  m=max(LT,[],2); logZ=m+log(sum(exp(LT-m),2));
  ll=sum(y.*eta - nu*gammaln(y+1) - logZ);
  nll=-ll; if ~isfinite(nll), nll=1e12; end
end
function dp=bp(cfg,s)
  ss=cfg.sess{s};
  switch cfg.fmt
    case 'pop', dp=fullfile(cfg.base,[ss '_Pop_FR_001-s_proc.mat']);
    case 'tot', dp=fullfile(cfg.base,['Tot_' ss '_FR_001'],['Tot_' ss '_FR_001_proc.mat']);
    case 'arthur', dp=fullfile(cfg.base,ss,['arthur_robot' ss '_s_proc.mat']);
    case 'greyson', dp=fullfile(cfg.base,ss,[ss '_Greyson_WM_001_s_proc.mat']);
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
