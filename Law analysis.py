# =====================================================================
# STEP 1 : THE DEMAND-LAW SECTION  (novel contribution)
# =====================================================================
import os, sys, subprocess
try:
    import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True)
    import wf4bwdf as WF
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

BASE='/content' if os.path.isdir('/content') else os.getcwd()
os.chdir(BASE)
pd.set_option('display.width',200); pd.set_option('display.max_columns',20)

# ---------- load ----------
d=WF.load_complete_dataset()
Y=d['dma-inflows'].astype(float); P=d['dma-properties']
idx=Y.index; K=Y.shape[1]
names=list(Y.columns)
cat=P['Category'].astype(str).values if 'Category' in P.columns else np.array(['']*K)
pop=P['Population'].astype(float).values if 'Population' in P.columns else np.full(K,np.nan)
how=(idx.dayofweek.values*24+idx.hour.values)                 # hour-of-week 0..167

FIRST_OFFICIAL=pd.Timestamp('2022-07-25',tz=idx.tz)
FIT_END       =pd.Timestamp('2022-04-01',tz=idx.tz)           # fit seasonal mean here
fit =idx< FIT_END
val =(idx>=FIT_END)&(idx<FIRST_OFFICIAL)                      # residuals here (pre-test)
pre =idx< FIRST_OFFICIAL
print(f'[law] DMAs={K}  fit<{FIT_END.date()} ({fit.sum()}h)  val<{FIRST_OFFICIAL.date()} ({val.sum()}h)')

def loglog(xmid,ysd):
    ok=(xmid>0)&(ysd>0)&np.isfinite(xmid)&np.isfinite(ysd)
    sl,ic,r,p,se=stats.linregress(np.log(xmid[ok]),np.log(ysd[ok]))
    return sl,se,r**2,ok.sum()

def binned_sd(level,resid,nbin):
    """std of residual in predicted-level quantile bins -> (mid level, sd)"""
    ok=np.isfinite(level)&np.isfinite(resid)&(level>1e-3)
    level=level[ok]; resid=resid[ok]
    if len(level)<nbin*20: return np.array([]),np.array([])
    qs=np.quantile(level,np.linspace(0,1,nbin+1)); mid=[];sd=[]
    for i in range(nbin):
        s=(level>=qs[i])&(level<qs[i+1]) if i<nbin-1 else (level>=qs[i])&(level<=qs[i+1])
        if s.sum()>30: mid.append(level[s].mean()); sd.append(resid[s].std(ddof=1))
    return np.array(mid),np.array(sd)

# seasonal-naive forecast (hour-of-week mean from FIT) and residuals on VAL
seas=np.full((168,K),np.nan)
for k in range(K):
    yk=Y.values[:,k]
    for j in range(168):
        v=yk[fit&(how==j)]; v=v[np.isfinite(v)]
        if len(v)>=4: seas[j,k]=v.mean()
predV=seas[how[val]][:, :]                      # (val_hours, K) predicted level
actV =Y.values[val]                             # (val_hours, K)
residV=actV-predV

# ================= (A) OPERATIVE residual-scaling law =================
lev_all=predV.ravel(); res_all=residV.ravel()
zone_all=np.tile(np.arange(K),(predV.shape[0],1)).ravel()
mid,sd=binned_sd(lev_all,res_all,25)
beta,se,r2,nb=loglog(mid,sd); b=2*beta; b_lo=2*(beta-1.96*se); b_hi=2*(beta+1.96*se)
poisson_ok = (b_lo<=1.0<=b_hi)
print('\n================  (A) OPERATIVE LAW: residual spread vs predicted level  ================')
print(f'POOLED:  std(resid) ~ level^beta,  beta={beta:.3f}  ->  variance exponent b = {b:.3f}  [{b_lo:.3f}, {b_hi:.3f}]   R2(log-log)={r2:.3f}  (bins={nb})')
reg=('constant-variance (b=0)' if b<0.25 else 'Poisson (b=1)' if poisson_ok else f'sub-linear, between constant and Poisson (0<b<1)')
print(f'Interpretation: b={b:.2f} -> {reg}.  Poisson b=1 inside 95% CI? {"yes" if poisson_ok else "no"}  '
      f'(exponent is real but not sharply identified -> use a fixed global b, see Step 0 where b=1 ties fitted b)')
zrows=[]
for k in range(K):
    s=zone_all==k
    m2,s2=binned_sd(lev_all[s],res_all[s],12)
    if len(m2)>=4:
        bk,sek,r2k,nbk=loglog(m2,s2); bk2=2*bk
        lr=lev_all[s]; lr=lr[np.isfinite(lr)&(lr>1e-3)]
        span=np.log(np.quantile(lr,.98))-np.log(np.quantile(lr,.02))   # log level range
        degen = (abs(bk2)>3) or (span<1.0)   # implausible exponent or too-narrow level range
        zrows.append(dict(dma=names[k],category=cat[k],population=pop[k],
            b=round(bk2,3),R2=round(r2k,3),log_level_span=round(span,2),
            reliable=('no' if degen else 'yes'),mean_level=round(np.nanmean(lev_all[s]),2)))
zone=pd.DataFrame(zrows)
print('\nPer-zone residual-scaling law (b = 2*beta, R2). reliable=no means degenerate (narrow level range / implausible b):')
print(zone.to_string(index=False))
rel=zone[zone.reliable=='yes']
if len(rel)==0:
    print(f'\nNo single zone has enough predicted-level range (all <1 log-unit) to identify b alone.'
          f'\n-> The law is identifiable ONLY pooled across zones of differing magnitude; a per-zone exponent is ill-posed.'
          f'\n-> Use the single pooled exponent (b={b:.2f}); Step 0 shows the parameter-free b=1 performs as well.')
else:
    print(f'\nReliable zones only (n={len(rel)}): b range [{rel.b.min():.2f}, {rel.b.max():.2f}], mean R2={rel.R2.mean():.3f}. '
          f'Per-zone exponents are unstable -> prefer the single pooled exponent.')

# ================= (B) RAW demand mean-variance law (for comparison) =================
xs=[];zs=[];g=[]
Ypre=Y.values[pre]; Hpre=how[pre]
for k in range(K):
    yk=Ypre[:,k]
    for j in range(168):
        v=yk[(Hpre==j)&np.isfinite(yk)]
        if len(v)>=4 and v.mean()>1e-3 and v.var(ddof=1)>0:
            xs.append(np.log(v.mean())); zs.append(np.log(v.var(ddof=1))); g.append(k)
xs=np.array(xs);zs=np.array(zs);g=np.array(g)
bp,ip,rp,pp,sep=stats.linregress(xs,zs)
xb=np.array([xs[g==k].mean() for k in range(K)]); zb=np.array([zs[g==k].mean() for k in range(K)])
bx,ix,rx,px,sex=stats.linregress(xb,zb)
bw=[stats.linregress(xs[g==k],zs[g==k])[0] for k in range(K)]
print('\n================  (B) RAW demand mean-variance law (hour-of-week)  ================')
print(f'POOLED   b={bp:.3f} [{bp-1.96*sep:.3f},{bp+1.96*sep:.3f}]  R2={rp**2:.3f}')
print(f'CROSS    b={bx:.3f} [{bx-1.96*sex:.3f},{bx+1.96*sex:.3f}]  R2={rx**2:.3f}  (K={K} zone means)')
print(f'WITHIN   b range [{min(bw):.2f}, {max(bw):.2f}]  mean={np.mean(bw):.2f} sd={np.std(bw):.2f}  <- unstable / not identifiable')
print('  => raw hour-of-week law is weak; this is WHY a parameter-free b=1 is used, not a fitted per-zone exponent.')

# ================= (C) seasonal stability of the exponent =================
seas_pre=np.full((168,K),np.nan)
for k in range(K):
    yk=Y.values[:,k]
    for j in range(168):
        v=yk[pre&(how==j)]; v=v[np.isfinite(v)]
        if len(v)>=4: seas_pre[j,k]=v.mean()
residPre=Y.values[pre]-seas_pre[how[pre]]
tpre=idx[pre]; q=tpre.to_period('Q').astype(str)
srows=[]
for qq in pd.unique(q):
    sq=(q==qq); lev=seas_pre[how[pre]][sq].ravel(); rr=residPre[sq].ravel()
    m2,s2=binned_sd(lev,rr,20)
    if len(m2)>=5:
        bb,se2,r22,nb2=loglog(m2,s2); srows.append(dict(quarter=qq,b=round(2*bb,3),
            b_lo=round(2*(bb-1.96*se2),3),b_hi=round(2*(bb+1.96*se2),3),R2=round(r22,3)))
seasonal=pd.DataFrame(srows)
print('\n================  (C) seasonal stability of exponent b  ================')
print(seasonal.to_string(index=False))
print(f'b across quarters: mean={seasonal.b.mean():.3f}  range [{seasonal.b.min():.3f}, {seasonal.b.max():.3f}]  -> stability of the law over time')

# ================= (D) scale vs population =================
zone_scale=np.array([np.nanstd(residPre[:,k]) for k in range(K)])   # residual scale per zone
mean_flow =np.array([np.nanmean(Ypre[:,k]) for k in range(K)])
pop_ok=np.isfinite(pop)&(pop>0)
sl_p,ic_p,r_p,p_p,se_p=stats.linregress(np.log(pop[pop_ok]),np.log(zone_scale[pop_ok]))
sl_f,ic_f,r_f,p_f,se_f=stats.linregress(np.log(mean_flow),np.log(zone_scale))
print('\n================  (D) zone scale vs population / flow  ================')
print(f'log(residual-scale) ~ log(Population): slope={sl_p:.3f}  R2={r_p**2:.3f}')
print(f'log(residual-scale) ~ log(mean flow) : slope={sl_f:.3f}  R2={r_f**2:.3f}')
popdf=pd.DataFrame(dict(dma=names,category=cat,population=pop,mean_flow=np.round(mean_flow,2),
                        residual_scale=np.round(zone_scale,3)))
print(popdf.to_string(index=False))

# ---------- save CSVs for the manuscript ----------
zone.to_csv('law_residual_zone.csv',index=False)
seasonal.to_csv('law_seasonal.csv',index=False)
popdf.to_csv('law_population.csv',index=False)
pd.DataFrame([dict(scope='pooled_operative',b=round(b,3),b_lo=round(b_lo,3),b_hi=round(b_hi,3),R2=round(r2,3),poisson_ok=poisson_ok),
             dict(scope='raw_pooled',b=round(bp,3),b_lo=round(bp-1.96*sep,3),b_hi=round(bp+1.96*sep,3),R2=round(rp**2,3),poisson_ok=''),
             dict(scope='raw_cross',b=round(bx,3),b_lo=round(bx-1.96*sex,3),b_hi=round(bx+1.96*sex,3),R2=round(rx**2,3),poisson_ok='')
             ]).to_csv('law_summary.csv',index=False)
print('\n[law] saved: law_summary.csv, law_residual_zone.csv, law_seasonal.csv, law_population.csv')

# ================= figures (inline; distinct colours, not grayscale) =================
cols=plt.cm.tab10(np.linspace(0,1,10))
# Fig 1: pooled residual-scaling law
plt.figure(figsize=(6.5,5))
for k in range(K):
    s=zone_all==k; m2,s2=binned_sd(lev_all[s],res_all[s],12)
    if len(m2): plt.loglog(m2,s2,'o',ms=4,color=cols[k%10],alpha=.7,label=names[k])
xx=np.array([mid.min(),mid.max()]); plt.loglog(xx,np.exp(np.log(sd).mean()-beta*np.log(mid).mean())*xx**beta,'k--',lw=2,
    label=f'pooled fit b={b:.2f}')
plt.loglog(xx,(sd.mean()/np.sqrt(mid.mean()))*np.sqrt(xx),'r-',lw=1.5,label='Poisson b=1')
plt.xlabel('predicted demand level (L/s)'); plt.ylabel('std of forecast residual (L/s)')
plt.title(f'Operative variance-scaling law  (b={b:.2f}, R2={r2:.2f})'); plt.legend(fontsize=7,ncol=2); plt.tight_layout(); plt.show()
# Fig 2: per-zone b with Poisson line
plt.figure(figsize=(7,4))
order=np.argsort(zone.b.values)
plt.bar(range(len(zone)),zone.b.values[order],color=[cols[i%10] for i in order])
plt.axhline(1.0,color='r',ls='--',lw=1.5,label='Poisson b=1')
plt.xticks(range(len(zone)),[f'{zone.dma.values[i]}\n{zone.category.values[i]}' for i in order],rotation=45,ha='right',fontsize=6)
plt.ylabel('variance exponent b'); plt.title('Per-zone exponent (sorted)'); plt.legend(); plt.tight_layout(); plt.show()
# Fig 3: scale vs population
if pop_ok.sum()>=3:
    plt.figure(figsize=(6,4.5))
    for k in range(K):
        if pop_ok[k]: plt.loglog(pop[k],zone_scale[k],'o',ms=8,color=cols[k%10]); plt.annotate(names[k],(pop[k],zone_scale[k]),fontsize=6)
    pr=np.array([pop[pop_ok].min(),pop[pop_ok].max()]); plt.loglog(pr,np.exp(ic_p)*pr**sl_p,'k--',lw=2,label=f'slope={sl_p:.2f}, R2={r_p**2:.2f}')
    plt.xlabel('Population'); plt.ylabel('residual scale (L/s)'); plt.title('Zone scale vs population'); plt.legend(fontsize=8); plt.tight_layout(); plt.show()

print('\n[law] STEP 1 COMPLETE.')
