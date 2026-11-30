# =====================================================================
# STEP 3 : THE LAW LAYER WORKS ON ANY FORECASTER (model-agnostic)
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt, warnings
warnings.filterwarnings('ignore')

TAG=sys.argv[1] if len(sys.argv)>1 else 'main'
A=0.10; H=168; CALW=8; LAWWEEKS=52
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
pd.set_option('display.width',220)
fn=f'fc_{TAG}.npz'
if not os.path.exists(fn): sys.exit(f'[step3] {fn} not found. Run Step 0 first:  !python gen.py {TAG} 52')

# ---------- data ----------
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); W=d['weather'].astype(float); C=d['calendar']
idx=Y.index; K=Y.shape[1]; Yv=Y.values
cal=pd.DataFrame({'hour':idx.hour,'dow':idx.dayofweek,'hol':C['Holiday'].astype(int).values},index=idx)
HOW=cal['dow'].values*24+cal['hour'].values
OFFICIAL=[pd.Timestamp(s,tz=idx.tz) for s in ['2022-07-25','2022-10-31','2023-01-16','2023-03-06']]
D=np.load(fn); O=D['origins']; yt=D['yt']; yh_xgb=D['yh']; nv=D['nv']; q05_=D['q05']; q95_=D['q95']
times=idx[O]; start=np.searchsorted(times,pd.Timestamp('2021-10-04',tz=idx.tz))
nO=len(O)

# ---------- feature matrix (for Harmonic + MLP) ----------
h=cal['hour'].values; dw=cal['dow'].values
feats=[np.ones(len(idx))]
for m in (1,2,3): feats+=[np.sin(2*np.pi*m*h/24),np.cos(2*np.pi*m*h/24)]
for m in (1,2):   feats+=[np.sin(2*np.pi*m*HOW/168),np.cos(2*np.pi*m*HOW/168)]
feats+=[ (dw==D_).astype(float) for D_ in range(7) ]
feats+=[cal['hol'].values.astype(float)]
for c in W.columns: feats.append(np.nan_to_num(W[c].values,nan=np.nanmean(W[c].values)))
FX=np.column_stack(feats).astype(float)

WIN=52*168   # rolling training window (1 year) - ADAPTIVE, standard operational practice
def predict_adaptive(model_ctor,scale=False,refit_every=1):
    """per-DMA model refit on a rolling recent window every `refit_every` origins; predict each origin window."""
    out=np.full((nO,K,H),np.nan); models=[None]*K; scalers=[None]*K
    for i in range(nO):
        o=O[i]; refit=(i%refit_every==0)
        for k in range(K):
            if refit or models[k] is None:
                lo=max(0,o-WIN); tr=np.arange(lo,o); tr=tr[np.isfinite(Yv[tr,k])]
                if len(tr)<168: models[k]=None; continue
                Xtr=FX[tr]; ytr=Yv[tr,k]
                if scale: scalers[k]=StandardScaler().fit(Xtr); Xtr=scalers[k].transform(Xtr)
                models[k]=model_ctor().fit(Xtr,ytr)
            if models[k] is None: continue
            pos=np.arange(o,min(o+H,len(idx))); n=len(pos); Xp=FX[pos]
            if scale and scalers[k] is not None: Xp=scalers[k].transform(Xp)
            out[i,k,:n]=np.clip(models[k].predict(Xp),0,None)
    return out

# ---------- forecasters (all ADAPTIVE / rolling, so coverage is comparable) ----------
print('[step3] building SeasonalNaive (rolling 8wk) ...',flush=True)
yh_seas=np.full((nO,K,H),np.nan)
for i in range(nO):
    o=O[i]; lo=max(0,o-8*168); pos=np.arange(o,min(o+H,len(idx))); n=len(pos)
    for k in range(K):
        mm=np.array([np.nanmean(Yv[lo:o,k][HOW[lo:o]==j]) if np.isfinite(Yv[lo:o,k][HOW[lo:o]==j]).any() else np.nan for j in range(168)])
        yh_seas[i,k,:n]=mm[HOW[pos]]
print('[step3] training Harmonic (rolling Ridge) ...',flush=True); yh_harm=predict_adaptive(lambda:Ridge(alpha=10.0),refit_every=1)
print('[step3] training MLP (rolling, refit/13wk) ...',flush=True); yh_mlp =predict_adaptive(lambda:MLPRegressor(hidden_layer_sizes=(64,32),max_iter=80,early_stopping=True,alpha=1e-3),scale=True,refit_every=13)

FORECASTERS={'Naive4wk':nv,'SeasonalNaive':yh_seas,'Harmonic':yh_harm,'XGBoost':yh_xgb,'MLP':yh_mlp}

# ---------- interval machinery ----------
def cq(s,alpha=A):
    s=s[~np.isnan(s)]; n=len(s)
    if n==0: return np.nan
    lev=min(1.0,np.ceil((n+1)*(1-alpha))/n); return np.quantile(s,lev,method='higher')
def law_b(end,weeks):
    lo=max(0,end-weeks*168); xs=[];zs=[]
    for k in range(K):
        y=Yv[lo:end,k]; hh=HOW[lo:end]
        for j in range(168):
            v=y[(hh==j)&~np.isnan(y)]
            if len(v)>=4 and v.mean()>1e-3 and v.var(ddof=1)>0: xs.append(np.log(v.mean())); zs.append(np.log(v.var(ddof=1)))
    return float(stats.linregress(xs,zs)[0]) if len(xs)>=10 else 1.0
def metrics(y,lo,hi):
    ok=~np.isnan(y)&~np.isnan(lo)&~np.isnan(hi); y=y[ok];lo=lo[ok];hi=hi[ok]
    cov=((y>=lo)&(y<=hi)).astype(float); w=hi-lo
    wink=w+2/A*(lo-y)*(y<lo)+2/A*(y-hi)*(y>hi)
    pin=np.maximum(A/2*(y-lo),(A/2-1)*(y-lo))+np.maximum((1-A/2)*(y-hi),(1-A/2-1)*(y-hi))
    return cov.mean(),w.mean(),wink.mean(),pin.mean()

rows=[]
for fname,FC in FORECASTERS.items():
    for i in range(start,nO):
        o=O[i]; cal_i=list(range(i-CALW,i)); ref=O[i-CALW]; b=law_b(ref,LAWWEEKS); off=times[i] in OFFICIAL
        for k in range(K):
            yh=FC[i,k]; y=yt[i,k]
            if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
            Rc=(yt[cal_i,k]-FC[cal_i,k]); Yc=np.clip(FC[cal_i,k],1e-2,None); yhp=np.clip(yh,1e-2,None)
            sig=lambda v,bb: np.power(v,bb/2)
            ints={}
            q=cq(np.abs(Rc).ravel()); ints['Const']=(yh-q,yh+q)
            qb=cq((np.abs(Rc)/sig(Yc,b)).ravel());   ints['Law']=(yh-qb*sig(yhp,b),yh+qb*sig(yhp,b))
            q1=cq((np.abs(Rc)/sig(Yc,1.0)).ravel()); ints['Law(b=1)']=(yh-q1*sig(yhp,1.0),yh+q1*sig(yhp,1.0))
            if fname=='XGBoost':
                q5=q05_[i,k];q9=q95_[i,k]; scq=np.maximum(q05_[cal_i,k]-yt[cal_i,k],yt[cal_i,k]-q95_[cal_i,k]).ravel(); qc=cq(scq)
                ints['CQR']=(q5-qc,q9+qc)
            for mn,(lo,hi) in ints.items():
                lo=np.maximum(lo,0); cov,w,wink,pin=metrics(y,lo,hi)
                rows.append(dict(forecaster=fname,method=mn,t=times[i],dma=k,official=off,cov=cov,mpiw=w,wink=wink,pinball=pin))
    print(f'[step3] done {fname}',flush=True)

R=pd.DataFrame(rows); R.to_csv(f'step3_multi_{TAG}.csv',index=False)
fc_order=['Naive4wk','SeasonalNaive','Harmonic','XGBoost','MLP']
print('\n================  STEP 3  (law layer across forecasters)  ================')
print('\nMean WINKLER (rolling) by forecaster x method  [lower=better]:')
piv=R.groupby(['forecaster','method'])['wink'].mean().unstack().reindex(fc_order)
print(piv.round(3).to_string())
print('\nMean COVERAGE by forecaster x method:')
print(R.groupby(['forecaster','method'])['cov'].mean().unstack().reindex(fc_order).round(3).to_string())

print('\n--- Law(b=1) vs Const  (paired Wilcoxon on Winkler, rolling) ---')
helped=0
for f in fc_order:
    Aa=R[(R.forecaster==f)&(R.method=='Law(b=1)')].set_index(['t','dma']).wink
    Bb=R[(R.forecaster==f)&(R.method=='Const')].set_index(['t','dma']).wink
    j=Aa.index.intersection(Bb.index); dd=Aa[j]-Bb[j]
    imp=100*dd.mean()/Bb[j].mean()
    if dd.mean()<0: helped+=1
    try: p=wilcoxon(Aa[j],Bb[j]).pvalue
    except Exception: p=np.nan
    print(f'  {f:>14}: Winkler {imp:+.1f}%, Law(b=1) better in {100*(dd<0).mean():.0f}% zone-weeks, p={p:.2g}')
print(f'\n[step3] VERDICT: law-shaped width improves Winkler on {helped}/5 forecasters -> model-agnostic = {helped>=4}')

# ---------- figures ----------
cols=plt.cm.tab10(np.linspace(0,1,10))
mlist=['Const','Law','Law(b=1)']; x=np.arange(len(fc_order)); wd=0.25
plt.figure(figsize=(9,4.5))
for mi,m in enumerate(mlist):
    plt.bar(x+(mi-1)*wd,[piv.loc[f,m] for f in fc_order],wd,label=m,color=cols[mi])
plt.xticks(x,fc_order); plt.ylabel('Winkler (lower=better)'); plt.title('Law layer across forecaster types'); plt.legend(); plt.tight_layout(); plt.show()

plt.figure(figsize=(8,4))
imp=[100*(piv.loc[f,'Law(b=1)']-piv.loc[f,'Const'])/piv.loc[f,'Const'] for f in fc_order]
plt.bar(x,imp,color=[cols[2] if v<0 else cols[3] for v in imp])
plt.axhline(0,color='k',lw=.8); plt.xticks(x,fc_order); plt.ylabel('Winkler change vs Const (%)')
plt.title('Law(b=1) improvement over constant-width, per forecaster'); plt.tight_layout(); plt.show()

print(f'\n[step3] saved step3_multi_{TAG}.csv  —  STEP 3 COMPLETE.')
